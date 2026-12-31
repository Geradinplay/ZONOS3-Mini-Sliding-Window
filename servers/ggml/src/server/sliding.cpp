#include "server/sliding.h"
#include "server/state.h"
#include "server/generate.h"
#include "server/schema.h"
#include "server/util.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>

namespace zs {
namespace {
using Clock=std::chrono::steady_clock;
std::mutex jobs_mutex;
std::map<std::string,std::weak_ptr<ReqJob>> jobs;
std::map<std::string,Clock::time_point> stop_intents;
void expire_stops() {
    const auto cutoff=Clock::now()-std::chrono::minutes(2);
    for(auto it=stop_intents.begin();it!=stop_intents.end();)if(it->second<cutoff)it=stop_intents.erase(it);else ++it;
}
json parse(const httplib::Request & r) {
    auto j=json::parse(r.body,nullptr,false);
    if(!j.is_object()) fail(422,"Expected JSON object");
    return j;
}
bool event(httplib::DataSink & sink,const json & value) {
    const std::string bytes="data: "+value.dump()+"\n\n";
    return sink.write(bytes.data(),bytes.size());
}
std::vector<int32_t> ordinary_codes(const json & rows,int ncb,int vocab) {
    if(!rows.is_array() || rows.empty() || rows.size()>4096) fail(422,"Expected bounded nonempty context codes");
    std::vector<int32_t> out;out.reserve(rows.size()*ncb);
    for(const auto & row:rows) {
        if(!row.is_array() || row.size()!=(size_t)ncb) fail(422,"Wrong context codebook count");
        for(const auto & v:row) {
            if(!v.is_number_integer() || v.get<int64_t>()<0 || v.get<int64_t>()>=vocab)
                fail(422,"Context must contain only ordinary codec IDs, never EOA/pad");
            out.push_back(v.get<int32_t>());
        }
    }
    return out;
}
}

void register_sliding_routes(httplib::Server & server,ServerState & s) {
    server.Get("/v2/sliding/capabilities",guarded([&s](const httplib::Request &,httplib::Response & res) {
        send_json(res,{{"experimental",true},{"base_commit","7148c9794ceda62405d6c7d24fb5f19b57d5f1d1"},
          {"context_type","paired_text_and_teacher_forced_audio"},{"window_sentences",2},
          {"persistent_lm_state",false},{"raw_tokens",true},{"stream_decode","prefix"},
          {"backend",ggml_backend_name(s.model.backend)},
          {"device",ggml_backend_dev_description(ggml_backend_get_device(s.model.backend))}});
    }));
    server.Post(R"(/v2/sliding/jobs/([A-Za-z0-9_-]+)/stop)",guarded([&](const httplib::Request & req,httplib::Response & res) {
        std::shared_ptr<ReqJob> job;
        {std::lock_guard<std::mutex> lock(jobs_mutex);
         expire_stops();
         if(stop_intents.size()>=4096)fail(429,"Too many pending STOP intents");
         stop_intents[req.matches[1]]=Clock::now();
         auto it=jobs.find(req.matches[1]);if(it!=jobs.end())job=it->second.lock();}
        if(job) {
            std::lock_guard<std::mutex> lock(job->m);
            job->client_dropped=true;job->pcm.clear();job->cv.notify_all();
        }
        s.sched_cv.notify_all();send_json(res,{{"stopped",true},{"active",bool(job)}});
    }));
    server.Post("/v2/sliding/sentence",guarded([&](const httplib::Request & req,httplib::Response & res) {
        const auto started=Clock::now();const json command=parse(req);
        const std::string id=command.value("id","");
        if(id.empty() || id.size()>100 || !std::all_of(id.begin(),id.end(),[](unsigned char c){return std::isalnum(c)||c=='_'||c=='-';}))
            fail(422,"Invalid job ID");
        const std::string current=command.value("text","");
        if(strip(current).empty()) fail(422,"Current sentence is empty");
        json parameters=command.value("parameters",json::object());
        if(!parameters.is_object())fail(422,"parameters must be an object");
        for(const char * k:{"controls","control_spans","duration_target"})
            if(parameters.contains(k) && !parameters[k].empty())fail(422,"Emotional/duration steering is disabled in this experiment");
        std::string previous;std::vector<int32_t> left;
        const int ncb=s.model.hp.n_codebooks,W=ncb+1;
        if(command.contains("previous")) {
            const auto & p=command["previous"];previous=p.value("text","");
            if(strip(previous).empty() || !p.contains("codes"))fail(422,"Previous text and its audio codes are both required");
            left=ordinary_codes(p["codes"],ncb,s.model.hp.codebook_size);
        }
        parameters["text"]=previous.empty()?current:previous+" "+current;
        parameters["stream"]=true;parameters["format"]="pcm";parameters["stream_decode"]="prefix";
        parameters["laci"]=false;parameters["short_text"]="off";parameters["fade_out_ms"]=0;
        const int initial_silence=parameters.value("silence_prefill_frames",zonos3_generation().silence_prefill_default_frames);
        const int S=command.value("context_silence_prefill",false) && !left.empty() ? initial_silence : 0;
        if(!left.empty())parameters["silence_prefill_frames"]=0;
        if(auto invalid=schema::validate("GenerateRequest",parameters))throw HttpError(422,*invalid);
        auto plan=plan_generate(s,parameters,session_id(req));
        if(plan.gr.cfg_scale!=1 || plan.gr.follow || !plan.gr.steering.hidden.empty() || !plan.gr.steering.release.empty())
            fail(422,"Sliding experiment requires plain conditioning, no CFG/steering");
        const int F=(int)left.size()/ncb;
        if(F) {
            // Full text P1+P2, followed by P1 audio in the GENERATED-audio region.
            // This is deliberately not raw_reference_prefix speaker conditioning.
            auto & p=plan.prompt;
            if(S<0 || S>zonos3_generation().silence_prefill_max_frames)fail(422,"Invalid original silence-prefill size");
            if(p.n_rows+F+S+plan.gr.max_frames>s.context_capacity)fail(422,"Two-sentence window exceeds original context capacity");
            std::vector<int32_t> known;
            for(int r=0;r<S;++r)for(int c=0;c<ncb;++c)known.push_back(s.model.hp.silence_frame[c]);
            known.insert(known.end(),left.begin(),left.end());
            for(int r=0;r<F+S;++r) {
                for(int c=0;c<ncb;++c)p.ids.push_back(r>=c?known[(size_t)(r-c)*ncb+c]:(int32_t)s.model.hp.audio_pad_id);
                p.ids.push_back(s.model.hp.text_vocab);
            }
            p.n_rows+=F+S;p.prefill_frames=F+S;
            int k=command.value("decode_context_frames",zonos3_generation().decode_context_frames);
            if(k<1 || k>450)fail(422,"decode_context_frames must be 1..450");
            k=std::min(k,F);
            plan.gr.decode_context.assign(left.end()-(size_t)k*ncb,left.end());
            plan.gr.left_audio=std::move(known);plan.gr.left_silence_frames=S;
        }
        const bool trace=command.value("trace",false);
        auto job=make_job(s,std::move(plan));
        {
            std::lock_guard<std::mutex> lock(jobs_mutex);
            for(auto it=jobs.begin();it!=jobs.end();)if(it->second.expired())it=jobs.erase(it);else ++it;
            if(jobs.count(id))fail(409,"Job ID is active");
            if(jobs.size()>=256)fail(429,"Too many active jobs");
            expire_stops();
            if(stop_intents.erase(id))job->client_dropped=true;
            jobs[id]=job;
        }
        res.set_header("Cache-Control","no-store");submit_job(s,job);
        res.set_chunked_content_provider("text/event-stream",[job,started,ncb,current,previous,F,S,id,trace](size_t,httplib::DataSink & sink) {
            uint64_t sequence=0,samples=0;
            int last_phase=-1;
            for(;;) {
                std::vector<float> pcm;bool done,failed,dropped;int phase;
                {std::unique_lock<std::mutex> lock(job->m);
                 job->cv.wait(lock,[&]{return !job->pcm.empty()||job->finished||job->sliding_phase!=last_phase;});
                 if(!job->pcm.empty()){pcm=std::move(job->pcm.front());job->pcm.pop_front();}
                 done=job->finished&&job->pcm.empty()&&pcm.empty();failed=job->failed;dropped=job->client_dropped;phase=job->sliding_phase;}
                if(phase!=last_phase) {
                    last_phase=phase;
                    if(!event(sink,{{"type","SENTENCE_STATE"},{"id",id},{"phase",phase},
                        {"prompt_rows",job->n0},{"context_frames",F},
                        {"elapsed_ms",std::chrono::duration<double,std::milli>(Clock::now()-started).count()}}))return false;
                }
                if(!pcm.empty()) {
                    std::vector<uint8_t> bytes(pcm.size()*4);
                    for(size_t i=0;i<pcm.size();++i){uint32_t v;std::memcpy(&v,&pcm[i],4);for(int b=0;b<4;++b)bytes[i*4+b]=(uint8_t)(v>>(b*8));}
                    if(!event(sink,{{"type","AUDIO_CHUNK"},{"sequence",sequence++},{"sample_offset",samples},
                        {"sample_count",pcm.size()},{"sample_rate",44100},{"format","f32le"},
                        {"audio_base64",b64_encode(bytes.data(),bytes.size())}}))return false;
                    samples+=pcm.size();
                }
                if(done) {
                    const bool natural=job->eos_frame>=0 && job->slot.countdown==0;
                    const bool ok=!failed&&!dropped&&natural;
                    json terminal={{"id",id},{"type",dropped?"SENTENCE_STOPPED":ok?"SENTENCE_FINISHED":"SENTENCE_ERROR"},
                        {"reason",dropped?"cancelled":ok?"eoa":"frame_limit_or_generation_error"},
                        {"samples",samples},{"audio_chunks",sequence},{"text",current},{"previous_text",previous},
                        {"context_frames",F},{"context_silence_frames",S},{"decode_context_frames",job->ctx_frames},{"prompt_rows",job->n0},
                        {"generated_rows",job->slot.step},{"max_frames",job->gr.max_frames},
                        {"eos_frame",job->eos_frame},{"countdown",job->slot.countdown},
                        {"prefill_ms",job->prefill_ms},{"elapsed_ms",std::chrono::duration<double,std::milli>(Clock::now()-started).count()}};
                    if(trace) {
                        terminal["normalized_text"]=job->gr.text;
                        terminal["prompt_ids"]=job->prompt.ids;
                        terminal["delayed_codes"]=job->codes;
                    }
                    if(ok) {
                        const int begin=job->prompt.prefill_frames,end=job->eos_frame,H=(int)job->codes.size()/ncb;
                        json codes=json::array();bool valid=end>begin && end+ncb-1<=H;
                        for(int f=begin;valid && f<end;++f) {
                            json row=json::array();
                            for(int c=0;c<ncb;++c){int v=job->codes[(size_t)(f+c)*ncb+c];if(v<0||v>=job->gr.decoder->zac.codebook_size)valid=false;row.push_back(v);}
                            codes.push_back(std::move(row));
                        }
                        if(!valid){terminal["type"]="SENTENCE_ERROR";terminal["reason"]="invalid_or_empty_current_audio_codes";}
                        else terminal["codes"]=std::move(codes);
                    }
                    if(!event(sink,terminal))return false;
                    sink.done();return true;
                }
            }
        },[job,id,&s](bool) {
            {std::lock_guard<std::mutex> lock(job->m);if(!job->finished)job->client_dropped=true;job->cv.notify_all();}
            {std::lock_guard<std::mutex> lock(jobs_mutex);jobs.erase(id);}
            s.sched_cv.notify_all();
        });
    }));
}
}
