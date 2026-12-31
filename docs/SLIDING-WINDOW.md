# Experimental paired Sliding Window API

## Native job layout

```text
[speaker/conditions] [BOS P1 + P2 EOS] [optional original silence] [teacher-forced audio P1] → audio P2 → EOA
```

`speaker_reference_codes` in upstream is a raw voice reference before conditioning/text, without its transcript. It is not used as a substitute for this paired continuation. Known residual cells of P1 in the first delayed continuation rows are teacher-forced, not resampled. No old KV/GDN/convolution/alignment/sampler state is transferred between jobs. The sampler is freshly seeded and its limited prompt history comes from the supplied P1 only.

ZAC warms up on the last 30 frames of P1 by default; their PCM is discarded. The ordinary exported codes contain only the current sentence, excluding its silence prefill/EOA. There is no WAV/re-encoding in the continuation path.

## Endpoints

- `GET /v2/sliding/capabilities` — verifies paired prompting, window size and absence of persistent LM state.
- `POST /v2/sliding/sentence` — one independent SSE generation.
- `POST /v2/sliding/jobs/{id}/stop` — idempotent targeted cancellation. Unknown IDs create short-lived bounded STOP intents to cover cancellation before dispatch.

The same routes and A/B layout serve CPU, Vulkan and CUDA. The launcher sets `ZONOS3_BACKEND=cpu|vulkan|cuda`, `--cpu|--gpu`, and the corresponding native device visibility. An explicit GPU backend must be available: the model loader refuses CPU/other-backend fallback. Auxiliary decoders explicitly requested on CPU remain CPU. Capabilities include actual `backend` (e.g. `CPU`, `Vulkan0`, `CUDA0`) and `device`; clients must verify this against their selection when connecting. Switching backend/device requires reconnecting, not silently reusing an old running process. Vulkan can be statically linked; absence of `ggml-vulkan.dll` does not mean absence of support.

Sentence request:

```json
{
  "id": "unique-job-id",
  "text": "Текущее предложение.",
  "parameters": {
    "language": "ru",
    "speaker_mode": "embedding",
    "speaker_embedding_base64": "BASE64_OF_EMBEDDING_NPY",
    "seed": 31,
    "max_tokens": 600,
    "temperature": 0.5,
    "top_p": 0.69,
    "topk": 80,
    "repetition_penalty": 2.4,
    "repetition_window": 96,
    "silence_prefill_frames": 5
  },
  "context_silence_prefill": false
}
```

For P2 add `previous`, with **both** `text` and `codes` from the actual P1 completion. `codes` is the ordinary frame-major matrix returned by `SENTENCE_FINISHED`, not its delayed stream, WAV, speaker embedding or an independently regenerated replacement. Before P3 replace it with P2's text/codes; never append a history list. `/v2/generate` alone remains an independent request and does not enable Sliding Window.

Variants: A (`context_silence_prefill=false`, default), B (`true`). B retains the original configured silence-prefill before the known P1 audio in the hidden LM prompt. It does not add silence to audible output. Both are experimental.

`decode_context_frames` is a top-level optional integer 1–450. Context text/audio is limited to one previous sentence; total prompt length must fit the original model context capacity. Ordinary input codes are validated and limited to 4096 frames. No limit is increased to hide failures.

## SSE events and fences

- `SENTENCE_STATE`: `phase` 0 queued / 1 prefill / 2 sampling; observation only.
- `AUDIO_CHUNK`: monotonically increasing `sequence`, contiguous `sample_offset`, `sample_count`, `sample_rate=44100`, `format=f32le`, base64 float PCM.
- `SENTENCE_FINISHED`: natural EOA, complete delayed-code drain, counts and ordinary current `codes`.
- `SENTENCE_ERROR`: generation failure/frame limit/invalid current codes. Stop the logical reply and show the failure. Do not force EOA, replay or silently fall back.
- `SENTENCE_STOPPED`: cancelled job. Do not use its partial codes as context for another sentence.

Completion includes `previous_text`, `context_frames`, `context_silence_frames`, `decode_context_frames`, `prompt_rows`, `generated_rows`, `max_frames`, `prefill_ms`, `elapsed_ms`, `samples`, `audio_chunks`, `eos_frame`, `countdown`. `trace=true` additionally exposes prompt/delayed IDs for local diagnostics; avoid retaining these per-job traces as growing production history.

An EOA/transport fence is **not a playback fence or a transcript check**. Stream PCM immediately. Generate P2 after receiving P1's codes without waiting for P1 playback; maintain bounded playback/text queues. After the final text input, drain pending generation and then the audio device. STOP must cancel the current request and its own playback epoch, not a newer reply. Cancellation during prefill is cooperative between up-to-256-row chunks, not a universal hard realtime guarantee.

The server accepts concurrent incoming jobs but has no automatic logical-turn accumulator. The caller owns segmentation and the single previous pair. The reference Python client accepts pre-segmented sentences; NeuralSoul's Java adapter assembles fragmented text and keeps generation/playback on separate threads.

## Presentation punctuation

Splitting a quoted multi-sentence response can leave `…работает!»` as the last request with no matching `«`. In a local regression this changed the generated ending in prefix, whole and WAV modes. The reference client removes only orphan closing quotes after terminal punctuation; balanced quotes and words are preserved. The same normalization must be reflected in the stored previous text so it still matches the generated codes.

No emotional steering/CFG is enabled in this endpoint. No automatic loudness compensation is used to hide model drift. See [validation and limitations](SLIDING-VALIDATION.md).
