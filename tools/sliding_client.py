#!/usr/bin/env python3
"""Standard-library reference client. One complete sentence per input item/line; raw PCM streams immediately."""
import argparse
import base64
import json
import queue
import sys
import threading
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def normalize_sentence(text):
    """Remove only orphan terminal presentation quotes; preserve words and balanced quotation."""
    value = text.strip()
    end = len(value)
    pairs = {'»': '«', '”': '“', '’': '‘', '"': '"'}
    while end and value[end - 1] in pairs:
        closing = value[end - 1]
        opening = pairs[closing]
        prefix = value[:end]
        unmatched = prefix.count(closing) % 2 if opening == closing else prefix.count(closing) > prefix.count(opening)
        if not unmatched:
            break
        end -= 1
    return value[:end] if end < len(value) and end and value[end - 1] in '.!?…。！？' else value


class SlidingError(RuntimeError):
    pass


class SlidingClient:
    """No persistent LM session, auto gain, replay, or history accumulation."""
    def __init__(self, base_url, parameters, context_silence=False, timeout=600):
        self.base = base_url.rstrip('/')
        self.parameters = dict(parameters)
        for key in ('text', 'controls', 'control_spans', 'duration_target'):
            self.parameters.pop(key, None)
        self.context_silence = context_silence
        self.timeout = timeout
        self.active_id = None

    def _request(self, path, body=None, timeout=None):
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
        request = urllib.request.Request(self.base + path, data=data, headers={'Content-Type': 'application/json'})
        try:
            return urllib.request.urlopen(request, timeout=self.timeout if timeout is None else timeout)
        except urllib.error.HTTPError as error:
            detail = error.read(8192).decode('utf-8', errors='replace')
            raise SlidingError(f'HTTP {error.code}: {detail}') from error

    def verify(self):
        with self._request('/v2/sliding/capabilities', timeout=5) as response:
            caps = json.load(response)
        if (caps.get('context_type') != 'paired_text_and_teacher_forced_audio'
                or caps.get('window_sentences') != 2 or caps.get('persistent_lm_state') is not False):
            raise SlidingError('Runtime does not implement a clean paired two-sentence window')
        return caps

    def stop(self):
        if self.active_id is not None:
            with self._request('/v2/sliding/jobs/' + self.active_id + '/stop', {}, timeout=5) as response:
                response.read(8192)

    def generate(self, text, previous=None, on_audio=lambda raw: None, on_event=lambda event: None):
        text = normalize_sentence(text)
        if not text:
            raise ValueError('Empty sentence')
        if len(text) > 256 * 1024:
            raise ValueError('Sentence exceeds the bounded client text input')
        job_id = 'sliding-' + uuid.uuid4().hex
        self.active_id = job_id
        body = {'id': job_id, 'text': text, 'parameters': self.parameters,
                'context_silence_prefill': self.context_silence}
        if previous is not None:
            body['previous'] = {'text': previous['text'], 'codes': previous['codes']}
        samples = sequence = 0
        terminal = None
        try:
            with self._request('/v2/sliding/sentence', body) as response:
                while True:
                    line = response.readline(4 * 1024 * 1024 + 1)
                    if not line:
                        break
                    if len(line) > 4 * 1024 * 1024:
                        raise SlidingError('Oversized SSE event')
                    if not line.startswith(b'data:'):
                        continue
                    event = json.loads(line[5:])
                    if terminal is not None:
                        raise SlidingError('Event after completion')
                    kind = event.get('type')
                    if kind == 'AUDIO_CHUNK':
                        count = event.get('sample_count')
                        if (type(count) is not int or count <= 0 or event.get('sequence') != sequence
                                or event.get('sample_offset') != samples or event.get('sample_rate') != 44100
                                or event.get('format') != 'f32le'):
                            raise SlidingError('Invalid or noncontiguous PCM event')
                        raw = base64.b64decode(event['audio_base64'], validate=True)
                        if len(raw) != count * 4:
                            raise SlidingError('PCM length mismatch')
                        on_audio(raw)
                        samples += count
                        sequence += 1
                    elif kind == 'SENTENCE_FINISHED':
                        codes = event.get('codes')
                        valid = (isinstance(codes, list) and 0 < len(codes) <= 4096
                                 and all(isinstance(row, list) and len(row) == 10
                                         and all(type(value) is int and 0 <= value < 4096 for value in row)
                                         for row in codes))
                        expected_text = '' if previous is None else previous['text']
                        expected_frames = 0 if previous is None else len(previous['codes'])
                        if (not valid or event.get('text') != text or event.get('reason') != 'eoa'
                                or event.get('countdown') != 0 or event.get('samples') != samples
                                or event.get('audio_chunks') != sequence or samples != len(codes) * 2940
                                or event.get('previous_text') != expected_text or event.get('context_frames') != expected_frames):
                            raise SlidingError('Invalid sentence/token completion')
                        terminal = event
                    elif kind != 'SENTENCE_STATE':
                        raise SlidingError(f"{kind}: {event.get('reason')} (rows={event.get('generated_rows')}/{event.get('max_frames')})")
                    on_event(event)
            if terminal is None:
                raise SlidingError('SSE ended without natural EOA and current codes')
            return terminal
        except BaseException:
            try:
                self.stop()
            except Exception:
                pass
            raise
        finally:
            self.active_id = None

    def sequence(self, sentences, on_audio=lambda raw: None, on_event=lambda event: None):
        previous = None
        for text in sentences:
            if not text.strip():
                continue
            terminal = self.generate(text, previous, on_audio, on_event)
            # Keep only the actual current sentence for the next clean job.
            previous = {'text': terminal['text'], 'codes': terminal['codes']}
            yield terminal


def queued_lines(source):
    """Read future complete sentences while the current HTTP audio response is being consumed."""
    pending = queue.Queue(maxsize=8)
    sentinel = object()

    def read():
        try:
            for line in source:
                if len(line) > 256 * 1024:
                    raise ValueError('Input line exceeds the bounded client text input')
                pending.put(line)
        except Exception as error:
            pending.put(error)
        finally:
            pending.put(sentinel)

    threading.Thread(target=read, name='sliding-text-input', daemon=True).start()
    while True:
        item = pending.get()
        if item is sentinel:
            return
        if isinstance(item, Exception):
            raise item
        yield item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:5020')
    parser.add_argument('--speaker-embedding', type=Path, required=True, help='Existing speaker embedding .npy, not WAV')
    parser.add_argument('--language', default='ru')
    parser.add_argument('--sentence', action='append', help='One complete sentence; repeat this option')
    parser.add_argument('--text-file', type=Path, help='UTF-8, one complete sentence per line; otherwise stdin')
    parser.add_argument('--output', type=Path, help='Raw mono 44100 Hz float32 LE; otherwise writes audio to stdout')
    parser.add_argument('--context-silence-prefill', action='store_true', help='Experimental variant B; default is A')
    parser.add_argument('--seed', type=int, default=31)
    parser.add_argument('--max-tokens', type=int, default=600)
    args = parser.parse_args()
    parameters = {'language': args.language, 'speaker_mode': 'embedding',
                  'speaker_embedding_base64': base64.b64encode(args.speaker_embedding.read_bytes()).decode('ascii'),
                  'seed': args.seed, 'max_tokens': args.max_tokens, 'temperature': .5, 'top_p': .69, 'topk': 80,
                  'min_p': 0., 'repetition_window': 96, 'repetition_penalty': 2.4, 'silence_prefill_frames': 5,
                  'condition_values': {'speaking_rate': 17.964924787909027}}
    client = SlidingClient(args.base_url, parameters, args.context_silence_prefill)
    print('EXPERIMENTAL: A can fade/fail, B can get louder. No AGC; EOA is not transcript verification.', file=sys.stderr)
    client.verify()
    source = None
    output = args.output.open('wb') if args.output else sys.stdout.buffer
    try:
        if args.sentence:
            sentences = args.sentence
        else:
            source = args.text_file.open(encoding='utf-8') if args.text_file else sys.stdin
            sentences = queued_lines(source)
        def write(raw):
            output.write(raw)
            output.flush()
        for terminal in client.sequence(sentences, write):
            print(json.dumps({key: terminal.get(key) for key in ('type', 'samples', 'context_frames', 'prompt_rows', 'prefill_ms')}, ensure_ascii=False), file=sys.stderr)
    finally:
        if args.output:
            output.close()
        if source is not None and source is not sys.stdin:
            source.close()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
