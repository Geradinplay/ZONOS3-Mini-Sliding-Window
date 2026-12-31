"""Random-fixture API smoke, not speech-quality validation. No external packages."""
import argparse
import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('server', 'backbone', 'zac'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'vulkan', 'cuda'), default='cpu')
    parser.add_argument('--device', default='0', help='Native enumeration index for the chosen backend')
    args = parser.parse_args()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data=data, headers={'Content-Type': 'application/json'})
        return urllib.request.urlopen(req, timeout=30)

    with tempfile.TemporaryFile(mode='w+b') as log:
        env = dict(os.environ, ZONOS3_BACKEND=args.backend)
        env.pop('GGML_VK_VISIBLE_DEVICES', None)
        env['CUDA_VISIBLE_DEVICES'] = args.device if args.backend == 'cuda' else '-1'
        if args.backend == 'vulkan':
            env.pop('GGML_DISABLE_VULKAN', None)
            env['GGML_VK_VISIBLE_DEVICES'] = args.device
        else:
            env['GGML_DISABLE_VULKAN'] = '1'
        process = subprocess.Popen([str(args.server.resolve()), str(args.backbone.resolve()), '--zac',
                                    str(args.zac.resolve()), '--cpu' if args.backend == 'cpu' else '--gpu', '--host', '127.0.0.1',
                                    '--port', str(port), '--batch', '1', '--max', '32', '--zac-threads', '1'],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 120
            while True:
                if process.poll() is not None:
                    raise RuntimeError('Server exited before readiness')
                try:
                    with request('/v2/sliding/capabilities') as response:
                        caps = json.load(response)
                    break
                except (OSError, urllib.error.URLError):
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Server readiness timed out')
                    time.sleep(.2)
            assert caps['window_sentences'] == 2 and caps['persistent_lm_state'] is False
            assert caps['context_type'] == 'paired_text_and_teacher_forced_audio'
            assert caps['backend'].lower().startswith(args.backend), caps
            with request('/v2/sliding/jobs/ci-stop/stop', {}) as response:
                assert json.load(response)['stopped'] is True
            for invalid in ({'id': 'bad!', 'text': 'Test.'},
                            {'id': 'missing-pair', 'text': 'Test.', 'previous': {'text': 'Previous.'}},
                            {'id': 'bad-code', 'text': 'Test.', 'previous': {'text': 'Previous.', 'codes': [[-1]*10]}}):
                try:
                    request('/v2/sliding/sentence', invalid).close()
                except urllib.error.HTTPError as error:
                    assert error.code == 422, error.read()
                else:
                    raise AssertionError('Malformed request accepted')
            for job_id in ('ci-stop', 'ci-after-stop'):
                with request('/v2/sliding/sentence', {'id': job_id, 'text': 'CI smoke test.',
                             'parameters': {'max_tokens': 16, 'seed': 31}}) as response:
                    events = [json.loads(line[5:]) for line in response if line.startswith(b'data:')]
                terminal = events[-1]
                if job_id == 'ci-stop':
                    assert terminal['type'] == 'SENTENCE_STOPPED', terminal
                    assert terminal['samples'] == 0, terminal
                else:
                    # Random fixtures need not reach natural EOA; assert an honest terminal, never a false pass.
                    assert terminal['type'] in ('SENTENCE_FINISHED', 'SENTENCE_ERROR'), terminal
                    assert terminal['context_frames'] == 0, terminal
                assert terminal['id'] == job_id
            previous = {'text': 'Previous fixture sentence.', 'codes': [[0]*10 for _ in range(4)]}
            with request('/v2/sliding/sentence', {'id': 'ci-pair', 'text': 'Current fixture sentence.',
                         'previous': previous, 'parameters': {'max_tokens': 32, 'seed': 31}}) as response:
                samples = chunks = 0
                terminal = None
                for line in response:
                    if not line.startswith(b'data:'):
                        continue
                    event = json.loads(line[5:])
                    assert terminal is None, 'Event after terminal'
                    if event['type'] == 'AUDIO_CHUNK':
                        assert event['sequence'] == chunks and event['sample_offset'] == samples
                        assert len(base64.b64decode(event['audio_base64'], validate=True)) == event['sample_count']*4
                        samples += event['sample_count']
                        chunks += 1
                    elif event['type'] in ('SENTENCE_FINISHED', 'SENTENCE_ERROR'):
                        terminal = event
                assert terminal is not None
                assert terminal['previous_text'] == previous['text'] and terminal['context_frames'] == 4
                assert terminal['decode_context_frames'] == 4
                assert terminal['samples'] == samples and terminal['audio_chunks'] == chunks
                if terminal['type'] == 'SENTENCE_FINISHED':
                    assert samples == len(terminal['codes'])*2940
            unavailable = dict(env, ZONOS3_BACKEND='vulkan', GGML_DISABLE_VULKAN='1', CUDA_VISIBLE_DEVICES='-1')
            rejected = subprocess.run([str(args.server.resolve()), str(args.backbone.resolve()), '--zac',
                                      str(args.zac.resolve()), '--gpu', '--port', str(port)],
                                     env=unavailable, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
            assert rejected.returncode != 0 and b'refusing fallback' in rejected.stdout, rejected.stdout
            print(f'PASS {args.backend}: capabilities, validation, STOP, clean next job and paired PCM counters (random fixtures).')
        except BaseException:
            log.seek(0)
            sys.stderr.write(log.read().decode(errors='replace'))
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    main()
