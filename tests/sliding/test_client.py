import base64
import copy
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from sliding_client import SlidingClient, SlidingError, normalize_sentence, queued_lines


class FakeClient(SlidingClient):
    def __init__(self):
        super().__init__('http://localhost', {})
        self.requests = []
        self.mutate = lambda events: events
        self.audio_written = False

    def _request(self, path, body=None, timeout=None):
        import json
        self.requests.append((path, copy.deepcopy(body)))
        if path.endswith('/capabilities'):
            return io.BytesIO(json.dumps({'context_type': 'paired_text_and_teacher_forced_audio',
                                         'window_sentences': 2, 'persistent_lm_state': False}).encode())
        if path.endswith('/stop'):
            return io.BytesIO(b'{}')
        previous = body.get('previous', {})
        chunk = {'type': 'AUDIO_CHUNK', 'sequence': 0, 'sample_offset': 0, 'sample_count': 2940,
                 'sample_rate': 44100, 'format': 'f32le',
                 'audio_base64': base64.b64encode(bytes(2940 * 4)).decode()}
        terminal = {'type': 'SENTENCE_FINISHED', 'reason': 'eoa', 'countdown': 0,
                    'text': body['text'], 'previous_text': previous.get('text', ''),
                    'context_frames': len(previous.get('codes', [])), 'codes': [[len(self.requests)] * 10],
                    'samples': 2940, 'audio_chunks': 1}
        events = self.mutate([chunk, terminal])
        owner = self

        class Response(io.BytesIO):
            def readline(self, *args):
                if self.tell() and len(events) > 1:
                    owner.before_terminal = owner.audio_written
                return super().readline(*args)
        return Response(b''.join(b'data: ' + json.dumps(e).encode() + b'\n\n' for e in events))


class ClientTests(unittest.TestCase):
    def test_verify(self):
        self.assertFalse(FakeClient().verify()['persistent_lm_state'])

    def test_pair_stream_and_new_turn(self):
        client = FakeClient()
        def audio(raw):
            self.assertEqual(len(raw), 11760)
            client.audio_written = True
        results = list(client.sequence(['One.', 'Two.', 'Three!'], audio))
        requests = [b for p, b in client.requests if p.endswith('/sentence')]
        self.assertNotIn('previous', requests[0])
        for i in (1, 2):
            self.assertEqual(requests[i]['previous'], {'text': results[i-1]['text'], 'codes': results[i-1]['codes']})
        self.assertTrue(client.before_terminal)
        list(client.sequence(['New turn.'], audio))
        self.assertNotIn('previous', client.requests[-1][1])

    def test_reject_corrupt_stream_and_stop(self):
        cases = [lambda e: e[0].update(sequence=1), lambda e: e[0].update(sample_offset=1),
                 lambda e: e[0].update(audio_base64='bad!'), lambda e: e[1].update(samples=1),
                 lambda e: e[1].update(codes=[[4096]*10]), lambda e: e[1].update(context_frames=3),
                 lambda e: e[1].update(type='SENTENCE_ERROR', reason='frame_limit'),
                 lambda e: e.pop(), lambda e: e.append(e[0])]
        for mutation in cases:
            with self.subTest(mutation=mutation):
                client = FakeClient()
                def change(events):
                    mutation(events)
                    return events
                client.mutate = change
                with self.assertRaises((SlidingError, ValueError)):
                    client.generate('Test.')
                self.assertTrue(client.requests[-1][0].endswith('/stop'))
                self.assertIsNone(client.active_id)

    def test_quotes(self):
        for source, expected in [(' работает!» ', 'работает!'), ('«Привет!»', '«Привет!»'),
                                 ('"Hello!"', '"Hello!"'), ('Hello!"', 'Hello!'),
                                 ('word»', 'word»'), ('', '')]:
            self.assertEqual(normalize_sentence(source), expected)

    def test_normalized_context(self):
        client = FakeClient()
        list(client.sequence(['Hello!»', 'Next.']))
        self.assertEqual(client.requests[1][1]['previous']['text'], 'Hello!')

    def test_queued_lines(self):
        self.assertEqual(list(queued_lines(['a', 'b'])), ['a', 'b'])
        with self.assertRaises(ValueError):
            list(queued_lines(['x' * (256 * 1024 + 1)]))


if __name__ == '__main__':
    unittest.main()
