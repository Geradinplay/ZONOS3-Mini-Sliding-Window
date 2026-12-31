"""Opt-in real-model smoke against an already running server. No recordings are retained."""
import argparse
import base64
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from sliding_client import SlidingClient, SlidingError


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--embedding', type=Path, required=True)
    parser.add_argument('--backend', choices=('cpu', 'vulkan', 'cuda'), required=True)
    args = parser.parse_args()
    parameters = {'language': 'ru', 'speaker_mode': 'embedding',
                  'speaker_embedding_base64': base64.b64encode(args.embedding.read_bytes()).decode(),
                  'seed': 31, 'max_tokens': 600, 'temperature': .5, 'top_p': .69, 'topk': 80,
                  'min_p': 0., 'repetition_window': 96, 'repetition_penalty': 2.4,
                  'silence_prefill_frames': 5, 'condition_values': {'speaking_rate': 18.}}
    for silence in (False, True):
        client = SlidingClient(args.base_url, parameters, silence)
        caps = client.verify()
        assert caps['backend'].lower().startswith(args.backend), caps
        sentences = ['Проверка первого предложения завершена.',
                     'Следующее предложение использует скользящее окно.',
                     'Все слова должны прозвучать до самого конца!']
        frames = []
        for terminal in client.sequence(sentences):
            frames.append(len(terminal['codes']))
            assert terminal['context_frames'] == (frames[-2] if len(frames) > 1 else 0)
        independent = []
        for _ in range(2):
            digest = hashlib.sha256()
            terminal = client.generate('Новый независимый ответ завершён.', on_audio=digest.update)
            assert terminal['context_frames'] == 0
            independent.append((digest.hexdigest(), terminal['codes']))
        assert independent[0] == independent[1], 'Repeated independent turns differ'
        stopped = False
        def cancel_on_audio(raw):
            nonlocal stopped
            if not stopped:
                stopped = True
                client.stop()
        try:
            client.generate('Сейчас проверяем остановку потоковой генерации, после которой новый ответ должен работать.',
                            on_audio=cancel_on_audio)
        except SlidingError as error:
            assert 'SENTENCE_STOPPED' in str(error), error
        else:
            raise AssertionError('STOP did not cancel the current sentence')
        assert stopped
        client.generate('После остановки синтез снова работает!')
        print(f'PASS {args.backend} {"B" if silence else "A"}: three paired sentences, repeated clean turns, STOP/new turn; qualityValidated=false', flush=True)


if __name__ == '__main__':
    main()
