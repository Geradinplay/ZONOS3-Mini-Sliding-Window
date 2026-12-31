# Validation and known failures — experimental, not quality accepted

These observations come from local Windows tests, not from unperformed GitHub GPU listening tests. The publication workflow smoke-checks binaries and the API; GitHub-hosted Windows runners do not provide the GPUs/real weights used below. A successful build or random-fixture test is not voice-quality validation.

## CPU and Vulkan adaptation

The source-built CPU+Vulkan runtime passed random-fixture API checks on both backends, including exact previous-pair acceptance, contiguous PCM counters, STOP-before-dispatch and the next independent job. `ZONOS3_BACKEND` makes backend selection explicit; capabilities report the actual backbone backend/device instead of assuming support from an EXE/DLL filename.

With real local GGUF weights and the same supplied speaker embedding, **CPU (Ryzen 5 5600) and Vulkan (RTX 2060) each passed A and B** in `tests/sliding/model_smoke.py`: three paired sentences, two repeated independent turns with identical PCM hashes/codes, cancellation on streamed audio, and a successful new independent sentence afterward. The probe retained no recordings, did not change generation limits, did not force EOA, and did not apply gain. This is a short functional pass, not long-run transcript/listening acceptance or a guarantee for all Vulkan vendors/drivers.

For optional local validation, start the desired backend and run:

```powershell
python tests/sliding/model_smoke.py --base-url http://127.0.0.1:5020 --backend vulkan --embedding path/to/voice.embedding.npy
```

## Functional results

- Original release identity was checked against commit `7148c9794ceda62405d6c7d24fb5f19b57d5f1d1`, Actions run `47163564132`, release `unified-v0.3.1`. Backbone/ZAC/steer models matched the local application by SHA256.
- Short native 1/2/3/10 and long 100-window tests checked PCM sequence/offsets, delayed boundary cells, ordinary code export, natural EOA and exact sample counts.
- Java queue tests checked late text, END with pending sentences, distinct generation/playback fences, generation before prior playback ends, STOP before dispatch/during prefill/during generation, and independent turns without reloading weights.
- Across 100 independent prompts, the experimental endpoint with no previous pair produced PCM byte-identical to the original server. Independent repeated Java turns returned identical codes.
- Installed integration smoke tests for A/B, STOP/next reply, the reported quoted sentence and independent CPU/CUDA requests passed. The same single experimental EXE can serve independent requests and Sliding Window; no old managed-native-session build is required.

## Long-run quality failures

One 100-sentence numbered Russian test, seed31/temperature .5/top_p .69/topk80/repetition_penalty2.4/window96, speaking_rate17.9649, max600, silence5, same averaged speaker embedding:

| Mode | RMS min / median / max | Normalized exact Whisper matches | Exact final word | ASR WER |
|---|---|---:|---:|---:|
| Original independent | .00418 / .01328 / .07376 | 97/100 | 98/100 | .0064 |
| Modified legacy independent baseline | .00412 / .01460 / .05560 | 96/100 | 96/100 | .0085 |
| Sliding A | .0000899 / .001068 / .17253 | 74/100 | 83/100 | .1123 |
| Sliding B | .00543 / .19508 / .33877 | 87/100 | 90/100 | .0360 |

ASR flags are not human-verified phonetic ground truth. Only ASR copies were resampled/amplified; original generated recordings were not normalized. No personal voices/recordings/embeddings are included in this repository or release.

Twenty identical sentences also drifted: A first/last RMS .016225/.001613; B .016225/.198288. This is not explained solely by changing text. Same-token decoding with 0/30/full previous decoder context did not restore the very quiet A outputs; insufficient ZAC warmup alone is not an adequate explanation. An independently generated previous-audio oracle improved some cases, but substituting it for the actually heard P1 is **not an allowed repair**.

On a later installed RTX 2060 test (speaking_rate18, other settings above), **A completed 54 sentences and failed at sentence 55 with `generatedRows=600/maxFrames=600`**. A repeat reproduced the same failure. The client stopped rather than increasing the budget or forcing EOA. B completed 100 plus cancellation/independent-turn checks, but that is a protocol pass, not long-run quality acceptance.

The short quoted `Проверка TTS: «Привет! … звук работает!»` regression was recognized completely by Whisper for A/B after orphan-closing-quote normalization. Physical-device listening of the new publication has not been performed.

## Performance/memory observations

On RTX 5060 Ti, the initial A100/B100 runs had median client TTFA about 120 ms; native prefill median about 14.1 ms; RTF .090/.094; maximum prompt rows 140/133. These are local-run measurements, not cross-platform guarantees. Original legacy HTTP and SSE TTFA were measured at different transport boundaries and should not be compared as pure model latency.

RSS rose and fluctuated: A roughly 650→peak1064→final1037 MB; B 650→peak1196→final1081 MB. Neither an unbounded leak nor a strict plateau is proven by that duration. A separate B100 RTX 2060 probe measured driver **whole-device**, not per-process, allocation 148→peak1818→148 MiB after server exit, with late samples around1798–1802 MiB.

One RTX 2060 STOP run measured ack roughly .96 ms in prefill and3.01 ms in sampling, terminal after about1.66/4.16 ms respectively. This is not a worst-case bound or measured speaker shutdown latency.

## Next research, not a hidden workaround

Compare continuation layout/history/alignment against a documented model reference using the same supplied P1 codes and multiple seeds/diverse texts. Fix only concrete mismatches. If the reference also drifts, discuss explicit model support for continuation rather than declaring the architecture incapable in advance. Do not mask defects with gain, larger token/ACI limits, forced EOA, old-session accumulation or fabricated previous audio.
