# ZONOS3-Mini-Sliding-Window

**Экспериментальная версия ZONOS3-Mini со скользящим текстово-аудиоокном для более связной интонации между предложениями.**

[Наша Windows-сборка · sliding-v0.1.1](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/tag/sliding-v0.1.1) · [Windows build](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/actions/workflows/windows-sliding.yml) · [API](docs/SLIDING-WINDOW.md) · [Known limitations](docs/SLIDING-VALIDATION.md) · [Upstream documentation](README-UPSTREAM.md)

## Скачать готовую Sliding Window сборку

**Рекомендуемый вариант: [скачать CPU + Vulkan ZIP](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/download/sliding-v0.1.1/zonos3-mini-sliding-window-windows-x64-vulkan.zip)** — оба backend со Sliding Window A/B, без зависимости от CUDA/NVIDIA.

| Архив нашей сборки `sliding-v0.1.1` | Поддерживаемые backend |
|---|---|
| **[CPU + Vulkan](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/download/sliding-v0.1.1/zonos3-mini-sliding-window-windows-x64-vulkan.zip)** | CPU и Vulkan, включая Sliding Window A/B |
| [Только CPU](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/download/sliding-v0.1.1/zonos3-mini-sliding-window-windows-x64-cpu.zip) | CPU, включая Sliding Window A/B |
| [CPU + CUDA + Vulkan](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/download/sliding-v0.1.1/zonos3-mini-sliding-window-windows-x64-cuda.zip) | Все три backend; требуется NVIDIA driver даже при выборе CPU/Vulkan |

Это **новая сборка из коммита `c9f5e03`**, успешно собранная [GitHub Actions](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/actions/runs/53035914990). [Страница именно этого release и SHA256-файлы](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/tag/sliding-v0.1.1).

> **Не скачивайте старые `unified-v*`: в них нет Sliding Window.** Ссылка GitHub «Latest» / `/releases/latest` может указывать на старый stable release, поскольку наша версия опубликована как экспериментальный prerelease. Используйте прямые ссылки выше.

Основано на [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini), с базой Windows-порта `7148c97` от 3 декабря 2026. Модель, её веса и Python import names не переименованы. MIT License и upstream attribution сохранены.

> **Это эксперимент, не обещание стабильной интонации на любом тексте.** A может затухать и достигать лимита генерации; B может повышать громкость. На одном из длинных прогонов A остановился на 55-м предложении (`600/600` rows), B завершил 100 по протоколу, но качество длинной речи не принято. Успешный EOA не доказывает полноту произнесения. Эмоциональное управление и автоматическая компенсация громкости в экспериментальном клиенте не используются.

## Что изменено

```text
P1           → генерируется P1
P1 + P2      → контекст: текст и фактические аудиотокены P1; вывод: только P2
     P2 + P3 → контекст: текст и фактические аудиотокены P2; вывод: только P3
```

- На каждое предложение — чистый native generation job: без переноса KV/GDN/convolution/sampler state.
- Веса и сервер остаются загруженными; окно не накапливает историю ответа.
- Предыдущее аудио передаётся обычными codec IDs, без WAV/re-encoding и без EOA предыдущего предложения.
- Это **paired text/audio prompting**, а не подмена предыдущего текста обычным speaker reference.
- PCM нового предложения передаётся по мере генерации; предыдущая речь повторно не выдаётся.
- Отмена привязана к конкретному job, включая STOP-before-dispatch и cooperative prefill cancellation.
- Нет старого `/v2/sessions` API, checkpoint/replay, принудительного EOA и новых ACI-масок.

## Скачать и запустить на Windows

1. Скачайте нужный ZIP по прямой ссылке из раздела выше или со страницы **[нашего release `sliding-v0.1.1`](https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window/releases/tag/sliding-v0.1.1)**. Для CPU и Vulkan выбирайте **CPU + Vulkan**; компилировать сервер самостоятельно не нужно.
2. Распакуйте **весь** ZIP в отдельную папку. Рядом с сервером должны остаться его DLL и утилиты.
3. Поместите совместимые GGUF-модели в `models`: `backbone-ptq.gguf`, `zac-keep2.gguf`, `spk-encoder.gguf` (последняя нужна для создания голосового embedding). Модели доступны отдельно в [официальном model repository](https://huggingface.co/Zyphra/ZONOS3-Mini).
4. Запустите:

```powershell
.\start-sliding.ps1 -ModelDir .\models -Backend cuda -Device 0
# Для Vulkan архива (или CUDA+Vulkan на NVIDIA):
.\start-sliding.ps1 -ModelDir .\models -Backend vulkan -Device 0
# CPU доступен во всех вариантах:
.\start-sliding.ps1 -ModelDir .\models -Backend cpu
```

Проверка версии API:

```powershell
Invoke-RestMethod http://127.0.0.1:5020/v2/sliding/capabilities
```

В ответе должны быть `context_type=paired_text_and_teacher_forced_audio`, `window_sentences=2` и `persistent_lm_state=false`.

**Важно:** старые `unified-v*` releases не содержат Sliding Window. Новые Windows ZIP собираются GitHub Actions из `main` и публикуются только после успешной сборки и smoke checks. Если Action ещё выполняется, новый ZIP пока недоступен.

### Использование окна

ZIP содержит runtime/API, а не отдельное приложение NeuralSoul. Нужен клиент, который передаёт предыдущее предложение и его коды: актуальная интеграция NeuralSoul либо включённый Python reference client (только standard library):

```powershell
python .\sliding_client.py --speaker-embedding .\voice.embedding.npy --output speech.f32le `
  --sentence "За окном светит солнце." `
  --sentence "На столе остывает кофе, а в комнате тихо мурлычет кот." `
  --sentence "Скоро прибудет поезд, и начнётся новый день."
```

`speech.f32le` записывается потоково: mono float32 LE, 44100 Hz. Для варианта B добавьте `--context-silence-prefill`; по умолчанию API использует A. Можно передавать завершённые предложения построчно через stdin; ограниченная очередь читает следующий текст параллельно текущему запросу. Клиент не добавляет gain/AGC. Остановка: Ctrl+C.

Один EXE поддерживает независимый `/v2/generate` и новое окно. Выключение окна в клиенте не требует другой сборки. В NeuralSoul runtime размещается в `runtime/zonos3-sliding`, включая DLL и speaker encoder; после выбора режима A/B нужно переподключить TTS.

### Поддержка backend

Sliding Window A/B использует одинаковый paired protocol на CPU, Vulkan и CUDA; Vulkan не требует выключения окна. Backend выбирается явно, не по наличию отдельного `ggml-vulkan.dll` (он может быть статически включён). `capabilities.backend` сообщает фактический backend; несовпадение с выбором клиента — ошибка, не разрешение незаметного CPU fallback.

Для машины без NVIDIA driver выбирайте Vulkan ZIP (CPU + Vulkan) либо CPU-only ZIP. GPU требует совместимого Vulkan driver; SDK не нужен для запуска. CUDA toolkit не требуется для использования CUDA ZIP, но нужен установленный NVIDIA driver. CI включает CUDA architectures 75/86/89/120. Launcher автоматически выбирает backend архива, если `-Backend` не указан; `-Device` — индекс устройства именно выбранного native backend, не универсальный индекс Windows/CUDA. **Metal не проверен.** Результаты локальных проверок и ограничения качества перечислены отдельно в validation report.

## Сборка из исходников

```powershell
git clone https://github.com/Geradinplay/ZONOS3-Mini-Sliding-Window.git
cd ZONOS3-Mini-Sliding-Window
git submodule update --init servers/ggml/ggml third_party/zyphra-textnorm
# В x64 Developer PowerShell с CMake, Ninja, Rust и CUDA Toolkit:
cmake -S servers/ggml -B build/sliding -G Ninja -DCMAKE_BUILD_TYPE=Release `
  -DBUILD_TESTING=OFF -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_VULKAN=ON `
  "-DCMAKE_CUDA_ARCHITECTURES=75;86;89;120" "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"
cmake --build build/sliding --target zonos3-server spk-encoder-cli --parallel 2
```

Для Vulkan + CPU задайте `-DGGML_CUDA=OFF -DGGML_VULKAN=ON` (нужен Vulkan SDK / `VULKAN_SDK`, без CUDA Toolkit). Для CPU-only задайте `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF`. Обычная сборка использует pinned ggml submodule и оригинальные patch-файлы; не требует старого runtime или библиотек с компьютера автора.

```powershell
python -m unittest discover -s tests/sliding -v
```

Upstream backend/API documentation сохранена в [README-UPSTREAM.md](README-UPSTREAM.md). Новые `/v2/sliding/*` routes реализованы **только C++/ggml-сервером**; Python/MLX/browser backends не приобретают их автоматически.
