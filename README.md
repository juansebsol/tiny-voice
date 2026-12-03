# tiny-voice

Ultra-lightweight, offline voice-command recognition for microcontrollers. The first target is the **M5Stack Core2** (original ESP32): push-to-talk, 2-second window, 6 classes, no cloud, no extra hardware.

| Class | Spoken command |
|---|---|
| `lights_on` | "Lights on" |
| `lights_off` | "Lights off" |
| `fan_on` | "Fan on" |
| `fan_off` | "Fan off" |
| `unknown` | Unrelated speech and sound-alikes |
| `silence` | Silence and background noise |

The model is a small CNN on MFCC features. It is trained from scratch (no pretrained weights) in Edge Impulse, quantized to int8, and runs on-device as C++.

**Start here → [docs/TRAINING.md](docs/TRAINING.md)**, a hands-on course from dataset to firmware.

## Quick start

Requires Node.js 24+ on macOS. No Python, no Docker.

```bash
npm install
```

```bash
npm run generate:demo -- --play
```

```bash
npm run generate
```

```bash
npm run dataset:validate
```

```bash
npm run dataset:stats
```

```bash
cp .env.example .env
```

Put your Edge Impulse API key in `.env`, then:

```bash
npm run dataset:upload -- --dry-run
```

```bash
npm run dataset:upload
```

| Command | What it does |
|---|---|
| `npm run generate:demo` | A few clean and augmented samples per class into `dataset-demo/` (`-- --play` plays them) |
| `npm run generate` | The full dataset into `dataset/`. Resumable. Options: `--limit N`, `--only a,b`, `--dry-run`, `--clean` |
| `npm run dataset:validate` | Format, truncation, leakage and completeness checks. Exits 1 on errors |
| `npm run dataset:stats` | Class/split/voice counts, timing, augmentation coverage |
| `npm run dataset:upload` | Edge Impulse ingestion API, preserving splits and metadata. Resumable. Options: `--dry-run`, `--split`, `--validation-mode` |
| `npm test` / `npm run typecheck` | Unit tests (`node:test`) / TypeScript checks |

## How the dataset is made

`config/commands.json` is the single source of truth: phrases, sample counts, voices, splits and augmentation ranges.

1. **Plan.** Every sample gets a stable id and a split *before* any audio exists. Splits are decided by **speaker**: 20 Kokoro voices for training, 4 for validation, 4 for testing, balanced by accent and gender.
2. **Speak.** [kokoro-js](https://www.npmjs.com/package/kokoro-js) runs [Kokoro-82M](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) locally. It uses all 28 American and British English voices, with randomized tempo and pitch.
3. **Process.** The audio is trimmed and resampled from 24 kHz to 16 kHz (windowed sinc, anti-aliased), then placed at a random position in a 2 s window. Speech is never truncated.
4. **Augment.** Room reverb, microphone band-limiting and clipping, background noise at 5–30 dB SNR (procedural, or your own recordings in `noise/`), and an electronic noise floor.
5. **Write.** Each sample becomes a 16 kHz mono 16-bit PCM WAV, plus a line in `dataset/manifest.jsonl` recording every parameter used.

Generation is deterministic: the same seed and config give bit-identical files. It is also resumable: Ctrl+C at any point, then rerun.

## Licenses and data provenance

- This repository's code is yours to license. Choose a license before publishing (Apache-2.0 is consistent with the dependencies).
- Kokoro-82M (weights and voices) and kokoro-js are **Apache-2.0**. phonemizer.js bundles eSpeak NG (**GPL-3.0**); we install it from npm and do not redistribute it.
- Background-noise datasets have their own licenses. See [noise/README.md](noise/README.md).
- Check Edge Impulse's terms before redistributing models or exported libraries. See [TRAINING.md §19](docs/TRAINING.md#19-publishing-the-model-on-hugging-face).
