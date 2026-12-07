# tiny-voice

**An offline, embeddable voice recognition engine with user-expandable vocabulary for resource-constrained devices.**

Add a device called "Jabba-dabba", say its name eight times to the device, and control it by voice. No internet, no retraining, no reflashing. The first target is the **M5Stack Core2** (original ESP32, built-in microphone and touchscreen). Home automation is the reference application.

How it works: a small neural network (about 64k weights, roughly 64 KB as int8) turns any spoken word into 64 numbers, an *embedding*. Recordings of the same word land close together, and different words land far apart. Enrolling a new name means storing the average of its eight embeddings. Recognising one means finding the closest stored name, and answering "unknown" when nothing is close enough. The network's weights never change on the device.

| Document | What's in it |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | The plan: modules, key decisions with evidence, roadmap (phases 1–7), risks, prior art |
| [docs/ENCODER.md](docs/ENCODER.md) | Phase 1, hands-on: what the encoder is, how it's trained and measured, how to reproduce every number, results |
| [docs/DEVICE.md](docs/DEVICE.md) | Phase 2: the encoder on the Core2. int8 engine, flashing, enrolling "Jabba-dabba", measuring |
| [docs/TRAINING.md](docs/TRAINING.md) | The original fixed six-command classifier (Edge Impulse). Kept as a baseline. |

**Status:** Phase 1 (the acoustic encoder, on a computer) has proven the core claim. Enrolling an unseen word from 5 recordings by the same person: 97% closed-set, 86% accepted with 0.6% wrong-word at a 5% false-accept rate, and no measurable loss as int8 in simulation. Known weak spots are background speech and other speakers. Results: [docs/ENCODER.md §7](docs/ENCODER.md#7-results). Phase 2 (on the Core2) runs on the device: the C++ int8 engine matches TypeScript bit for bit, and recognising a word takes 227 ms on the Core2 (measured). Through the Core2's own microphone (one speaker, 12 words, quiet room), the closest word was right 95.8% of the time; the default rule recognised 65.3%, said "not sure" to the rest but one, and accepted none of 30 untaught words. The threshold looks too cautious for this microphone, and more speakers are next ([docs/DEVICE.md §7](docs/DEVICE.md#7-results)).

## Try it with your own voice

The trained model is in the repository (`models/encoder/ge2e-64/device/model.json`), so this needs no training and no datasets:

```bash
npm install
```

```bash
npm run playground
```

Open http://localhost:5180 in Chrome or Safari and allow the microphone. Teach it a word with 8 recordings, then say it. The page shows each step: the sound, the spectrogram the model sees, the 64-number fingerprint and the comparison. "Test yourself" scores it on your voice. It runs the same int8 arithmetic as the Core2. Audio is never saved; taught words are kept as fingerprints in `.playground/` (git-ignored).

The same page also works as a **Hugging Face Space**, with the engine running inside the visitor's browser instead of on a server: `npm run space:build`, try it locally with `npm run space:serve` (http://localhost:5181), and upload it as a private Space with `npm run space:publish`.

## Quick start: the embedding encoder

Requires Node.js 24+ on macOS (Apple Silicon recommended: training uses the GPU through WebGPU/Metal). No Python, no Docker.

```bash
npm install
```

```bash
npm run corpus:speech-commands
```

```bash
npm run corpus:mswc:plan
```

```bash
npm run corpus:mswc
```

```bash
npm run encoder:train -- --run ge2e-64
```

```bash
npm run encoder:evaluate -- --run ge2e-64 --baselines
```

| Command | What it does |
|---|---|
| `npm run corpus:speech-commands` | Google Speech Commands v2 (CC BY 4.0) → log-Mel features. **Evaluation only.** Downloads 2.4 GB, deletes it after extraction. |
| `npm run corpus:mswc:plan` | Chooses which MSWC English archives to stream (1,000 training words plus held-out dev and test words) |
| `npm run corpus:mswc` | Streams those archives (15.1 GB) and keeps about 460 MB of features. Resumable. |
| `npm run corpus:kokoro-names` | Synthetic invented-name evaluation set (Kokoro), evaluation only |
| `npm run encoder:train` | Trains the encoder on the GPU. `--quick` for a smoke test; `--set key=value` to override `config/encoder.json`. |
| `npm run encoder:evaluate` | Few-shot evaluation on unseen words and speakers, noisy queries, int8 simulation; `--baselines` adds DTW, raw-feature and untrained baselines |
| `npm run encoder:comparisons` / `encoder:compare` | Trains and evaluates the embedding-size (32/64/128) and loss (GE2E/triplet/softmax) comparisons at an equal budget / prints the side-by-side table |
| `npm run device:export` | Builds the int8 model, measures exact device accuracy, writes the C++ model sources and golden test vectors |
| `npm run device:test` | Compiles the C++ engine on the Mac and checks it bit for bit against TypeScript |
| `npm run device:mic-test` | Measures accuracy through the Core2's microphone: teach 12 words, then 102 blind prompts; the Core2 computes the fingerprints, no audio is kept (`-- --phase far`, `noise`, `guest` for more conditions) |
| `npm run device:mic-score` | The results of that test: recognised, not sure, wrong word, untaught words accepted, other thresholds, time per word |
| `npm run device:record` | Records WAV clips through the Core2 microphone over USB (git-ignored: it is your voice) |
| `npm run device:screenshot` | PNGs of the Core2's screen over USB into `screenshots/` (git-ignored); `-- --all` captures every screen with sample data |
| `npm run playground` | Local web page: teach and test words with your own voice, using the device engine (see above) |
| `npm run space:build` / `space:serve` / `space:publish` | Builds the Hugging Face Space in `space/` (git-ignored): the playground page with the engine running in the browser, no server. Serves it at http://localhost:5181 / uploads it as a **private** Space (`<you>/tiny-voice`), token from `HF_TOKEN` only. |
| `npm run hf:publish` | Uploads the model card, model, reports, LICENSE and NOTICE to a **private** Hugging Face model repo (`<you>/tiny-voice`). The token is read from `HF_TOKEN` only. `-- --dry-run` lists the files without uploading. |
| `npm test` / `npm run typecheck` | Unit tests (`node:test`) / TypeScript checks |

## The fixed-vocabulary baseline (original pipeline)

The original pipeline generates a synthetic six-class dataset ("lights on/off", "fan on/off", unknown, silence) with Kokoro TTS and trains a classifier in Edge Impulse. It stays as the conventional baseline required by the evaluation plan.

| Command | What it does |
|---|---|
| `npm run generate:demo -- --play` | A few clean and augmented samples per class into `dataset-demo/` |
| `npm run generate` | The full synthetic dataset into `dataset/`. Resumable. |
| `npm run dataset:validate` / `dataset:stats` | Format, leakage and completeness checks / statistics |
| `npm run dataset:upload` | Edge Impulse ingestion, preserving splits (needs `EI_API_KEY` in `.env`; see `.env.example`) |

All dataset generation is seeded and reproducible.

## Repository layout

```
config/encoder.json   encoder: corpora, held-out words, model, training, augmentation, evaluation
config/commands.json  fixed-vocabulary baseline dataset
src/features/         log-Mel front end (the spec the firmware must match)
src/corpus/           corpus importers → compact feature stores in corpora/
src/encoder/          model, losses, augmentation, training, evaluation, int8 simulation
src/fewshot/          enrolment and matching (as on the device), protocols, metrics, DTW baseline
src/generate/ …       Kokoro synthetic speech (baseline dataset, invented names)
src/device/           exact int8 device engine (TypeScript), Core2 audio pipeline, model export, host-test runner, Core2 recorder
src/playground/       npm run playground: local server + web page to try the engine with your voice;
                      core.ts is the engine behind both the server and the Hugging Face Space (browser.ts)
firmware/             PlatformIO project: Core2 app, portable C++ engine (lib/tiny_voice), host test
models/encoder/<run>/ training runs: config, log, checkpoints, evaluation report
```

## Licenses and data provenance

- tiny-voice (code and trained model) is licensed under [Apache-2.0](LICENSE), © 2026 Sebastian Solano (juansebsol). If you redistribute it, changed or not, keep the [NOTICE](NOTICE) file with it. To cite it, use [CITATION.cff](CITATION.cff) (GitHub's "Cite this repository" button).
- **Google Speech Commands v2**: CC BY 4.0 (Warden 2018). **Multilingual Spoken Words Corpus**: CC BY 4.0 (Mazumder et al. 2021); its terms also forbid attempting to identify speakers, so only hashed speaker IDs are kept. Attribute both when publishing models or results.
- Kokoro-82M and kokoro-js: Apache-2.0. phonemizer.js bundles eSpeak NG (GPL-3.0); we install it from npm and do not redistribute it.
- TensorFlow.js: Apache-2.0. `webgpu` npm package: MIT, bundling Google's Dawn (BSD-3-Clause). Development tools only; nothing from them ships on the device.
- Background-noise datasets have their own licenses; see [noise/README.md](noise/README.md).
- Check Edge Impulse's terms before redistributing exported libraries.
