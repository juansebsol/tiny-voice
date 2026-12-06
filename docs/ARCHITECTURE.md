# TinyVoice architecture and roadmap

> **An offline, embeddable voice recognition engine with user-expandable vocabulary for resource-constrained devices.**

This document is the implementation plan for turning TinyVoice from a fixed six-word classifier into an engine whose vocabulary users extend on the device: record a new name five times, and it works, with no retraining, no reflashing and no cloud. It records the decisions made so far, why they were made, and what each phase must prove before the next one starts.

For the hands-on explanation of the first milestone (training the encoder and measuring it), see [ENCODER.md](ENCODER.md). The original fixed-vocabulary course in [TRAINING.md](TRAINING.md) is kept: its classifier is now one of the baselines.

---

## 1. The core idea in one picture

```
                         trained once, on a Mac              fixed weights, on the ESP32
                    ┌──────────────────────────────┐   ┌──────────────────────────────────────┐
 1 s of 16 kHz  →   │ log-Mel front end (49 × 40)  │ → │ acoustic encoder (DS-CNN, ~65k int8) │ →  64 numbers
 audio              └──────────────────────────────┘   └──────────────────────────────────────┘     (an "embedding")

 ENROL "Jabba-dabba":  8 recordings → 8 embeddings → average → prototype → saved in flash with device_004
 RECOGNISE:            new recording → embedding → cosine similarity to every prototype
                       → best ≥ threshold AND clearly ahead of the runner-up?  yes → device_004
                                                                                no  → "unknown"
```

The neural network never learns "Jabba-dabba". It has learned something more general: **how to turn any short spoken word into a point in a 64-dimensional space**, so that repetitions of the same word land close together and different words land far apart. Enrolling a word means storing where it lands. That is why the vocabulary can grow without changing a single weight, and why the number of devices is unrelated to the network's output size.

The three concepts from the brief map onto the system like this:

| Concept | How TinyVoice does it | Changes when the vocabulary changes? |
|---|---|---|
| **Action recognition** (turn on, turn off, stop, cancel) | Built-in prototypes computed from many speakers at build time, matched by the same encoder (§4.6). Optionally a small dedicated head later. | No |
| **Dynamic vocabulary** (user-enrolled names) | Prototypes enrolled on the device, stored in flash | Only the stored list |
| **Command composition** | A parser combines one action and one target into a structured event, then validates it (§4.7–4.8) | No |

---

## 2. What we keep from the existing repository

| Existing piece | Fate | Why |
|---|---|---|
| `src/audio/*` (WAV I/O, resampling, DSP) | **Reused** | Used by the corpus importers and Kokoro generation |
| `src/random.ts` (seeded RNG) | **Reused** | Every new pipeline is seeded and reproducible too |
| `src/augment/noise.ts` (procedural noise) | **Reused** | Feeds the encoder's augmentation (as Mel-domain noise tracks) |
| `src/generate/*` (Kokoro synthetic speech) | **Reused, new role** | Now generates *supplementary* data: invented names and action/target command combinations for evaluation and continuous-speech training (Phase 4). Never a replacement for human recordings. |
| `src/dataset/*`, `src/upload/*` (Edge Impulse dataset and uploader) | **Kept as baseline tooling** | Produce the conventional fixed-vocabulary classifier that §15 of the brief requires as a baseline |
| `config/commands.json` | **Kept** | Configures that baseline |
| `firmware/tiny_voice_ptt/` | **Evolves** | Its push-to-talk capture and timing code become the audio-acquisition module of the engine |
| `docs/TRAINING.md` | **Kept** | Still the course for the baseline classifier; ENCODER.md is the new course |
| Edge Impulse fixed-class keyword workflow | **Not the core path** | It cannot output embeddings. Edge Impulse stays useful for data management and possibly for deployment via Bring-Your-Own-Model (§4.5). |

New code lives in:

```
src/features/    log-Mel front end: the specification the firmware must match
src/corpus/      public-corpus importers (Speech Commands, MSWC) → compact feature stores
src/encoder/     model, losses, augmentation, training, evaluation (TensorFlow.js on WebGPU)
src/fewshot/     enrolment, matching, evaluation protocols, metrics, DTW baseline
config/encoder.json
```

---

## 3. Modules (target architecture)

The engine is separate from the home-automation application. TinyVoice emits **structured recognition events**; the application decides what to do with them through its existing device-control layer.

```
┌──────────────────────────── TinyVoice engine (reusable, no home-automation logic) ───────────────────────────┐
│                                                                                                              │
│  Audio acquisition ─→ Voice activity detection ─→ Audio preprocessing ─→ Acoustic encoder ─┬─→ Embedding matcher ──┐
│  (I2S/PDM mic,         (energy/spectral VAD:        (log-Mel 49×40,        (int8 DS-CNN)    │   (cosine, threshold,  │
│   push-to-talk)         trims, finds segments)       identical to training)                 │    margin, unknown)    │
│                                                                                             │                        │
│                                                                                             └─→ Action recognizer ───┤
│                                                                                                 (built-in prototypes │
│                                                                                                  or small head)      │
│  Vocabulary enrolment ←→ Vocabulary storage (flash: prototypes, aliases, device IDs)                                 │
│                                                                                                                      │
│  Command parser (action + target → command; completeness, cancellation) ───────────────────────────────────────────←┘
│        │
│        └─→ RecognitionEvent { action, target_id, target_name, status, scores, reason }
└──────────────────────────────────────────────────────────────────────────────────────────────────────────────┘
          │
          ▼
  Core2 reference application: touchscreen UI, confirmation, Command dispatcher → existing device-control layer (e.g. Tuya)
```

Event format (from the brief, plus the diagnostics needed to explain rejections):

```json
{
  "action": "turn_on",
  "target_id": "device_004",
  "target_name": "Jabba-dabba",
  "status": "recognized",
  "action_score": 0.91,
  "target_score": 0.83,
  "target_margin": 0.21,
  "reason": "ok"
}
```

`status` is one of `recognized`, `rejected` or `cancelled`. `reason` explains a rejection: `low-similarity`, `ambiguous` (two names too close), `incomplete`, `unsupported-action`, `device-unavailable` or `cancelled`. Device identity is always the stable `target_id`, never the display name.

---

## 4. Key decisions

### 4.1 Features: log-Mel, 49 × 40, frozen as a versioned spec

`src/features/logmel.ts` **is** the specification:

- 16 kHz audio, 30 ms periodic Hann window, 20 ms hop, 512-point FFT
- 40 HTK Mel bands from 60 to 7,800 Hz
- power is scaled so a full-scale sine reads 0 dB
- values are stored as uint8 in 0.5 dB steps
- the model input is each clip relative to its loudest frame, divided by 20 dB

Every feature file and checkpoint stores the spec (`logmel-v1`), so a mismatch is caught instead of silently degrading accuracy.

**Why log-Mel rather than MFCC:** the network can learn its own decorrelation, and log-Mel keeps more information. MFCCs are still computed from the same spectrogram for the DTW baseline. MFCC as an *encoder* input remains an experiment to run (§6).

**Why loudest-frame normalisation:** it makes the model ignore speaking volume and microphone gain, which on the device vary with distance. It is one subtraction, trivial on the ESP32.

**Firmware consistency:** Phase 2 ports these exact steps to C++ and checks them against golden vectors exported from TypeScript (same input → same uint8 output, up to rounding).

### 4.2 Encoder: depthwise-separable CNN, sized for the original ESP32

The default (`config/encoder.json`): a 10×4 stem convolution, then 5 depthwise-separable blocks (64 → 128 channels, three stride-2 reductions), global average pooling, a dense layer to 64, and L2 normalisation.

- **~64k weights** (~64 KB as int8, under the 100 KB preference)
- **~3.9M multiply-accumulates** per 1 s clip

The budget comes from measurements, not guesses. Espressif's ESP-NN reports person detection dropping from 4,084 ms to 380 ms with its optimised int8 kernels on the original ESP32, and Rusci & Tuytelaars found that a 22k-weight model loses about 20 accuracy points against larger ones. So the target is the largest model whose multiply-accumulate count fits a <250 ms budget. **Actual ESP32 latency is measured in Phase 2.** Until then it is an estimate, and labelled as one.

Embedding sizes of 32, 64 and 128 are compared by retraining with `--set model.embeddingDim=…` (§6).

### 4.3 Training objective: metric learning

| Loss | Status |
|---|---|
| **GE2E** (generalised end-to-end / angular prototypical) | Default. Each clip is classified against the batch's word prototypes, built by averaging other clips exactly as enrolment does. Training mirrors use. |
| **Batch-all triplet** | Implemented. Triplet loss was best in Rusci & Tuytelaars 2023 for DS-CNNs on MSWC. The batch-hard variant was tried first and collapsed from random weights (loss stuck at the margin), so batch-all is used. |
| **Softmax classifier** (embedding = layer before the softmax) | Implemented as a baseline. The literature shows it generalises worse to unseen words and rejects unknowns worse. |

### 4.4 Data: generalisation to unseen words is the whole product

- **Training words:** 1,000 words from the Multilingual Spoken Words Corpus (MSWC, English, CC BY 4.0), up to 200 clips each, picked round-robin across speakers (235,707 clips from tens of thousands of Common Voice speakers).
  - The number of *distinct words* matters more than clips per word (Jung et al.: 500 → 1,000 → 2,000 classes keeps improving).
  - A planner streams only the 19 of 88 archives (15.1 GB of 58.9 GB) that cover the most words, and keeps compact features (~460 MB), not audio.
- **Held out completely:**
  - All 35 Google Speech Commands words and all of its 2,618 speakers: a different corpus, recording setup and speaker population.
  - Their plurals and close variants (e.g. "houses", "learning").
  - The invented names.
  - 60 MSWC dev words and 120 MSWC test words.
  - None of these ever reach the encoder during training. The test checks this rule.
- **Dev versus test:** Speech Commands' official validation speakers plus MSWC dev words are used to pick checkpoints and settings. Everything else is test, reported once.
- **Augmentation:** in the Mel-power domain, fresh for every batch:
  - background babble from other speakers, Speech Commands noise and procedural noise at 0–25 dB SNR
  - room reverb (RT60 0.15–0.8 s)
  - microphone colouring (tilt, resonance, high-pass and low-pass)
  - tempo ±15% and time shift, never truncating speech
  - SpecAugment and an electronic noise floor
- **Gaps:**
  - No TV or music noise yet; a licensed source is needed (MUSAN, or recordings in `noise/`).
  - **No Core2 microphone recordings yet.** Collecting them is the first task of Phase 2, and they become a dedicated evaluation set.
  - Synthetic Kokoro speech is used only for invented-name evaluation and for building command sequences (Phase 4), never instead of real speech.

### 4.5 Training stack: TypeScript end to end, GPU-accelerated, no Python

- The encoder trains with **TensorFlow.js on WebGPU inside Node 24**. The npm `webgpu` package (Dawn, the engine in Chrome) supplies the GPU, through Metal on Apple Silicon. Measured on an M4: about 1,300 training clips/s for this model.
- **Alternatives ruled out, with evidence:**
  - `@tensorflow/tfjs-node` has no prebuilt binary for Node 24 on Apple Silicon, needs Python to build, and is unmaintained.
  - The WASM backend lacks convolution gradients.
  - The pure-JS CPU backend is roughly 100× too slow.
- **Path to the device.** The brief allows an isolated Python step only if it is technically necessary; so far it is not. Phase 2 picks one of these:
  1. **Edge Impulse Bring-Your-Own-Model** with a "freeform" output: export ONNX from TypeScript and let Edge Impulse quantise it and generate the ESP32 library. ESP-NN is enabled automatically. It is unverified whether int8 quantisation is offered for freeform outputs.
  2. **Our own int8 kernels calling ESP-NN directly** (`esp_nn_conv_s8`, `esp_nn_depthwise_conv_s8`). Batch norm is folded and per-channel scales are computed in TypeScript. The network has only five operation types, so this is small and fully under our control.
  3. **Writing a `.tflite` flatbuffer from TypeScript** for TensorFlow Lite Micro.
- **Selection criteria:** bit-exact agreement with the TypeScript reference on golden vectors, measured latency, and the tensor arena size.

### 4.6 Action recognition: start with built-in prototypes

Actions ("turn on", "turn off", "stop", "cancel") need to work for everyone in the house, out of the box. The simplest design that reuses the encoder:

- Compute action prototypes **at build time** from many speakers and ship them in firmware. An action is then just a word that came pre-enrolled.
- They are matched with the same cosine rule, against a separate action vocabulary.

If this proves less reliable than needed (especially speaker-independently), the fallback evaluated in Phase 3 is a **small classification head** on the frozen encoder output (64 → 5 classes, a few hundred weights), trained on many speakers of the action words. That costs almost nothing extra on the device. Both options keep action recognition independent of user-defined names.

### 4.7 Command composition: staged first, continuous later

The brief warns that an encoder trained on isolated words may not handle connected speech, so the plan proceeds in steps:

1. **Phase 3, staged push-to-talk:** press, say the action, short pause, say the target. Voice activity detection splits the two segments, and each is matched against its own vocabulary (actions, then targets).
2. **Phase 4, continuous:** "turn on Jabba-dabba" in one breath.
   - Approach: a sliding 1 s window with a 100–200 ms hop over the push-to-talk buffer. Score actions and targets in every window, then find the best ordered pair (action window, then target window) with plausible timing.
   - Training data: real connected speech built by splicing MSWC/LibriSpeech words, plus Kokoro-generated commands ("turn on <name>").
   - This is evaluated explicitly on continuous utterances, never assumed.
3. **Long names** over 1 s (e.g. "bedroom ceiling lights") will need either a longer window or multi-segment matching. This is a Phase 4 decision, made from measurements.

### 4.8 False-trigger prevention

Push-to-talk on the touchscreen isolates the recognition problem; a wake word comes only later. Before dispatching, every command must pass:

- **completeness:** both an action and a target
- **action confidence:** above the action threshold
- **target similarity:** above the threshold, *and* a margin over the second-best name
- **cancellation:** "cancel" or "stop" anywhere in the utterance cancels it
- **device availability**, and whether the device supports the action

Rejected commands produce an event with `reason`, shown on screen. Uncertain targets ask for touchscreen confirmation. **The engine never picks the closest name just because it is closest.**

Thresholds are calibrated on dev data to a target false-accept rate, then validated on held-out data and on Core2 recordings.

### 4.9 Storage

Each prototype is 64 floats (256 bytes), or 64 int8 values plus a scale (68 bytes), stored with its device ID, display name and aliases. Even 100 names with 3 aliases each is under 100 KB. Storage is the ESP32's NVS or LittleFS on the 16 MB flash, written atomically so a power cut never corrupts it.

Raw enrolment audio is discarded by default. Optionally the 5 individual embeddings are kept (1.3 KB per name) so a name can later be re-averaged or have outliers removed without re-recording.

---

## 5. Roadmap

Each phase ends with a measurable check. **Nothing advances on an estimate.**

| Phase | Goal | Done when (measured) |
|---|---|---|
| **1. Acoustic encoder** *(core claim proven; see [ENCODER.md §7](ENCODER.md#7-results))* | Prove that unseen words can be recognised from 5 recordings with frozen weights, on a dev machine | The trained encoder clearly beats the untrained encoder, raw-feature and MFCC+DTW baselines on unseen Speech Commands words and speakers, same-speaker and cross-speaker, at 1/3/5/10 shots, with rejection measured at a fixed false-accept rate. Report in `models/encoder/<run>/report.md`. |
| **2. Embedded enrolment** *(built and verified on the Mac; on-device measurement pending; see [DEVICE.md](DEVICE.md))* | Encoder running on the original Core2; enrol and recognise an invented word entirely offline | Golden-vector match for features and embeddings (C++ vs TypeScript). Measured on the device: latency, internal RAM, PSRAM, arena and flash. A Core2-microphone evaluation set is recorded. Prototypes survive a reboot. "Jabba-dabba" demo works. |
| **3. Action recognition** | Fixed actions plus enrolled names, staged push-to-talk | Action accuracy (speaker-independent), complete-command accuracy, rejection reasons shown on screen |
| **4. Continuous commands** | "Turn on Jabba-dabba" without a pause | Continuous-utterance accuracy versus staged, false activations per hour on TV/conversation audio |
| **5. Application integration** | TinyVoice events drive the existing smart-home UI and device layer | Add, enrol and control a brand-new device with no retraining and no reflash. Wi-Fi and the UI stay responsive. |
| **6. Reliability and optimisation** | Noise, rejection, memory, latency, 100 names | Published FAR/FRR, false activations per hour, and accuracy versus vocabulary size up to 100 |
| **7. Open-source release** | Engine, model, pipeline, docs, benchmarks, Core2 reference app | Reproducible from a clean checkout with the documented commands |

### Phase 1 checklist

- [x] Real-speech corpora as compact feature stores (Speech Commands: evaluation only; MSWC: 1,000 training words, dev and test words held out)
- [x] Versioned log-Mel front end with tests
- [x] DS-CNN encoder, GE2E/triplet/softmax losses, Mel-domain augmentation, GPU training in Node
- [x] Few-shot protocols (same-speaker, cross-speaker, multi-speaker; 1/3/5/10 shots; 10–100 names), FAR-calibrated metrics, DTW and other baselines
- [x] Leakage guards:
  - training refuses to start if a held-out word, an evaluation word or a close variant of one is present
  - episode-integrity tests: enrolment ≠ query, cross-speaker queries never come from the enroller
- [x] Invented-name evaluation (Kokoro, labelled synthetic, with confusable pairs) and noisy-query evaluation (babble at 10/5/0 dB, household noise at 5 dB; clean enrolment)
- [x] Simulated int8 inference (batch norm folded, per-channel int8 weights, calibrated int8 activations); folding verified exact by test
- [x] Deployable operating point: threshold and margin fixed on dev data, applied unchanged to test
- [x] Train the default encoder and publish the report → [ENCODER.md §7](ENCODER.md#7-results). Same speaker, unseen words and people, 5 recordings: 97.4% closed-set, 85.7% accepted at 5% FAR, 0.6% wrong-word. Beats DTW, raw-feature and untrained baselines. int8 simulation: no measurable loss.
- [x] Compare embedding dimensions 32/64/128 and losses (GE2E, triplet, softmax) at equal training budget → [ENCODER.md §7.7](ENCODER.md#77-embedding-size-and-loss-what-matters). 32/64/128 are equivalent (mean accept 46.0/46.4/46.8%); GE2E beats softmax (44.1%) and batch-all triplet (39.4%). Training 2.5× longer adds 7 points, more than any of these.
- [ ] TV and music noise (needs a licensed source)
- [ ] **Found by Phase 1:** improve noise robustness (babble at 10 dB SNR drops accept from 83% to 39%) and cross-speaker recognition (34% accept)
- [ ] **Found by Phase 1:** speaker-aware threshold calibration (one global threshold gives 12% false accepts for same-speaker unknowns instead of the 5% aimed for)

---

### Phase 2 checklist

- [x] int8 export with an exact TypeScript reference engine (src/device/engine.ts): accuracy unchanged against float (same speaker, 5-shot: 85.7% → 85.7% accepted at 5% FAR)
- [x] C++ engine (firmware/lib/tiny_voice) bit-exact against TypeScript: 16/16 encoder clips identical, 43 host-test checks pass (`npm run device:test`)
- [x] Default threshold calibrated on same-speaker dev data: 4.6% false accepts on same-speaker test (was 12% with the global threshold)
- [x] Core2 app: enrol (8 takes, consistency check, confusable-name warning), listen, manage, flash persistence, JSON events, `bench` / `mem` / `rec` serial commands
- [x] Firmware builds: 666 KB flash, 75 KB static RAM
- [x] Core2-microphone recorder (`npm run device:record`)
- [x] Mac playground (`npm run playground`): teach and test words with your own voice in the browser, running the Core2 pipeline and the exact int8 engine; shows every stage and has a self-test
- [x] The same page as a static Hugging Face Space (`npm run space:publish`): the engine runs in the visitor's browser, results bit-identical to the Mac
- [ ] Flash the Core2 and measure latency, RAM and PSRAM on the device
- [ ] Jabba-dabba demo; enrolments survive a power cycle
- [ ] Record a Core2-microphone test set and evaluate it with the exact engine
- [ ] ESP-NN acceleration, only if latency is over budget

## 6. Experiments still to run

- ~~Embedding dimension 32 vs 64 vs 128~~ and ~~loss GE2E vs triplet vs softmax~~: done (ENCODER.md §7.7). Repeat with 2–3 seeds before trusting differences under ~2 points.
- **Longer training and more training words** (the biggest measured lever so far: +7 points from 4,800 → 12,000 steps)
- Input features: log-Mel 40 vs MFCC 10/13 as encoder input
- Model width and depth versus estimated ESP32 latency (and, from Phase 2, measured latency)
- Number of training words: 500 vs 1,000 (vs 2,000 if disk and bandwidth allow)
- Decision rule: threshold-only vs threshold + margin; keeping individual enrolment embeddings vs prototype only
- Fixed-threshold transfer: calibrate on dev, apply to test and to Core2 recordings

## 7. Risks and open questions

| Risk | Mitigation |
|---|---|
| **Microphone domain gap:** Common Voice and Speech Commands are laptop and phone mics; the Core2 has a PDM MEMS mic in a plastic case | Augmentation (EQ, noise floor, reverb). Collect a Core2 evaluation set first thing in Phase 2. Fine-tune if the gap is large. |
| **Same-speaker data is scarce** (only 89 Speech Commands speakers repeat a word 6+ times) | Report same-speaker for up to 5 shots, and cross-speaker and multi-speaker for 10. The Core2 recording session adds true same-speaker data. |
| **1 s window vs long names** | Measure; Phase 4 decides between a longer window and multi-segment matching |
| **int8 accuracy loss** | Simulated quantisation in Phase 1, measured on the device in Phase 2 |
| **ESP32 latency over 250 ms** | Model width is a config knob; ESP-NN accelerates 3×3 depthwise layers on the original ESP32; a smaller stem is possible |
| **Edge Impulse BYOM may not quantise freeform outputs** | Fallback options 2 and 3 in §4.5 |
| **Similar-sounding names** ("Jabba" vs "Java") | The margin rule rejects them as ambiguous. Enrolment checks a new name against existing prototypes and warns when it is too close. |
| **Background speech** (measured weak spot: babble at 10 dB SNR → 39% accept) | Push-to-talk at close range keeps SNR high. Next: more and real noise in training, noisy enrolment, per-user calibration. Measured again on the Core2. |
| **Threshold transfer** (measured: a dev-calibrated global threshold gives 12% same-speaker FAR) | Per-user score normalisation against the user's own other prototypes; confirmation on screen when the score is near the threshold |

## 8. Prior art and positioning

TinyVoice does not invent few-shot keyword spotting. Its contribution is a **practical, reusable, measured** engine: on-device enrolment, action recognition, command composition and published reliability numbers on cheap hardware without vector extensions.

| Work | What it shows | Difference from TinyVoice |
|---|---|---|
| Rusci & Tuytelaars 2023 ([arXiv 2306.02161](https://arxiv.org/abs/2306.02161)); follow-up on GAP9 ([2408.12481](https://arxiv.org/abs/2408.12481)) | DS-CNN embeddings trained on 500 MSWC words with triplet loss; few-shot open-set on Speech Commands (10-way 10-shot: 0.76 accuracy at 5% FAR with a 407k-weight model, 0.56 with 22k); int8 on a GAP9 MCU | Closest prior work. TinyVoice adds command composition, an ESP32 (no SIMD), a product UX and an end-to-end reference application. |
| Mazumder et al. 2021 ([2104.01454](https://arxiv.org/abs/2104.01454)), MSWC | Embedding model (EfficientNet, 11M weights) trained on 760 words in 9 languages; 5-shot keyword spotting | Far too big for an MCU. Its fine-tuning step retrains a head; TinyVoice does not train on the device. |
| Parnami & Lee 2020; Huh et al. 2021; Jung et al. 2022 | Prototypical and angular-prototypical losses for few-shot keyword spotting; more training classes help | Training recipe guidance |
| ESPHome microWakeWord | Tiny int8 wake-word models on ESP32-S3 | One model per word, retrained (Python) for every new word |
| Espressif ESP-SR MultiNet | Text-defined commands without retraining | ESP32-S3/P4 only for English; proprietary |
| Picovoice Porcupine/Rhino | Text-defined wake words and intents | Proprietary, cloud console, no original-ESP32 target |
| MFCC + DTW templates | Classic user-enrolled isolated words with no training | Implemented as a baseline; weak across speakers and at rejecting unknowns |
