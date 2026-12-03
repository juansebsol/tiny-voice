# tiny-voice training guide

A hands-on course in which you train a voice-command recognizer from scratch and run it on an M5Stack Core2 (original ESP32). It is written for an experienced software developer who is new to machine learning.

**How to use this guide**

- Work through it in order. Each section ends with a **✅ Checkpoint**. Don't move on until it passes.
- Lines marked **🧪 Try it** are small experiments. They are optional, but they are where the learning happens.
- Keep a lab notebook. Use `models/v1/NOTES.md`, and copy the template in [§17](#17-benchmarking-model-size-ram-usage-latency-and-accuracy) when you get there. Write down every setting you change and every number you observe. ML is empirical, and if you don't record it, you didn't learn it.
- Edge Impulse Studio changes its UI from time to time. If a button name in this guide doesn't match what you see, the concept still applies: look for the nearest equivalent, and check the linked docs.

Docs verified on 2026-12-03: [kokoro-js 1.2.1](https://www.npmjs.com/package/kokoro-js), [Kokoro-82M ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX), [Edge Impulse docs](https://docs.edgeimpulse.com/), [M5Unified](https://github.com/m5stack/M5Unified), [esp-tflite-micro](https://github.com/espressif/esp-tflite-micro).

---

## The big picture

```text
 config/commands.json
        │
        ▼
 ┌──────────────┐   ┌────────────────┐   ┌──────────────┐        ┌─────────────── Edge Impulse ───────────────┐
 │ Kokoro TTS   │──►│ augmentation   │──►│ dataset/     │─upload►│ MFCC features ─► CNN training ─► int8      │
 │ (text→speech)│   │ (room, mic,    │   │ train/val/   │        │ (preprocessing)  (learns weights)  (quantize)│
 └──────────────┘   │  noise, timing)│   │ test WAVs    │        └───────────────────────┬────────────────────┘
   PART A: data     └────────────────┘   └──────────────┘                                │ C++ library
                                                                                         ▼
                                              PART C: device      M5Stack Core2: mic ─► MFCC ─► CNN ─► "fan_on" 0.97
```

Five words that ML people use loosely, and that this guide keeps separate:

| Term | What it is | Software analogy |
|---|---|---|
| **Preprocessing** | A fixed algorithm (here MFCC) that turns raw audio into features. Nothing is learned. | A parser: raw text becomes an AST |
| **Architecture** | The shape of the network: which layers, how big, how connected. | A class definition with blanks to fill in |
| **Weights** | The numbers that fill those blanks. Training produces them. | The trained "data" that makes the code useful |
| **Training** | The search that finds good weights by trying, measuring error and adjusting, thousands of times. | An auto-tuner running a test suite in a loop |
| **Inference** | Running the finished model on new input. It is a pure function: audio in, probabilities out. | Calling the function in production |

The same architecture with different weights is a different model. The ESP32 only ever does **preprocessing + inference**. Training happens once, in the cloud, on Edge Impulse.

| Part | Sections | Where | Time |
|---|---|---|---|
| A. Data | 1–7 | Your Mac | ~2 h, plus ~20 min of generation |
| B. Model | 8–14 | Edge Impulse Studio | ~3 h |
| C. Device | 15–18 | Core2 + your firmware | ~3 h |
| D. Sharing | 19 | Hugging Face | ~30 min |

---

# Part A: Data

## 1. Project scaffolding

**What:** a small TypeScript repo that generates, checks and uploads a dataset.
**Why:** the dataset is the real source code of an ML model. Generating it from a config file makes it versionable, reviewable and reproducible.

```text
tiny-voice/
├── config/commands.json     ← the dataset's source of truth: classes, phrases, voices, splits, augmentation
├── src/
│   ├── random.ts            seeded RNG (reproducibility)
│   ├── config.ts            loads and checks the config
│   ├── audio/               WAV I/O, resampling, filters (pure DSP, no dependencies)
│   ├── augment/             noise generators, reverb, microphone simulation
│   ├── generate/            the generator CLI: plan → Kokoro → augment → WAV + manifest
│   ├── dataset/             manifest, validate, stats
│   ├── upload/              Edge Impulse ingestion API client
│   └── evaluate/            (later: real-world evaluation)
├── test/                    unit tests (node:test)
├── dataset/                 generated WAVs (git-ignored, reproducible)
├── noise/                   optional real background recordings
├── models/                  your exported models and lab notes
├── firmware/                Core2 reference sketch
└── docs/TRAINING.md         this guide
```

There is no build step. Node 24 runs `.ts` files directly by stripping the type annotations, so `tsc` is used only as a type checker (`npm run typecheck`). That is why the code uses `import … from "./x.ts"` and avoids TypeScript-only syntax such as `enum`.

There are three runtime dependencies: `kokoro-js`, `@huggingface/transformers` (which runs ONNX models), and the libraries they bring along. Everything else (WAV parsing, resampling, filters, noise, reverb) is written by hand in `src/audio` and `src/augment`, so you can read every step that turns text into training audio.

**✅ Checkpoint**

```bash
node --version
```

Expect `v24.x` or newer.

## 2. Installing dependencies

```bash
npm install
```

What arrives in `node_modules` (~440 MB):

| Package | Role |
|---|---|
| `kokoro-js` | The Kokoro text-to-speech API, plus 28 English voice files (`voices/*.bin`) |
| `@huggingface/transformers` | Runs ONNX neural networks in JavaScript |
| `onnxruntime-node` | The native (C++) inference engine underneath, built for Apple Silicon |
| `phonemizer` | eSpeak NG compiled to WebAssembly: turns text into phonemes (sounds) |

**ONNX** is a portable file format for neural networks, a bit like bytecode: the model is trained in one framework and run by any ONNX runtime. The Kokoro model itself (~326 MB for `fp32`) is not in `node_modules`. It downloads on first use into `.cache/huggingface/`, which is git-ignored.

Then run the unit tests and the type checker:

```bash
npm test
```

```bash
npm run typecheck
```

**✅ Checkpoint.** `npm test` ends with:

```text
ℹ tests 12
ℹ pass 12
ℹ fail 0
```

`npm run typecheck` prints nothing, which means no errors.

🧪 **Try it:** open `test/audio.test.ts` and read the test called *"resampling removes content above the new Nyquist frequency"*. It is a one-paragraph lesson in why audio needs careful handling. §5 explains it.

## 3. Understanding datasets and labels

**Vocabulary**

- **Sample:** one input example. For us, one 2-second WAV file.
- **Label:** the correct answer for a sample, e.g. `fan_on`. Labelled data is what makes this *supervised learning*.
- **Class:** one of the possible labels. We have 6. The model's job is **classification**: given a sample, output one probability per class.
- **Dataset:** all samples with their labels, split into training, validation and testing (§6).

**Why `unknown` and `silence` exist.** The model's last layer (softmax, §9) always produces probabilities that sum to 1 across the classes. It has no way to say "none of the above" unless "none of the above" *is* a class. Without `unknown`, a cough or "turn on the TV" would be forced into whichever command it resembles most. Think of it as the `default:` branch of a `switch`: leave it out, and every input falls into some `case`.

- `unknown`: other speech. Most importantly it includes **confusables**: phrases that sound almost like a command ("Fan of", "Nights on", "Lights out", "Fun on"). These force the model to learn the exact difference instead of a rough approximation.
- `silence`: no speech at all, only background noise from quiet to loud.

**Balance.** Each class gets ~500 samples. If 90% of the data were `silence`, a model that always says "silence" would score 90% accuracy and be useless. With balanced classes, accuracy means something.

Open `config/commands.json` and read it top to bottom:

| Key | Meaning |
|---|---|
| `seed` | Master random seed. Same seed and same config give the same dataset, bit for bit |
| `audio` | 16 kHz, 2 s windows, 0.1 s safety margin at each edge |
| `tts` | Kokoro model id and precision (`fp32` gives the best quality) |
| `voices` | Which Kokoro speaker goes into which split (§6) |
| `classes[]` | Label, `source` (`tts` = spoken, `noise` = silence), `samples`, and `phrases` |
| `augmentation` | Ranges for every random variation (§5) |
| `demo` | What `generate:demo` produces |

**✅ Checkpoint**

```bash
npm run generate -- --dry-run
```

It prints the plan and writes nothing:

```text
Planned samples (class × split):
┌────────────┬──────────┬────────────┬─────────┐
│ (index)    │ training │ validation │ testing │
├────────────┼──────────┼────────────┼─────────┤
│ lights_on  │ 358      │ 70         │ 72      │
│ lights_off │ 357      │ 72         │ 71      │
│ …          │          │            │         │
Already generated: 0   To generate now: 3000
```

🧪 **Try it:** in the `unknown` phrase list, find at least two confusables for each command. Can you think of a confusable that's missing? (Don't add it yet. Changing the config later means regenerating.)

## 4. Generating synthetic audio with Kokoro.js

**What:** use a text-to-speech (TTS) model as a data factory.
**Why:** recording 2,500 utterances from dozens of people is slow. TTS gets you a large, labelled, varied dataset in minutes. Real recordings come later, to *evaluate* (§17).

**How Kokoro works.** You don't need to know this to use it, but it helps to know what you are relying on:

1. Text is normalised and turned into **phonemes** by eSpeak NG ("Fan on" → `fˈæn ˈɑːn`), with American or British pronunciation depending on the voice.
2. The phonemes become token ids.
3. The 82-million-parameter network generates a 24 kHz waveform. It is conditioned on a **style vector**: 256 numbers that make one voice sound like that voice. Each `voices/*.bin` file is a table of these vectors.
4. `speed` stretches or compresses timing without changing pitch.

There are 28 English voices: 20 American (`af_*` female, `am_*` male) and 8 British (`bf_*`, `bm_*`). The Kokoro team grades them for quality (A to F). We use all of them, because variety matters more than polish here.

Kokoro is **deterministic**: the same text, voice and speed give the same waveform every time. (The generator was tested for this: deleting and regenerating a file produced an identical SHA-256.) That is why all variation comes from our own seeded random choices.

**Read the code** (about 15 minutes):

1. `src/generate/tts.ts`: loading Kokoro and calling `generate()`.
2. `src/generate/synthesize.ts` → `renderRecording()`: choosing phrase, tempo and pitch; trimming; resampling; and the *never truncate* retry loop.
3. `src/generate/plan.ts`: how every sample gets a stable id and a split *before* any audio exists.

**Listen before you generate.** Demo mode makes 2 samples per class, each as a `.clean.wav` (straight from Kokoro, resampled and placed in the window) and an `.augmented.wav` (what the model will actually train on):

```bash
npm run generate:demo -- --play
```

The first run downloads the model (~326 MB). Expected output:

```text
Loading Kokoro (onnx-community/Kokoro-82M-v1.0-ONNX, fp32); the first run downloads the model…
Demo samples written to dataset-demo/ (*.clean.wav = before augmentation, *.augmented.wav = after):
┌─────────┬───────────────────────────┬──────────────┬────────────────┬─────────┬────────────┬─────────────────────────────────────────┐
│ (index) │ file                      │ text         │ speech         │ tempo   │ pitch      │ effects                                 │
│ 0       │ '01_lights_on_af_heart'   │ 'Lights on'  │ '0.195–1.121s' │ '0.819' │ '-1.28 st' │ '-15dBFS, reverb 0.33s, mic 138–5181Hz' │
│ …
▶ lights_on "Lights on" af_heart
   01_lights_on_af_heart.clean.wav
   01_lights_on_af_heart.augmented.wav
```

(Without `--play`, the files are left in `dataset-demo/`. Play any of them with `afplay dataset-demo/<file>.wav`.)

While listening, answer in your notes:

- Can *you* always tell `Fan on` from `Fan off` in the augmented versions? If a human can't, the model can't either. Augmentation that is too aggressive hurts.
- Does any clip sound truncated? (It shouldn't. §5 explains the guarantee.)
- Which `unknown` phrase is the most deceptive?

**Limits of synthetic speech** (write these down; they come back in §13):

- 28 voices is a tiny population. Real users have accents, ages, colds and kids' voices that Kokoro does not produce.
- TTS is consistent. Humans mumble, stretch words and say "uh, lights on".
- So high accuracy on synthetic test data is a *necessary* condition, not a *sufficient* one.

**✅ Checkpoint:** `dataset-demo/` contains 22 WAV files (10 speech pairs and 2 silence) and you have listened to at least one pair per class.

## 5. Audio preprocessing and augmentation

### Digital audio in five facts

1. A WAV file is a list of numbers (**samples**): the microphone's displacement, measured many times per second.
2. **Sample rate** is measurements per second. We use **16 kHz**, the standard for speech: almost all speech information is below 8 kHz, and 16 kHz halves the data compared with 32 kHz.
3. The **Nyquist frequency** is half the sample rate (8 kHz for us). Nothing above it can be represented.
4. **Bit depth**: we store **16-bit** integers (−32768…32767). Internally the code uses floats in [−1, 1].
5. **dBFS** is loudness in decibels relative to the maximum. 0 dBFS is the loudest possible value, −6 dB is half the amplitude, and −20 dB is a tenth.

Our format is exactly what the Core2 will produce at inference time: **16 kHz, mono, 16-bit PCM, 2.000 s = 32,000 samples.** Matching training data to deployment data is one of the most important rules in applied ML.

### Resampling, and why it is not "drop every third sample"

Kokoro outputs 24 kHz. Converting to 16 kHz naively would **alias**: a 10 kHz component, which can't exist at 16 kHz, would fold back and appear as a fake 6 kHz tone. `src/audio/resample.ts` applies a windowed-sinc low-pass filter while it resamples. The unit test proves a 10 kHz tone is attenuated by more than 40 dB.

The same function gives us **pitch shifting** for free. If we pretend 24 kHz audio was recorded at 24 kHz × 1.12 and resample it to 16 kHz, it plays 2 semitones higher (and 12% faster, which we compensate for by asking Kokoro to speak more slowly). Shifting pitch this way also shifts formants, which mimics a smaller or larger vocal tract. Speech researchers do the same thing on purpose (*vocal tract length perturbation*). It turns our 28 voices into many more plausible speakers.

### The 2-second window, with no truncation

Each recording is trimmed of Kokoro's silence padding, then placed at a random position in the 2-second window, at least 0.1 s from either edge. If a phrase is too long (slow tempo, long sentence), the generator re-renders it faster, up to 4 attempts. It never cuts the speech. `dataset:validate` re-checks the boundaries of every file.

Why a random position? In push-to-talk, people start speaking anywhere from 0.1 s to 1 s after pressing the button. The model has to recognise the command wherever it falls in the window.

### Augmentation: teaching the model what to ignore

**Augmentation** means making controlled, label-preserving changes to training data. Each one teaches the model *"this kind of difference doesn't change the answer"*. That property is called **invariance**.

| Augmentation | Real-world situation | Config key |
|---|---|---|
| Tempo 0.8–1.25× | Fast and slow talkers | `augmentation.tempo` |
| Pitch ±2 semitones | Higher and lower voices | `augmentation.pitchSemitones` |
| Speech level −35…−12 dBFS | Speaking near or far, softly or loudly | `augmentation.speechLevelDbfs` |
| Position in window | Reaction time after pressing the button | (always on) |
| Room reverb (RT60 0.15–0.6 s) | Bedroom vs tiled kitchen | `augmentation.reverb` |
| High-/low-pass filter | Cheap MEMS microphone frequency response | `augmentation.microphone` |
| Soft clipping (5%) | Overdriven microphone gain | `microphone.clipProbability` |
| Background noise at 5–30 dB SNR | Fan, AC, mains hum, traffic, TV | `augmentation.noise` |
| Noise floor −80…−55 dBFS | Electronic hiss: real mics never output digital zero | `augmentation.noiseFloorDbfs` |

**SNR** (signal-to-noise ratio) is speech level minus noise level, in dB. 30 dB is a quiet room. 5 dB is a loud kitchen with the extractor fan on.

The signal chain lives in `src/augment/augment.ts`, and the order matters. Reverb applies to the speech. The microphone filter applies to *everything* the microphone hears (speech + noise). Electronic hiss is added *after* the microphone. Every random choice is written to the manifest, so you can always answer *"what exactly happened to this sample?"*

**Reproducibility.** Every sample gets its own seed, derived from the master seed and the sample's id (`src/random.ts`). The order of generation doesn't matter, and resuming after a crash produces exactly what an uninterrupted run would have.

### Optional: real background noise

Drop `.wav` files into `noise/` (see `noise/README.md` for sources and **licenses**). The best noise is your own: record 1–2 minutes each of your living room with the TV on, the kitchen, and the actual fan. Each file is split along its timeline into training, validation and testing parts, so no stretch of noise appears in two splits.

### Generate the dataset

```bash
npm run generate
```

This takes about 15–25 minutes on an Apple Silicon Mac (~0.4 s per sample). Each line shows what was made:

```text
Generating into dataset/ (Ctrl+C is safe; run the same command again to resume)

[   1/3000] training/lights_on/lights_on.am_onyx.r0000.v0.wav    "Lights on!"           -26dBFS, mic 101–6114Hz, pink SNR 19dB  ETA 21m04s
[   2/3000] training/lights_off/lights_off.af_bella.r0000.v0.wav "Lights off."          -18dBFS, reverb 0.41s  ETA 19m30s
…
Done: 3000 samples in 19m41s.
Next: npm run dataset:validate && npm run dataset:stats
```

You don't have to sit through it. **Ctrl+C is safe**, and running `npm run generate` again resumes where it stopped. Useful options: `-- --limit 100` (stop after 100 new samples), `-- --only fan_on,fan_off`, and `-- --clean` (start over). If you change anything in the config except `samples`, the generator refuses to mix old and new samples and asks for `--clean`.

**✅ Checkpoint**

```bash
npm run dataset:validate
```

Expected:

```text
Validating 3000 samples in dataset/ …

Speaker separation: training: 20 voices, validation: 4 voices, testing: 4 voices
✓ 3000 samples passed validation.
```

```bash
npm run dataset:stats
```

Read every table and answer:

1. Are all six classes within a few samples of each other in every split?
2. What is the median spoken length of `lights_on`? What fraction of the 2 s window is actual speech?
3. What percentage of speech samples have background noise? Reverb?
4. Did any samples need TTS retries (column `TTS retries`)? Which class, and why?

🧪 **Try it:** open `dataset/manifest.jsonl`, pick a sample with low SNR (≤ 8 dB), find its WAV and play it with `afplay`. Could you understand it?

## 6. Training, validation, and testing splits

The analogy:

- **Training set:** the homework, with the answer key. The model learns its weights from this.
- **Validation set:** practice exams. *You* use them to make decisions: how many epochs, which learning rate, which architecture. The model never learns from them directly, but your choices do, so they gradually become "seen".
- **Test set:** the final exam, sealed. You open it **once**, at the end, to get an honest estimate of how the model does on data it has never influenced.

### Data leakage

**Leakage** happens when information from the evaluation data sneaks into training. Scores then look better than reality. With audio, the classic leak is the **speaker**. If voice `af_heart` appears in both training and test, the model can score well by recognising *her voice* ("af_heart only ever says lights_on in this batch…") instead of the *words*. Your test score then measures memory, not generalisation.

Our protections:

| Leak | Protection | Where |
|---|---|---|
| Same speaker in two splits | The split is decided **by voice**: 20 training, 4 validation, 4 testing voices, balanced by accent and gender | `config/commands.json` → `voices`, `src/generate/plan.ts` |
| Variants of the same recording in two splits | All variants share a `recordingId`, and therefore the same voice and split | `plan.ts` |
| Same stretch of background noise in two splits | Noise files are cut along the timeline per split | `src/augment/noise.ts` |
| Identical audio under different names | Content hashes are compared across splits | `src/dataset/validate.ts` |
| Edge Impulse reshuffling the data | Upload preserves categories, and the guide warns about the reshuffle buttons | §7 |

Splitting by voice gives about 71% / 14% / 14% of samples. One remaining caveat: all 28 voices come from the *same* TTS model, so validation and test are still "synthetic". They tell you whether the model learned the words across voices, not whether it works on your family. That is what real recordings in §17 are for.

🧪 **Try it** (2 minutes): in `config/commands.json`, add `"af_heart"` to the `testing` list as well, then run `npm run dataset:validate`. The config loader refuses (`voice "af_heart" is in both training and testing`). Undo the change.

**✅ Checkpoint:** you can explain, in one sentence each, what training, validation and test data are for, and why we split by voice.

## 7. Uploading the dataset to Edge Impulse

### How Edge Impulse handles validation (read this before uploading)

Edge Impulse has three data categories: **training**, **validation** and **testing** ([docs](https://docs.edgeimpulse.com/studio/projects/data-acquisition/dataset/advanced-settings)).

- **By default** there is no separate validation category. During training, the classifier carves a **random 20%** of the *training* data out as validation (the "Validation set size" setting). A random split would put the same voices on both sides, which is exactly the leak we just avoided.
- **Option A (recommended, the default here):** enable the **explicit validation set**. Edge Impulse then uses the samples you upload to the validation category instead of a random cut. Our speaker-separated validation split is preserved exactly.
- **Option B:** upload validation samples into training (`--validation-mode training`). Then, in the classifier's *Advanced training settings*, set **"Split train/validation set on metadata key"** to `voice`. Edge Impulse picks the validation voices itself, but it keeps each voice entirely on one side.

The **testing** category is never used for training. It is only used on the **Model testing** page.

> ⚠️ **Never press these**, because they reshuffle every sample across categories and destroy the speaker separation:
> - Dashboard → Danger zone → **Perform train/test split**
> - Data acquisition → ⋮ → **Define dataset split / Create dataset split**
>
> (Edge Impulse's own keyword-spotting tutorial tells you to press the first one. That advice is for randomly recorded data, not for ours.)

### Steps

1. **Enable the explicit validation set:** Studio → your project → **Data acquisition** → **Dataset** tab → **⋮** menu → **Advanced settings** → turn on **Explicit validation set**.
2. **Create an API key:** **Dashboard** → **Keys** → **Add new API key**, with role **Ingestion** (it can add and read data, nothing else).
3. **Store the key locally, never in git:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and paste the key after `EI_API_KEY=`. `.env` is git-ignored. The upload script reads it through Node's `--env-file-if-exists` flag. It never prints the key, and in `dataset/.upload-state.json` it stores only a hash of the key.
4. **Dry run.** This shows what goes where and sends nothing:

   ```bash
   npm run dataset:upload -- --dry-run
   ```

   ```text
   Edge Impulse ingestion: https://ingestion.edgeimpulse.com
   Already uploaded for this project: 0   To upload now: 3000
   ┌──────────────────────────┬───────────┬──────────┬────────┬─────────┬────────────┬─────────┐
   │ (index)                  │ fan_off   │ fan_on   │ …
   │ validation → validation  │ 72        │ 72       │
   │ testing → testing        │ 71        │ 71       │
   │ training → training      │ 357       │ 357      │
   Example metadata: { split: 'validation', source: 'tts', recording: 'fan_off.af_kore.r0005', voice: 'af_kore', accent: 'american', gender: 'female', text: 'Fan... off.' }
   ```

5. **Upload:**

   ```bash
   npm run dataset:upload
   ```

   Validation goes first, so if step 1 was skipped the script stops right away with instructions. Each file is a separate HTTP request to the [ingestion API](https://docs.edgeimpulse.com/apis/ingestion) with the headers `x-label`, `x-metadata` (voice, accent, gender, split, recording, text) and `x-disallow-duplicates`. Re-running skips everything already uploaded, so an interrupted upload just resumes.

**✅ Checkpoint** in Studio → **Data acquisition**:

- Training ≈ **2141** samples, validation ≈ **430**, test ≈ **429**. Each label has roughly equal counts.
- Click any sample: it plays, it is 2 s long, and its **metadata** shows the voice and text.
- Filter by metadata `voice = af_sarah`: only test samples appear.

---

# Part B: Model

## 8. Feature extraction using MFCC

### Why not feed raw audio to the network?

A 2 s clip is 32,000 numbers, and most of them are redundant. The network would have to learn Fourier analysis from scratch, which needs a far bigger model than an ESP32 can run. Instead we compute features with a fixed, well-understood algorithm: **MFCC** (Mel-Frequency Cepstral Coefficients), *"the reference block for speech recognition"* according to Edge Impulse's docs.

### What MFCC does, step by step

1. **Pre-emphasis** (coefficient 0.98): boosts high frequencies slightly, because consonants carry information but little energy.
2. **Framing**: cut the signal into 20 ms frames every 20 ms. Speech is roughly stable over 20 ms.
3. **FFT**: for each frame, measure how much energy there is at each frequency. This is a spectrum.
4. **Mel filterbank** (32 filters): merge frequencies the way human hearing does, with fine resolution at low frequencies and coarse at high.
5. **Log**: loudness perception is logarithmic, and this also turns "louder" into "shifted" rather than "multiplied".
6. **DCT, keep 13 coefficients**: summarise the spectral *shape* (roughly the shape of the vocal tract, i.e. which vowel or consonant) in 13 numbers.
7. **Normalisation window**: subtract the average over time. This removes the constant colouring of a particular microphone (cepstral mean normalisation).

The result is roughly **100 frames × 13 coefficients ≈ 1,300 numbers**: a small 2-D "image" with time on one axis and spectral shape on the other. A 25× reduction, keeping exactly what distinguishes "on" from "off".

MFCC is **preprocessing**: nothing about it is learned. It must run *identically* during training and on the device. Edge Impulse guarantees that by generating the same DSP code in C++ for the export (§15). (When training and deployment preprocessing differ, it is called *training/serving skew*, a classic source of "works in the lab, fails in the field".)

### In Studio

1. **Dashboard** → set the **target device** (top right). The default is a Cortex-M4F at 80 MHz, so the latency and memory estimates would be wrong for us. Choose an ESP32 board such as **ESP-EYE (ESP32 240 MHz)** if it is listed. Otherwise choose a custom low-end MCU at 240 MHz.
2. **Impulse design** → **Create impulse**:
   - **Time series data**: Window size **2000 ms**, Window increase **2000 ms**, Frequency **16000 Hz** (auto-detected). Because every sample is exactly 2000 ms, each sample produces exactly one window.
   - **Add a processing block** → **Audio (MFCC)**.
   - **Add a learning block** → **Classification**. ⚠️ *Not* "Transfer learning (Keyword spotting)": that block starts from **pretrained weights**, which this project rules out.
   - **Save impulse**.
3. **MFCC** page. Keep the defaults for your first model:

   | Parameter | Default | Meaning |
   |---|---|---|
   | Number of coefficients | 13 | Spectral shape detail per frame |
   | Frame length / stride | 0.02 s / 0.02 s | 20 ms frames, no overlap |
   | Filter number | 32 | Mel bands |
   | FFT length | 256 | Frequency resolution |
   | Normalization window size | 101 | Frames to average for mean removal |
   | Low / high frequency | 0 / 0 (= Nyquist) | Band analysed |
   | Pre-emphasis coefficient | 0.98 | High-frequency boost |

   Pick a `lights_on` sample and a `lights_off` sample in the sample dropdown and compare the DSP result images. Can you see where "on" and "off" differ?
4. **Generate features**. When it finishes, look at the **Feature explorer**: every dot is one sample, projected from ~1,300 dimensions down to 2–3 so you can see it.

**✅ Checkpoint:**

- Write down the exact feature count shown (≈ 1,300) and the on-device DSP time and RAM estimate for your target.
- In the feature explorer, `silence` should form a tight cluster. `fan_on` and `fan_off` probably overlap a lot. That is fine: the network's job is to separate what the features alone don't.

🧪 **Try it:** click a dot that sits far inside another class's cluster, and listen to it. Is it a bad sample (extreme noise or clipping) or a legitimately hard one?

## 9. Understanding neural network architectures

**A neuron** is just `output = activation(dot(weights, inputs) + bias)`. With the ReLU activation, `activation(x) = max(0, x)`. A network is many of these, arranged in layers. Everything it "knows" is in the weights and biases.

The building blocks you'll see in Studio:

| Layer | What it does | Analogy |
|---|---|---|
| **Reshape** | Treats the flat ~1,300 features as 13 coefficients × ~100 frames | Casting a byte array to a 2-D struct |
| **Conv1D / Conv2D** | Slides a small learned filter (e.g. 3 frames wide) along time and outputs "how much this pattern appears here". Early layers learn "rising tone", "hiss burst"; later layers combine them into "f-sound followed by vowel" | A learned regex slid along a string |
| **MaxPooling** | Keeps the strongest response per small region and halves the length | Downsampling a log by keeping each minute's peak |
| **Dropout** | During training only, randomly zeroes some activations, so the network can't rely on any single path (prevents memorising) | Chaos testing |
| **Flatten** | Turns the 2-D result back into a vector | — |
| **Dense** | Every input connected to every output | A big weighted vote |
| **Softmax** | Turns the final 6 scores into probabilities that sum to 1 | Normalising votes into percentages |

**Why a CNN for audio?** Convolution reuses the same small filter at every position in time. A "fan" detector works whether the word is at 0.3 s or 1.2 s, and it needs few weights. That is exactly what a microcontroller wants. (**CNN** = convolutional neural network.)

**Counting parameters** (do this by hand once):

- Conv1D with 13 input channels, 8 filters, kernel size 3: `13 × 3 × 8 + 8 biases = 320` parameters.
- Dense from a flattened vector of 400 values to 6 classes: `400 × 6 + 6 = 2,406`.

At int8 (§14), each parameter is 1 byte, so a ~5–10k parameter model is ~5–10 KB of flash. RAM is a separate budget: the activations between layers must fit in a working buffer called the **tensor arena**.

**Architecture ≠ weights.** The table above is the architecture (the code). Training fills in the numbers (the data). In the next section you will see both: the layer list *before* training, and a weights file *after*.

**✅ Checkpoint:** explain to a rubber duck why a convolution needs far fewer weights than a dense layer on the same input.

## 10. Training a CNN from scratch

1. Open the **Classifier** page (the learning block you added).
2. Read the default **architecture** shown under *Neural network architecture*. Write the layers and their sizes in your notes. Click **⋮ → Switch to Keras (expert) mode** to see the same model as Python/Keras code. Just read it: notice `Conv1D`, `MaxPooling1D`, `Dropout`, `Dense(..., activation='softmax')`. Then switch back to visual mode **without saving changes**.
3. Settings for the first run (your **baseline**):
   - **Training cycles** (epochs): keep the default.
   - **Learning rate**: keep the default. Write both values down.
   - **Validation**: since you enabled the explicit validation set (§7), validation uses your uploaded validation data. If you chose `--validation-mode training`, open *Advanced training settings* and set **Split train/validation set on metadata key** to `voice`.
   - **Data augmentation**: **off** for the baseline. Our WAVs are already augmented. Edge Impulse's version (noise, time/frequency masking, time warping on the spectrogram, a.k.a. SpecAugment) is a separate experiment you can try later.
   - **Profile int8 model**: **on**.
4. **Save & train.** "From scratch" means every weight starts as a small random number. The model knows nothing until training starts.

Watch the training log. Each epoch prints something like:

```text
Epoch 1/100
67/67 - loss: 1.62 - accuracy: 0.31 - val_loss: 1.41 - val_accuracy: 0.47
…
Epoch 100/100
67/67 - loss: 0.12 - accuracy: 0.96 - val_loss: 0.21 - val_accuracy: 0.93
```

(Your numbers will differ. `67/67` is the number of batches per epoch. With a batch size of 32 that is 2,141 samples ÷ 32. Check the batch size in your own log or in expert mode.)

**✅ Checkpoint**, all in your notes:

- In the log, the number of validation samples is ≈ 430. That proves your explicit validation set was used, and not a random 20% cut.
- The **first** epoch's loss is close to **1.79**. §11 explains why.
- Final validation accuracy and loss, the validation **confusion matrix** shown under the results, and the **on-device performance** for int8 vs float32 (inference time, peak RAM, flash).

## 11. Understanding epochs, learning rates, loss, and optimizers

**Loss** is a single number for "how wrong is the model right now". For classification it is **cross-entropy**: `−ln(probability the model gave to the correct class)`.

| Probability on the right answer | Loss |
|---|---|
| 0.9 | 0.11 |
| 0.5 | 0.69 |
| 1/6 (pure guessing among 6 classes) | **1.79** |
| 0.1 | 2.30 |

That's why the first epoch's loss starts near 1.79: random weights mean guessing. If it starts at 10, something is wrong.

**Gradient.** For every weight, the direction in which nudging it would reduce the loss. **Backpropagation** is the algorithm that computes all gradients efficiently, layer by layer from the output backwards (the chain rule, automated).

**Optimizer.** The update rule that turns gradients into weight changes. The default Keras code you saw in expert mode (§10) should show **Adam**, which adapts the step size per weight. Check it.

**Learning rate.** The step size. Too high and the loss jumps around or explodes. Too low and training crawls or gets stuck.

**Batch.** The samples used for one update step (e.g. 32). **Epoch.** One full pass over the training set, i.e. 67 steps for us.

Training is literally this loop:

```text
for epoch in 1..N:
  for batch in shuffle(training_set):
    predictions = model(batch.features)            # forward pass
    loss = cross_entropy(predictions, batch.labels)
    gradients = backprop(loss)                      # how to change each weight
    weights -= learning_rate * adjust(gradients)    # optimizer step (Adam)
  report(loss, accuracy, val_loss, val_accuracy)    # validation: measured, never trained on
```

**Reading the curves**

| Training loss | Validation loss | Diagnosis |
|---|---|---|
| ↓ | ↓ | Learning: keep going |
| ↓ | flat or ↑ | **Overfitting**: memorising training data (§13) |
| flat, high | flat, high | **Underfitting**: model too small or learning rate wrong |
| jumping up and down | — | Learning rate too high |

🧪 **Try it** (each one is a new training run; the free plan allows 60 minutes of compute per job and up to 10 experiments per project):

1. Learning rate ×10. What happens to the first few epochs?
2. Learning rate ÷10. How many more epochs until the same accuracy?
3. Half the epochs. Is the result much worse?

Record each run in your notes: setting, final val accuracy, val loss, and a sentence on what you saw. Then go back to the best setting.

## 12. Evaluating accuracy and confusion matrices

**Accuracy** (correct ÷ total) hides *which* mistakes happen, and for us mistakes have very different costs:

- `unknown` → predicted `lights_off`: a **false accept**. The house does something nobody asked for. **Bad.**
- `lights_off` → predicted `unknown`: a **false reject**. The user repeats themselves. **Annoying.**
- `lights_on` → predicted `lights_off`: a **wrong action**. **Worst.**

The **confusion matrix** shows all of them. In Edge Impulse, rows are the true label and columns are the predicted label. A perfect model has numbers only on the diagonal.

```text
                 predicted →
true ↓       fan_off fan_on lights_off lights_on silence unknown
fan_off        68      2       0          0         0       2
fan_on          3     66       0          0         0       2
lights_off      0      0      69          1         0       2
…
```

Per-class metrics, for a command class C:

- **Precision**: of everything predicted as C, the fraction that really was C. Low precision means false accepts.
- **Recall**: of all real C samples, the fraction found. Low recall means false rejects.

**Confidence threshold.** The model always outputs probabilities. Edge Impulse lets you set a minimum confidence: below it, a result is treated as uncertain. On the device we apply our own threshold (`CONFIDENCE_THRESHOLD` in the sketch). Raising it trades false accepts for false rejects. For home automation, prefer fewer false accepts.

### The test set: once, at the end

When you're happy with the *validation* results:

1. **Model testing** → choose the **Quantized (int8)** variant, the one you will deploy → **Classify all**.
2. Then do the same for **Unoptimized (float32)**.

**✅ Checkpoint:** record test accuracy, the full confusion matrix, and per-class precision and recall for both variants. Then click 3–5 misclassified samples, listen to them, and read their metadata (voice, text, SNR). Is there a pattern, such as one voice, low SNR, or a particular confusable phrase?

> Every time you change the model *because of* test results, the test set leaks a little into your decisions and stops being a final exam. Count your peeks in your notes.

## 13. Understanding overfitting and data leakage

**Overfitting** means the model learned the training data, not the task. Classic signs: training accuracy keeps climbing while validation accuracy stalls or drops, and validation loss rises.

For us the risk is concrete. There are only 20 training voices and 5 phrasings per command, so a big enough network could memorise *"af_heart + rising pitch = lights_on"*.

Remedies, roughly in order of preference:

1. **More varied data**: more voices (future: real recordings), more phrasing, more noise types.
2. **Augmentation** (§5, plus Edge Impulse's SpecAugment option).
3. **Smaller model or more dropout.**
4. **Fewer epochs** (stop when validation loss stops improving).

**Underfitting** is the opposite: the model is too small or trained too little. Both training and validation scores stay low.

**The three leaks to watch for in this project:**

1. **Speaker leakage**, prevented by splitting by voice (§6).
2. **Recording leakage**, where augmented copies of one recording end up in different splits. Prevented by `recordingId`.
3. **Decision leakage**, where repeatedly tuning on the test set turns it into a second validation set. Prevented by discipline (§12).

**The synthetic-to-real gap.** Even a leak-free synthetic test set is optimistic, because every voice came from the same TTS model. Expect real-world accuracy to be lower. How much lower is exactly what §17 measures. This gap is called **domain shift**, and closing it (by adding real recordings to training) is usually the biggest single improvement after a first model.

🧪 **Try it (optional, 30 min, in a separate Edge Impulse project):** upload the same data with `--validation-mode training` and *don't* set the metadata split key, so validation is a random 20% that shares voices with training. Train the same architecture and compare validation accuracy with your speaker-separated run. The difference is how much a leaky split would have flattered you.

## 14. INT8 quantization

The trained model stores weights as 32-bit floats: 4 bytes each, and float math. **Quantization** maps them to 8-bit integers:

```text
real_value ≈ scale × (int8_value − zero_point)
```

Example: activations range from −0.8 to 0.6. There are 256 int8 steps, so `scale = 1.4 / 255 ≈ 0.00549`. `zero_point = −128 − round(−0.8 / 0.00549) = 18`. So int8 `18` means 0.0, `−128` means −0.8 and `127` means ≈ 0.6. (Weights usually use a symmetric version, with zero_point = 0 and one scale per filter.)

To choose the activation ranges, the converter runs a sample of real data through the network and measures the ranges. This is *post-training quantization*, and Edge Impulse does it for you using your training data.

| | float32 | int8 |
|---|---|---|
| Weight storage | 4 bytes/param | 1 byte/param (4× smaller) |
| Math on ESP32 | Float | Integer, accelerated by Espressif's **ESP-NN** kernels |
| Accuracy | Reference | Usually slightly lower |

**✅ Checkpoint:** a table in your notes with, for both variants, test accuracy plus the estimated latency, RAM and flash from the Classifier page. A drop of up to ~1–2 points from float32 to int8 is normal. A bigger drop is worth investigating (try the EON Tuner later, or a slightly larger model).

---

# Part C: Device

## 15. Exporting the model as a C++ library

1. **Deployment** page → search for **Arduino library**. It is plain C++ in Arduino packaging. The "C++ library" option is the same code without the packaging.
2. Model optimizations: choose **Quantized (int8)** and enable the **EON™ Compiler**. EON turns the network into straight-line C++ code instead of interpreting a model file, which according to Edge Impulse saves 25–65% RAM and 10–35% flash with identical results.
3. **Build**, then save the `.zip` into `models/v1/`. It is git-ignored, because you can rebuild it from Studio.

Look inside before using it. This is your model, made concrete:

```bash
unzip -l models/v1/*.zip | head -30
```

```bash
unzip -p models/v1/*.zip '*model_metadata.h' | grep -E "RAW_SAMPLE_COUNT|FREQUENCY|LABEL_COUNT|INTERVAL_MS"
```

Expected (the values come from your impulse):

```text
#define EI_CLASSIFIER_RAW_SAMPLE_COUNT           32000
#define EI_CLASSIFIER_FREQUENCY                  16000
#define EI_CLASSIFIER_LABEL_COUNT                6
#define EI_CLASSIFIER_INTERVAL_MS                0.0625
```

The zip contains: the **DSP code** (the MFCC implementation, i.e. preprocessing), the **model** (architecture + int8 weights, either compiled by EON or as a TensorFlow Lite Micro model), the inference runtime, and `model_metadata.h` with the constants above.

**✅ Checkpoint:** you've found the name of the `*_inferencing.h` header in the zip's `src/` folder (you need it in §16), and you can point at the file that holds the weights.

## 16. Running inference on the M5Stack Core2

### Toolchain

Edge Impulse tests its Arduino library on the **ESP32 Arduino core 2.0.x** (2.0.4), and warns that core 3.x can fail to compile. Check which core your existing home-automation firmware uses before going further.

- **If you already use PlatformIO:** create a new project for board `m5stack-core2` with `lib_deps = m5stack/M5Unified`, unzip the Edge Impulse library into the project's `lib/` folder, and copy `firmware/tiny_voice_ptt/tiny_voice_ptt.ino` to `src/main.cpp`.
- **Python-free alternative, `arduino-cli`:**

```bash
brew install arduino-cli
```

```bash
arduino-cli config init
```

```bash
arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
```

```bash
arduino-cli core update-index
```

```bash
arduino-cli core install esp32:esp32@2.0.17
```

```bash
arduino-cli lib install M5Unified
```

```bash
arduino-cli config set library.enable_unsafe_install true
```

```bash
arduino-cli lib install --zip-path models/v1/<your-export>.zip
```

```bash
arduino-cli board listall core2
```

The last command prints the board's FQBN (e.g. `esp32:esp32:m5stack-core2`). Use it in the commands below.

### The sketch

Open `firmware/tiny_voice_ptt/tiny_voice_ptt.ino` and **change the `#include <tiny_voice_inferencing.h>` line** to the header name you found in §15. Then read the sketch top to bottom. The key ideas:

1. `M5.Speaker.end()` before `M5.Mic.begin()`. On the Core2, the microphone and speaker share a pin (GPIO0), so only one can run at a time.
2. `mic_cfg.sample_rate = EI_CLASSIFIER_FREQUENCY`. The device records exactly the format we trained on (16 kHz).
3. One window = 32,000 `int16` samples = 64 KB, allocated in PSRAM if available.
4. `signal.get_data` is a callback. The classifier pulls slices of audio and converts them to float on the fly, avoiding a 128 KB float copy.
5. `run_classifier()` runs **MFCC + CNN**: preprocessing and inference, exactly as in Studio.
6. Only a confident command (≥ 0.80) triggers anything. `unknown` and `silence` never do.

Compile, flash and monitor (replace the FQBN and port with yours; `ls /dev/cu.*` lists ports):

```bash
arduino-cli compile --fqbn esp32:esp32:m5stack-core2 firmware/tiny_voice_ptt
```

```bash
arduino-cli upload --fqbn esp32:esp32:m5stack-core2 -p /dev/cu.usbserial-XXXX firmware/tiny_voice_ptt
```

```bash
arduino-cli monitor -p /dev/cu.usbserial-XXXX -c baudrate=115200
```

Press **A**, wait for "Listening…", and say "lights on". Expected serial output (numbers will differ):

```text
tiny-voice: 6 labels, 32000 samples per window at 16000 Hz
free heap 271384 bytes, free PSRAM 4152227 bytes
  fan_off     0.004
  fan_on      0.011
  lights_off  0.021
  lights_on   0.951
  silence     0.002
  unknown     0.011
=> lights_on (0.95)   dsp 104 ms, nn 9 ms, total 115 ms, min free heap 214560 bytes
```

**✅ Checkpoint:** say each command 5 times, 5 unrelated phrases, and stay silent 5 times. Write down every result.

**Troubleshooting**

| Symptom | Likely cause |
|---|---|
| `fatal error: …_inferencing.h: No such file` | `#include` name doesn't match the library, or the library isn't installed |
| Many compile errors inside the Edge Impulse library | ESP32 Arduino core 3.x. Use 2.0.x |
| Always `silence`, or all scores ~equal | Mic not recording: was `M5.Speaker.end()` called? Print a few samples of `audio[]` |
| Correct, but low confidence | Speaking too far away or too quietly. Try `mic_cfg.magnification`, and compare with the training levels (−35…−12 dBFS) |
| Works for you, fails for others | The synthetic-to-real gap (§13). Collect real recordings |

## 17. Benchmarking model size, RAM usage, latency, and accuracy

Measure what matters and write it down per model version. Create `models/v1/NOTES.md`:

```markdown
# tiny-voice v1  (date)

## Settings
- Dataset: config seed 1337, 500/class, configHash <from dataset/generation.json>
- MFCC: defaults (13 coeff, 0.02/0.02 s, 32 filters, FFT 256)
- Classifier: <layers>, <epochs> epochs, LR <x>, EI augmentation off

## Results
| Metric                          | float32 | int8  | How measured                         |
|---------------------------------|---------|-------|--------------------------------------|
| Synthetic test accuracy         |         |       | Studio → Model testing               |
| Flash (model + DSP)             |         |       | Studio → Deployment estimate         |
| Peak RAM (estimate)             |         |       | Studio → Deployment estimate         |
| DSP time on Core2 (ms)          |   —     |       | serial: dsp                          |
| NN time on Core2 (ms)           |   —     |       | serial: nn                           |
| Heap used by inference (bytes)  |   —     |       | free heap at boot − min free heap    |
| Firmware size (bytes)           |   —     |       | compile output "Sketch uses …"       |
| Real-world accuracy             |   —     |       | protocol below                       |
| False accepts / 100 non-commands|   —     |       | protocol below                       |
```

**Real-world protocol.** This is the number that actually matters.

- At least 3 people (more is better: different ages and genders), each saying every command 10 times.
- Two distances (≈ 0.5 m and ≈ 2 m) and two conditions (quiet, and TV/fan on).
- Per person: 10 unrelated phrases (including confusables like "fan of", "lights out") and 10 silent presses.
- For each attempt, record the expected label, the predicted label and the confidence.

From that table, compute:

- **Command accuracy**: correct commands ÷ commands spoken.
- **False reject rate**: commands that ended up "(ignored)".
- **False accept rate**: actions triggered by non-commands. Aim for as close to 0 as possible.

A reference point from Edge Impulse's ESP32 docs: an MFCC keyword-spotting impulse on a plain ESP32 took ~54 ms for DSP (with ESP-DSP) and ~4 ms for inference, with a 1 s window. Our window is 2 s, so expect DSP time to roughly double. Treat this only as a sanity check; your measurement is the truth.

**✅ Checkpoint:** the NOTES table is completely filled in for v1.

## 18. Integrating the model into the home automation firmware

Treat the recognizer as a module with a narrow interface, just like any other dependency:

```cpp
// voice_command.h
enum class VoiceCommand { None, LightsOn, LightsOff, FanOn, FanOff };

void voiceBegin();                         // mic config, buffer allocation
VoiceCommand voiceListen(float *confidence); // record 2 s, classify, apply threshold
```

```cpp
// voice_command.cpp (core of the mapping; recording and run_classifier() as in tiny_voice_ptt.ino)
static VoiceCommand toCommand(const char *label) {
  if (strcmp(label, "lights_on") == 0) return VoiceCommand::LightsOn;
  if (strcmp(label, "lights_off") == 0) return VoiceCommand::LightsOff;
  if (strcmp(label, "fan_on") == 0) return VoiceCommand::FanOn;
  if (strcmp(label, "fan_off") == 0) return VoiceCommand::FanOff;
  return VoiceCommand::None;  // unknown, silence, or anything new
}
```

Then, in your app's button handler, call `voiceListen()` and route the result to the functions that already control your lights and fan over the network.

Integration checklist:

- **Safety first.** Act only when `confidence ≥ threshold`. Optionally also require a margin (top score − second score ≥ 0.3), and show what was understood on screen before or while acting.
- **Speaker vs mic.** If your app plays sounds, switch explicitly: wait for `M5.Mic.isRecording()` to return 0, call `M5.Mic.end(); M5.Speaker.begin();`, and do the reverse before the next recording.
- **Memory.** Wi-Fi and your UI already use heap. Compare `ESP.getFreeHeap()` before and after `voiceBegin()` with Wi-Fi connected, and keep the audio buffer in PSRAM.
- **Blocking.** Recording plus inference blocks for ~2.1 s. That's fine for push-to-talk. If your app needs to keep serving network traffic, run voice on the other core (e.g. a FreeRTOS task pinned to core 1) later.
- **Labels by name, not index.** Map strings as above, so adding a class later doesn't silently shift the meaning of indices.

**✅ Checkpoint:** press the button, say "fan on", and the real fan turns on. Run the real-world protocol from §17 again through the full app.

---

# Part D: Sharing

## 19. Publishing the model on Hugging Face

### First, the license check (do not skip)

| Component | License | Implication |
|---|---|---|
| Kokoro-82M weights and voices | Apache-2.0 | Fine to use. The model card describes its training data as permissive or non-copyrighted and states no restriction on generated audio. |
| kokoro-js | Apache-2.0 | Not redistributed by us (npm installs it). |
| phonemizer.js (bundles eSpeak NG) | Declared Apache-2.0, but eSpeak NG is **GPL-3.0** (the discrepancy is an [open issue](https://github.com/xenova/phonemizer.js/issues/6)) | Matters only if you *redistribute phonemizer itself*. Program output is generally not covered by the program's license (GPL FAQ). This is not legal advice. |
| Background noise you added to `noise/` | Per dataset (see `noise/README.md`) | CC BY needs attribution in the model card. CC BY-NC means no commercial use. |
| Edge Impulse | Terms of Service + plan terms | The pricing page lists the free Developer plan as "no external distribution". **Read the current terms** before publishing a model trained there, and especially before publishing the exported library. |

### What to publish

- The **int8 `.tflite` model**: on the Studio **Dashboard**, find the section for downloading block outputs (at the time of writing, *Download block output*) and take the classifier's TensorFlow Lite **int8 quantized** file.
- A **model card** (`README.md`) describing what the model does and does not do.
- Pointers to this repo (generator + config), so anyone can reproduce the training data.

Prepare `models/hf/`:

```text
models/hf/
├── README.md
└── tiny-voice-int8.tflite
```

Model card skeleton (the YAML header is what Hugging Face indexes):

```markdown
---
license: apache-2.0
language: [en]
pipeline_tag: audio-classification
library_name: litert
tags: [keyword-spotting, tinyml, esp32, microcontroller, edge-impulse, int8]
---

# tiny-voice v1: offline voice commands for the ESP32

Classifies 2 s of 16 kHz mono audio into: lights_on, lights_off, fan_on, fan_off, unknown, silence.

- **Input:** MFCC features (13 coefficients, 20 ms frames, 32 mel filters, FFT 256). The preprocessing must match exactly.
- **Architecture:** <your layers>, <N> parameters, trained from scratch (no pretrained weights).
- **Training data:** 3,000 synthetic clips generated with Kokoro-82M (28 English voices), split by speaker.
- **Results:** synthetic test accuracy <x>% (int8); real-world accuracy <y>% (N speakers, protocol in repo).
- **Limitations:** English only; trained on synthetic voices; push-to-talk only (not always-listening).
- **Hardware:** M5Stack Core2 (ESP32 240 MHz): <ms> latency, <KB> RAM, <KB> flash.
```

### Upload (no Python: Hugging Face's JavaScript CLI)

Create a **write** token at huggingface.co → Settings → Access Tokens. Load it into the shell without saving it to history:

```bash
read -s HF_TOKEN && export HF_TOKEN
```

```bash
npx -p @huggingface/hub@2.18.1 hfjs upload <your-username>/tiny-voice models/hf --private
```

Start **private**, check the page on huggingface.co, then make it public from the repo settings.

**✅ Checkpoint:** the model page renders your card, and the `.tflite` downloads.

---

## What next?

- **Real recordings.** Record your household with the Core2: add a "record mode" to the sketch that saves WAVs to the microSD card. Upload them as extra test data with metadata `source=human`, and later as training data. This is the single biggest improvement available.
- **More voices.** Kokoro supports mixing voice style vectors, which would make synthetic "new" speakers.
- **More commands.** Add a class in `config/commands.json`, run `npm run generate -- --clean`, upload to a fresh project, and retrain. The pipeline doesn't change.
- **Always-listening mode.** Use `run_classifier_continuous()` with overlapping windows. It needs much stricter false-accept control.

## Glossary

| Term | Meaning |
|---|---|
| Augmentation | Label-preserving changes to training data that teach invariance |
| Batch / epoch | Samples per weight update / one full pass over the training set |
| Confusion matrix | Table of true label × predicted label |
| Cross-entropy | The loss for classification: −ln(probability of the correct class) |
| Data leakage | Evaluation data influencing training, which inflates scores |
| dBFS | Decibels relative to digital full scale |
| Domain shift | Difference between training data (synthetic) and real data (humans) |
| EON Compiler | Edge Impulse's model-to-C++ compiler: less RAM and flash than an interpreter |
| Inference | Running a trained model on new input |
| MFCC | Mel-frequency cepstral coefficients: compact spectral-shape features for speech |
| Nyquist frequency | Half the sample rate: the highest representable frequency |
| Overfitting | Memorising training data instead of learning the task |
| Quantization | Storing weights and activations as int8 instead of float32 |
| SNR | Signal-to-noise ratio in dB: speech level minus noise level |
| Softmax | Turns scores into probabilities that sum to 1 |
| Tensor arena | RAM buffer for a model's intermediate values on the microcontroller |
| Weights | The learned numbers inside a neural network |
