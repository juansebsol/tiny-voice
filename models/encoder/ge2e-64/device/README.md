---
license: apache-2.0
language:
  - en
pipeline_tag: audio-classification
tags:
  - keyword-spotting
  - few-shot
  - speech-embedding
  - tinyml
  - microcontroller
  - esp32
  - m5stack
  - int8
  - on-device
datasets:
  - MLCommons/ml_spoken_words
  - google/speech_commands
---

# tiny-voice encoder (ge2e-64): teach a microcontroller new words by voice

A 66,048-weight int8 network that turns one second of speech into 64 numbers, a "fingerprint" of the word. Say a new word 8 times and its fingerprint is stored. After that, the device recognises the word, or answers "not sure" for words it wasn't taught. There is no internet, no retraining and no reflashing. The network's weights never change on the device.

It is built for the **M5Stack Core2** (original ESP32 at 240 MHz, no vector instructions). The weights take 72,640 bytes and one recognition costs about 4 million multiply-adds, which takes **227 ms on the Core2** (measured).

> **Status: research preview.** The accuracy numbers below were measured on recorded speech on a computer, using the device's exact integer arithmetic. On the Core2 itself, speed, memory and accuracy through its own microphone have been measured, the accuracy for one speaker so far ([On the Core2](#on-the-core2-measured)).

Code, firmware and training pipeline: [github.com/juansebsol/tiny-voice](https://github.com/juansebsol/tiny-voice)

## What it does

```text
teach:      say "Jabba-dabba" 8 times → 8 fingerprints → average → store 64 numbers
recognise:  say a word → fingerprint → compare with every stored word
            → closest one, if it is close enough and clearly closer than the runner-up
            → otherwise "not sure"
```

The model knows **no words out of the box**. It has learned what makes two recordings "the same word" in general, so it works on words it never heard in training, including invented names.

## Files

| File | What it is |
|---|---|
| `model.json` | The int8 model: layer shapes, int8 weights, int32 biases, per-channel scales (base64), the input quantisation and the default decision rule (`info.threshold`, `info.margin`) |
| `report.md` / `report.json` | Accuracy of this exact file, measured with the device arithmetic, and how the decision rule was calibrated |

## How to use it

- **On a Mac, with your own voice:** clone the repository, run `npm install`, then `npm run playground` and open http://localhost:5180. The page teaches and tests words through the microphone with the same int8 arithmetic as the Core2. It shows every step: the sound, the spectrogram, the 64 numbers and the comparison.
- **On an M5Stack Core2:** the firmware in `firmware/` (PlatformIO) has the model compiled in. You type a name for each word on the touchscreen and teach it with 8 takes; it holds up to 32 words. See [docs/DEVICE.md](https://github.com/juansebsol/tiny-voice/blob/main/docs/DEVICE.md).
- **In your own code:** the audio front end has to match **exactly**, or the fingerprints are meaningless. There are two reference implementations that agree bit for bit on the encoder:
  - TypeScript: [`src/features/logmel.ts`](https://github.com/juansebsol/tiny-voice/blob/main/src/features/logmel.ts) and [`src/device/engine.ts`](https://github.com/juansebsol/tiny-voice/blob/main/src/device/engine.ts)
  - C++ (no dependencies): [`firmware/lib/tiny_voice/src/`](https://github.com/juansebsol/tiny-voice/tree/main/firmware/lib/tiny_voice/src)

## On the Core2 (measured)

M5Stack Core2 (original ESP32 at 240 MHz) running the firmware in `firmware/`. Details and method: [docs/DEVICE.md, section 7](https://github.com/juansebsol/tiny-voice/blob/main/docs/DEVICE.md#7-results).

| What | Result |
|---|---|
| Time per word | **227 ms**: 40 ms from sound to spectrogram, 187 ms for the network (10 runs on a synthetic clip). On 198 real recordings through the microphone: median 228 ms, slowest 230 ms |
| RAM for recognition | 139,184 bytes: 64,000 network working memory (kept in internal RAM), 48,000 for the 1.5 s recording, 17,324 sound processing, 9,860 for 32 taught words. Counted from the compiled firmware; stack not included |
| Flash | 72,640 bytes of weights; 83,776 with the sound-processing tables and engine code (symbol sizes in the compiled firmware) |
| Internal RAM left free | 181,208 bytes with the demo app idle (lowest ever 162,912) |
| Accuracy through the Core2's microphone | One speaker, quiet room, 12 taught words, 72 blind tries plus 30 tries of untaught words. The closest word was right **95.8%** of the time. The default rule recognised **65.3%**, answered "not sure" 33.3%, chose the wrong word 1.4%, and accepted **none** of the untaught words. Below |

### Through the Core2's microphone

Every fingerprint in this test was computed on the Core2 from its own microphone (`npm run device:mic-test` in the repository, about 11 minutes per person; [details](https://github.com/juansebsol/tiny-voice/blob/main/docs/DEVICE.md#7-results)).

| Threshold (margin 0.06) | Right word recognised | Wrong word | Untaught words accepted |
|---|---|---|---|
| 0.70 | 77.8% | 1.4% | 1 of 30 |
| 0.75 | 72.2% | 1.4% | 0 of 30 |
| **0.787 (default)** | **65.3%** | 1.4% | 0 of 30 |
| 0.80 | 61.1% | 1.4% | 0 of 30 |

The words separate well (the closest word was right in 69 of 72 tries), but the default threshold, calibrated on laptop and phone microphones, is cautious on the Core2's: no untaught word scored above 0.72, while 18 real tries scored below 0.787. "Turn on" and "turn off" caused most of the rest (fingerprints 0.89 alike: 5 close calls and the only wrong word). One speaker is too few to move the default, so it stays at 0.787 until more people run the test.

## How it works

### From sound to spectrogram

1. Record 1.5 s of 16 kHz mono audio, then keep the loudest 1 s window, which is where the word is.
2. Every 20 ms, take a 30 ms Hann window, a 512-point FFT and 40 Mel bands from 60 to 7,800 Hz, in dB. That gives a 49 × 40 spectrogram, stored as bytes in 0.5 dB steps.
3. Make it relative to the loudest moment: subtract the loudest frame's mean dB and divide by 20 (floor −4). Loud and quiet speakers, near and far, look the same to the network.

### The network

| Layer | Output (time × frequency × channels) |
|---|---|
| Input spectrogram | 49 × 40 × 1 |
| Convolution 10×4, stride 2 | 25 × 20 × 64 |
| Depthwise-separable block, stride 2 | 13 × 10 × 64 |
| Depthwise-separable block | 13 × 10 × 64 |
| Depthwise-separable block, stride 2 | 7 × 5 × 128 |
| Depthwise-separable block | 7 × 5 × 128 |
| Depthwise-separable block | 7 × 5 × 128 |
| Average over time and frequency | 128 |
| Dense layer | 64 |
| Scale to length 1 | 64 (the fingerprint) |

66,048 weights and 4.04M multiply-adds per clip. The int8 version folds batch norm into the weights and uses per-channel int8 weights and int8 activations, which were calibrated on held-out clips only. It needs two activation buffers of 32,000 bytes.

### Teaching and deciding

- **Teaching a word:** the stored fingerprint is the average of its takes, scaled to length 1. A word costs 64 numbers.
- **Comparing:** the score is the dot product (cosine similarity), from −1 to 1.
- **Default rule** (in `model.json`): accept the closest word if its score is at least **0.787**, and if it beats the runner-up by at least **0.06**. Otherwise answer "not sure". The rule was calibrated on held-out *development* speakers for 5% false accepts, then checked once on test speakers.

## Training

- **Data:** 907 English words from the [Multilingual Spoken Words Corpus](https://huggingface.co/datasets/MLCommons/ml_spoken_words) (MSWC). These are single words cut from Common Voice sentences, spoken by many volunteers on their own microphones, up to 200 recordings per word.
- **Held out from training:**
  - Every word in Google Speech Commands, plus plurals and close variants (checked by a unit test)
  - 180 more MSWC words, used as development and test words
  - All the evaluation speakers
- **Noise mixed in during training:**
  - Babble (other MSWC training clips)
  - The six Speech Commands background-noise recordings
  - Synthetic white, pink and brown noise, mains hum and fan noise
  - Plus room echo, microphone colouring, ±15% speed, time shifts and small masked slices
- **Loss:** GE2E. Each clip is pulled toward the average of the other clips of its word and pushed away from the other words' averages. It mirrors how enrolment works. In an equal-budget comparison, it beat a softmax classifier by 2.3 points and a triplet loss by 7 points on mean acceptance.
- **Run:** 12,000 steps of 64 words × 4 clips (about 3.1M augmented clips), 63 minutes on an M4 MacBook Air through TensorFlow.js on WebGPU. The checkpoint (step 11,200) was chosen by development score, never by test results.

## Results

All words and all speakers below were unseen in training. A few terms:

- **Picked correctly:** the closest taught word was the right one.
- **Accepted:** with the decision threshold set so that 5% of never-taught words slip through, how often the right word was recognised.
- **Wrong word:** recognised as a *different* taught word, the worst error.

**This exact int8 file**, run with the device arithmetic (38,925 test clips; [report.md](report.md)):

| Task (5 recordings per word) | Picked correctly | Accepted |
|---|---|---|
| Same person teaches and speaks (Speech Commands) | 97.1% | 85.7% |
| One person teaches, others speak, 10 words | 75.7% | 33.4% |
| 5 different people teach, others speak, 10 words (MSWC test words) | 92.7% | 66.7% |

The int8 model loses almost nothing against the float model: same-person acceptance is 85.7% for both, and the average fingerprint similarity is 0.9989.

**With the default rule** (same person, 5 recordings, test speakers): 4.6% of untaught words were accepted, 83.4% of real commands were accepted, and 0.4% went to the wrong word.

**How many takes to ask for** (19 Speech Commands speakers, 135 words, one word taught at a time, 10 random orders):

| Takes | Right word accepted | Untaught words accepted |
|---|---|---|
| 3 | 83.1% | 0.9% |
| 5 | 86.0% | 0.9% |
| 8 | **88.0%** | 0.9% |

**Against classic template matching** (MFCC + DTW, which is what older voice-trained modules use; float model, identical test episodes):

| | This encoder | MFCC + DTW |
|---|---|---|
| Same person, 1 recording | 70.3% | 18.3% |
| Same person, 5 recordings | 85.7% | 81.6% |
| One person teaches, others speak | 36.6% | 3.9% |

**Harder conditions** (float model; int8 stays within 0.4 points wherever both were measured):

| Condition | Result |
|---|---|
| 100 taught words (MSWC, 5 people teaching) | 72.0% picked correctly (93.0% with 10 words) |
| Other people talking at 10 dB below the speaker (3 recordings) | 38.5% accepted, against 83.0% in quiet |
| Household noise (taps, dishes, fan, hum) at 5 dB | 53.2% accepted |

## Limitations

- **Other people saying your word** are accepted only about a third of the time. Each person in a household should teach their own copy of a word.
- **Background conversation hurts a lot**, even when the speaker is clearly louder. TV and music are untested.
- **Short words made only of soft sounds** are the hardest to separate from other words. Longer names with hard consonants work better. That comes from synthetic tests and live tries, not yet from a measurement on real speakers.
- **Large vocabularies** degrade: 72% picked correctly with 100 words.
- **One word or short phrase, at most 1 second.** It doesn't spot words inside continuous speech.
- **English training data.** Other languages are untested.
- **Push-to-talk.** It hasn't been evaluated as an always-listening wake word, and it isn't designed for that.
- **On the Core2's microphone, measured for one speaker only.** With the default rule a third of real tries came out "not sure" (no wrong answers apart from one "turn on" / "turn off" mix-up). Distance, noise and more speakers on the Core2 are still to measure.
- **Names that differ only at the end** ("turn on" / "turn off") came out "not sure" or wrong in half of their tries on the Core2. Pick names that sound different throughout.
- **Only run on the Core2 so far.** Other ESP32 chips are untested, and so are boards without PSRAM (the Core2 demo keeps its recording and its screen image there).

## Intended use

Hobby and home devices where a person teaches their own names for things ("desk lamp", "Jabba-dabba") and talks to the device up close.

**Not for:**
- identifying who is speaking, or anything security-related (it is not a voice lock)
- safety-critical or medical control
- transcribing speech

## Privacy

The model stores no audio. Teaching a word keeps only its 64-number fingerprint. The playground never saves recordings, and the firmware keeps fingerprints in the Core2's flash.

## Reproduce

Node.js 24+ on macOS (Apple Silicon for GPU training). No Python.

```bash
npm install
npm run corpus:speech-commands
npm run corpus:mswc:plan
npm run corpus:mswc
npm run encoder:train -- --run ge2e-64
npm run encoder:evaluate -- --run ge2e-64 --baselines
npm run device:export -- --run ge2e-64
npm run device:test
npm run device:takes
```

Full write-up of the method and results: [docs/ENCODER.md](https://github.com/juansebsol/tiny-voice/blob/main/docs/ENCODER.md).

## Licence and credits

- This model and the tiny-voice code: Apache-2.0, © 2026 Sebastian Solano ([juansebsol](https://github.com/juansebsol)). If you redistribute the model, changed or not, include the licence and the [NOTICE](https://github.com/juansebsol/tiny-voice/blob/main/NOTICE) file.
- Training words: **Multilingual Spoken Words Corpus**, CC BY 4.0. Mazumder et al., *Multilingual Spoken Words Corpus*, NeurIPS 2021 Datasets and Benchmarks.
- Evaluation and training noise: **Speech Commands v0.02**, CC BY 4.0. Warden, *Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition*, arXiv:1804.03209, 2018.
- Synthetic invented-name evaluation set (not training): generated with **Kokoro-82M**, Apache-2.0.
- Method background:
  - Wan et al., *Generalized End-to-End Loss for Speaker Verification*, ICASSP 2018 (GE2E)
  - Rusci & Tuytelaars, *Few-Shot Open-Set Learning for On-Device Customization of KeyWord Spotting Systems*, Interspeech 2023
