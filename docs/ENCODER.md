# Phase 1: training an encoder that recognises words it has never heard

This guide explains, for a software engineer with no machine-learning background, **what** we train, **why**, and **how it works**. It also gives the exact commands to reproduce every number. The overall plan is in [ARCHITECTURE.md](ARCHITECTURE.md).

**The question Phase 1 answers:** can a small network, trained once on a Mac, let a user enrol a brand-new word from 5 recordings, with the network's weights never changing, and then recognise that word reliably while rejecting words that were never enrolled?

---

## 1. Why the old approach can't do this

The original TinyVoice model (see [TRAINING.md](TRAINING.md)) is a **classifier**. Its last layer has exactly six outputs: `lights_on`, `lights_off`, `fan_on`, `fan_off`, `unknown`, `silence`. To add "coffee machine on" you would need a seventh output, so new training data, retraining, re-export and reflashing. That breaks the product promise.

## 2. The idea: embeddings

Think of the encoder as a **similarity-preserving hash**. Any 1-second recording goes in; 64 numbers come out. The 64 numbers are a point on a 64-dimensional sphere. The training goal is simple to state:

> Recordings of the **same word** should land **close together**; recordings of **different words** should land **far apart**, whoever says them and however they say them.

If the encoder learns that rule well enough, it applies to words it has *never seen*, because it hasn't memorised words. It has learned what makes two recordings "the same word" (the sequence of sounds) versus "different" (other sounds), and what to ignore (voice, speed, loudness, room, noise).

Then a new word costs nothing to add:

- **Enrol:** embed 5 recordings of "Jabba-dabba", average the 5 points, and store that one point (the *prototype*).
- **Recognise:** embed the new recording and measure its angle to every stored prototype (*cosine similarity*: 1.0 means the same direction, around 0 means unrelated).
- **Decide:** accept the closest prototype only if it is close enough (the *threshold*) **and** clearly closer than the second closest (the *margin*). Otherwise answer "unknown".

This is the code in `src/fewshot/matcher.ts`, which the firmware will reproduce line by line.

## 3. The five pieces, kept separate

| Piece | What it is here | Where |
|---|---|---|
| **Preprocessing** | 1 s of audio → a 49 × 40 log-Mel spectrogram (49 time steps of 20 ms, 40 frequency bands), measured relative to the loudest moment | `src/features/logmel.ts` |
| **Architecture** | The shape of the network: a 10×4 convolution, then 5 depthwise-separable blocks, average pooling, a dense layer to 64 numbers, and normalisation to length 1. Fixed before training. | `src/encoder/model.ts`, `config/encoder.json` → `model` |
| **Weights** | ~64,000 numbers inside those layers. They start random and are the only thing training changes. | `models/encoder/<run>/checkpoints/best.bin` |
| **Training** | Repeatedly showing the network batches of recordings and nudging the weights to reduce the *loss* (a score of how badly same-word points cluster) | `src/encoder/train.ts`, `losses.ts`, `augment.ts` |
| **Inference** | Running the finished network on new audio. Weights are frozen. Enrolment and matching are inference plus a little arithmetic. | `src/encoder/embed-clips.ts`, `src/fewshot/` |

## 4. How the training works

### 4.1 Data

- **Training words: 1,000 English words from the Multilingual Spoken Words Corpus (MSWC).**
  - These are single words cut out of Common Voice sentences, spoken by tens of thousands of volunteers on their own microphones. Up to 200 recordings per word, picked to come from as many different people as possible.
  - The number of *different words* matters most: it is what teaches the general skill.
- **Never used for training:**
  - **All of Google Speech Commands** (35 words, 2,618 people), plus plurals and close variants of those words ("houses", "learning"), checked by a unit test.
  - 180 more MSWC words (60 dev, 120 test).
  - The invented names.
- These held-out words are what we evaluate on. If accuracy is high on them, the encoder has learned the general skill rather than memorised its training words.

Only compact spectrograms are stored (`corpora/features/*.u8`, 1,960 bytes per clip), never the audio, so the corpora take about 650 MB instead of about 11 GB.

### 4.2 One training step

1. **Sample a batch:** 64 random training words × 4 recordings each = 256 clips.
2. **Augment** each clip with fresh random effects:
   - people talking in the background (babble), fan, hum or other noise, at 0–25 dB signal-to-noise ratio
   - room echo
   - microphone colouring
   - speaking 15% faster or slower
   - shifting in time
   - blanking a few tiny time and frequency slices

   The network never sees the same clip twice in quite the same way, so it can't memorise; it has to learn what stays the same.
3. **Forward pass:** the network turns the 256 spectrograms into 256 points on the sphere.
4. **Loss (GE2E):** for every clip, average its word's *other* 3 clips into a prototype (just like enrolment). Then ask: is this clip closer to its own word's prototype than to the 63 other words' prototypes? The loss is high when the answer is "not clearly", and low when every clip picks its own word by a wide margin.
5. **Backward pass:** calculus (automatic differentiation) works out, for each of the ~64,000 weights, which direction would lower the loss, and the optimiser (Adam) moves every weight a tiny step that way.

That is one step, 0.2–0.6 s on the Mac's GPU depending on what else the machine is doing. Training runs 12,000 of them (15 epochs × 800 steps, about 3 million augmented clips). The step size (the *learning rate*) warms up, then decays smoothly, which helps the network settle.

### 4.3 Checking progress honestly

Every 1,600 steps, training pauses and runs the real task on **dev words and speakers it never trained on**: enrol 5 recordings, match the rest, measure. The checkpoint with the best dev score is kept as `best`. The **test** sets are used once, at the end, for the reported numbers. If we tuned on test data, the numbers would flatter us.

## 5. How we measure

An **episode** simulates one user's vocabulary: 10 enrolled words, queries of those words (should match the right word), and queries of 10 *other* words (should come back unknown). Hundreds of random episodes are averaged.

| Protocol | Who enrols, who speaks | Answers |
|---|---|---|
| same-speaker | One person enrols and then speaks (their other repetitions) | "Does it work for the person who set it up?" (the main product case) |
| cross-speaker | One person enrols, someone else speaks | "Does it work for my partner?" |
| multi-speaker | k different people's recordings are enrolled | Scaling to 20, 50 and 100 names |

The numbers:

- **Closed-set accuracy:** the closest prototype is the right word. Ignores rejection, so it is an upper bound.
- **At 5% FAR:** set the threshold so that only 5% of never-enrolled words are wrongly accepted, then for real queries count:
  - **accept:** recognised as the right word (want high)
  - **subst:** recognised as the *wrong* word. This is the dangerous error, the wrong device switching on.
  - **reject:** "unknown". Annoying but safe: the user repeats.
- **EER:** the threshold where missed words equal false accepts. A single "lower is better" summary.

Baselines, to show the trained encoder is worth it:

- **Untrained encoder:** the same network with random weights.
- **Raw log-Mel:** compare spectrograms directly, no network.
- **MFCC + DTW:** the classic training-free template matcher used by older voice-dialling devices.

A conventional classifier can't appear in these tables at all: it cannot accept a word it wasn't trained on.

## 6. Run it yourself

Everything runs in Node 24 on the Mac. No Python. The GPU is used through WebGPU (Metal).

```bash
npm install
```

Speech Commands, evaluation only: a 2.4 GB download, about 1 minute of extraction, then the archive is deleted.

```bash
npm run corpus:speech-commands
```

MSWC: plan which archives to stream (downloads a 383 MB index).

```bash
npm run corpus:mswc:plan
```

MSWC: stream 15.1 GB and keep about 460 MB of features. Resumable: Ctrl+C and rerun.

```bash
npm run corpus:mswc
```

Optional: the synthetic invented-names evaluation set (Kokoro, about 10 minutes).

```bash
npm run corpus:kokoro-names
```

Smoke test, about 2 minutes. It should print a falling loss and a dev score.

```bash
npm run encoder:train -- --run smoke --quick
```

The real training run (1–2 hours on an M4, depending on system load):

```bash
npm run encoder:train -- --run ge2e-64
```

Evaluate on the held-out test sets, with baselines:

```bash
npm run encoder:evaluate -- --run ge2e-64 --baselines
```

Experiments are config overrides, for example a 32-dimensional embedding or triplet loss:

```bash
npm run encoder:train -- --run ge2e-32 --set model.embeddingDim=32
```

```bash
npm run encoder:train -- --run triplet-64 --set training.loss=triplet
```

All the embedding-size and loss comparisons at an equal budget (5 runs, about 2.5 hours, resumable), then a side-by-side table in `models/encoder/COMPARISON.md`:

```bash
npm run encoder:comparisons
```

**Checkpoints while training:**

- The loss starts near ln(64) ≈ 4.2 (a random guess among 64 words) and falls steadily. If it doesn't move in the first ~500 steps, something is wrong.
- The dev score rises quickly at first and then slowly. Don't worry about small dips; the `best` checkpoint keeps the peak.
- Throughput is about 1,000–1,300 clips/s on an M4. If you see under 50, the GPU backend didn't start (check the first line: `TensorFlow.js backend: webgpu`).

## 7. Results

Every number here is **measured**, by real inference on real recordings (except the rows marked *synthetic*). Full tables: [`models/encoder/ge2e-64/report.md`](../models/encoder/ge2e-64/report.md).

**The run:**

- **Model:** `ge2e-64`, 66,048 weights (about 65 KB as int8), 4.04M multiply-adds per 1 s clip, 64-number embedding.
- **Training:** 12,000 steps (15 epochs, about 3.1M augmented clips) on 907 MSWC words, using the GE2E loss.
- **Time:** 63 minutes of wall-clock time on a fanless M4 MacBook Air.
- **Resumes:** two, at step 3,200 (switching to the shorter 15-epoch schedule) and step 8,000 (picking up the memory fix). Each resume restarts the optimizer's momentum.
- **Checkpoint chosen:** step 11,200, picked by dev score (63.9%), never by test results.

**How to read the tables:**

- **Closed-set:** how often the closest enrolled word was the right one.
- **Accept @5% FAR:** the threshold is set so that 5% of never-enrolled words get (wrongly) accepted. *Accept* is the share of real queries recognised as the right word.
- **Wrong:** the share recognised as the *wrong* word, the dangerous error.

All words and speakers are unseen in training.

### 7.1 The core claim: unseen words from a few recordings, weights frozen

| Speech Commands, **same speaker** enrols and speaks (unseen words *and* unseen people) | Closed-set | Accept @5% FAR | Wrong | Accept @1% FAR |
|---|---|---|---|---|
| 1 recording per word | 91.6% | 67.0% | 1.9% | 40.1% |
| 3 recordings | 96.5% | 83.0% | 0.8% | 64.4% |
| **5 recordings** | **97.4%** | **85.7%** | **0.6%** | **73.7%** |

**This is the Phase 1 success condition, measured.** Enrol a word the encoder never heard, from a person it never heard, with 5 recordings. The right word is the closest match 97% of the time. With strict rejection (only 5% of unknown words get through), 86% of commands are accepted and fewer than 1 in 100 goes to the wrong word. No weight changed.

### 7.2 Against the baselines

Accept @5% FAR, with closed-set accuracy in brackets. Trained encoder and DTW are compared on the **identical episodes** (60 per task; DTW is too slow for more). The no-network and untrained baselines are on all episodes.

| Task | **Trained encoder** | MFCC + DTW templates | Raw log-Mel (no network) | Untrained encoder |
|---|---|---|---|---|
| Same speaker, 1 recording | **70.3%** (93.2%) | 18.3% (73.8%) | 9.0% (31.5%) | 4.1% (22.5%) |
| Same speaker, 3 recordings | **86.4%** (96.5%) | 59.1% (89.4%) | 9.8% (36.3%) | 4.8% (29.4%) |
| Same speaker, 5 recordings | **85.7%** (97.4%) | 81.6% (94.7%) | 17.5% (52.2%) | 15.5% (50.1%) |
| Cross-speaker, 5 recordings | **36.6%** (77.7%) | 3.9% (40.3%) | 2.0% (17.1%) | 1.0% (14.0%) |
| MSWC test words, 5 recordings | **68.5%** (93.1%) | 17.0% (66.5%) | 5.1% (40.1%) | 2.1% (22.8%) |
| Invented names, same voice (*synthetic*) | **92.7%** (97.7%) | 89.6% (99.6%) | 22.2% (53.1%) | 5.4% (31.2%) |
| Invented names, cross-voice (*synthetic*) | **42.0%** (82.5%) | 26.2% (80.2%) | 4.0% (29.4%) | 1.0% (15.8%) |

What this shows:

- **Training is what makes it work.** The same network with random weights is barely better than chance.
- **The encoder beats classic DTW template matching on accepted commands in every row.** The gap is huge with 1 recording (70% vs 18%), for other speakers (37% vs 4%) and for MSWC's varied recordings (69% vs 17%).
- **DTW holds up only in its home case:** the same person repeating a word 5 times (82% vs 86%).
  - There, DTW made *zero* wrong-word errors, against the encoder's 0.6%.
  - On the synthetic same-voice names (near-identical takes) DTW has slightly higher closed-set accuracy, though it still accepts fewer commands at 5% FAR.
- **Practical difference on the device:** DTW keeps every recording as a template and compares against all of them; its cost grows with names × recordings. The encoder stores one 64-number prototype per name, and matching is a dot product.

### 7.3 Who is speaking, how many names, and invented words

| Task (5 recordings per word unless noted) | Closed-set | Accept @5% FAR | Wrong |
|---|---|---|---|
| Speech Commands, **cross-speaker** (one person enrols, others speak), 1 / 3 / 5 / 10 recordings | 65.8 / 75.1 / **75.9** / 69.2% | 24.9 / 32.6 / **33.7** / 23.9% | 3.9 / 3.6 / 3.1 / 4.1% |
| MSWC test words, enrolment by 5 different people, 10 names (1 / 3 / 5 / 10 recordings) | 80.5 / 90.4 / **93.0** / 94.4% | 41.2 / 61.1 / **67.7** / 71.9% | 3.1 / 2.1 / 1.8 / 1.6% |
| MSWC test words, **20 / 50 / 100 names** | 88.4 / 79.8 / 72.0% | 57.7 / 39.7 / 28.0% | 2.5 / 3.2 / 3.4% |
| Invented names (*synthetic*, Kokoro), same voice | 99.4% | 97.8% | 0.4% |
| Invented names (*synthetic*), cross-voice | 82.2% | 40.6% | 2.8% |

- **Other people are much harder than the enroller:** 34% accepted cross-speaker versus 86% same-speaker. The household-member case needs work: per-person enrolment, or more speaker diversity in training.
  - *Why 10 recordings scores below 5 cross-speaker:* only people who repeated a word 10+ times can enrol at 10-shot. That is a small, unusual group, and a single person's 10 repeats add little about how *other* people sound.
- **Vocabulary size:** closed-set accuracy falls from 93% (10 names) to 72% (100 names), with multi-speaker enrolment on harder, real-world MSWC clips. The 20-name target is at 88%; the 100-name stretch goal needs a stronger encoder.
- **Confusable invented names** (each voice enrols all 19 names at once, synthetic):
  - "Jabba-dabba" vs "Jibba-jabba": 0% confusion
  - "Tindra" vs "Tandra": 0% confusion
  - "Zorblix" heard as "Zorblax": 8%

### 7.4 Noise (enrolment in a quiet room, commands spoken in noise)

| Same-speaker, 3 recordings | Closed-set | Accept @5% FAR | Wrong |
|---|---|---|---|
| Quiet | 96.5% | 83.0% | 0.8% |
| Household noise (taps, dishes, fan, hum), 5 dB SNR | 87.7% | 53.2% | 1.7% |
| Other people talking, 10 dB SNR | 80.1% | 38.5% | 2.0% |
| Other people talking, 5 dB SNR | 67.0% | 24.5% | 2.6% |
| Other people talking, 0 dB SNR | 47.1% | 13.6% | 3.3% |

**This is the clearest weakness.** Background conversation hurts a lot, even at 10 dB, where the speaker is about three times louder than the chatter. Training did include babble at 5–30 dB SNR. Likely fixes:

- longer training with more noise variety, including real recordings
- enrolling under similar noise
- using push-to-talk and the device's close-talk distance to keep the effective SNR high

TV and music remain untested (no licensed recordings yet).

### 7.5 Running as int8 on the device (simulated)

Batch norm was folded into the weights, the weights were quantised to int8 per channel, and activations to int8 (calibrated on dev clips only).

- **Embeddings:** mean cosine against float32 is 0.9988 over 118,955 clips (worst case 0.94).
- **Accuracy is unchanged:** every task stays within 0.4 points. For example, same-speaker 5-shot accept is 85.7% in float32 and 85.4% in int8.
- **Size:** 63,936 bytes of int8 weights, plus 8.7 KB of biases and scales.

### 7.6 One fixed threshold, chosen in advance

The device can't tune its threshold on test data. Calibrating one threshold on the dev tasks (τ = 0.715) and applying it unchanged to test gives:

| Test task | Real false-accept rate | Accept | Wrong | … with margin rule 0.10 |
|---|---|---|---|---|
| Same-speaker, 5 recordings | **12.0%** | 91.5% | 1.3% | FAR 10.0%, accept 85.7%, wrong 0.1% |
| Cross-speaker, 5 recordings | 5.7% | 35.3% | 3.4% | FAR 6.1%, accept 35.6%, wrong 2.3% |
| MSWC, 10 names | 2.0% | 51.2% | 0.9% | FAR 2.3%, accept 53.7%, wrong 0.5% |
| MSWC, 100 names | **16.5%** | 48.3% | 9.0% | FAR 10.9%, accept 40.2%, wrong 3.1% |

- **A single global threshold does not transfer well.** When the enroller says a word they never enrolled, it still sounds like *them*, so it scores closer to their own prototypes. Same-speaker false accepts reach 12% instead of the 5% aimed for.
- **The fix is speaker-aware calibration:** for example, normalising each score against the user's other prototypes, or calibrating on same-speaker data. This is a Phase 2 item.
- **The margin rule works as intended:** requiring the best match to beat the runner-up by 0.10 cuts wrong-word acceptances by 3–10×, at a modest cost in acceptance.

### 7.7 Embedding size and loss: what matters?

Five extra runs, each changing **one** thing from the reference, all with the same shorter budget (4,800 steps, a 6-epoch schedule). Reproduce with `npm run encoder:comparisons`; full table in [`models/encoder/COMPARISON.md`](../models/encoder/COMPARISON.md). Accept is at 5% FAR; EER is lower-is-better.

| Run (4,800 steps) | Weights | Same spk 5-shot: accept / EER | Cross spk 5-shot accept | MSWC 10 names accept | MSWC 100 names closed-set | **Mean accept, all 16 tasks** |
|---|---|---|---|---|---|---|
| GE2E, **32**-number embedding | 61,920 | 83.6% / 11.4% | 27.1% | 57.5% | 64.1% | 46.0% |
| GE2E, **64** (reference) | 66,048 | 81.8% / 10.5% | 27.4% | 58.4% | 65.2% | 46.4% |
| GE2E, **128** | 74,304 | 82.1% / 10.9% | 28.0% | 58.9% | 65.3% | 46.8% |
| **Softmax** classifier, 64 | 66,048 | 78.9% / 11.3% | 27.6% | 54.7% | 62.7% | 44.1% |
| **Triplet** (batch-all), 64 | 66,048 | 76.2% / 13.8% | 21.1% | 47.8% | 56.6% | 39.4% |
| *Main run: GE2E 64, **12,000** steps* | 66,048 | 85.7% / 10.0% | 33.7% | 67.7% | 72.0% | **53.5%** |

What we learned:

- **Embedding size barely matters between 32 and 128** (mean 46.0 / 46.4 / 46.8%). That's within what a second random seed would probably change; we ran one seed per setting, so differences of about 1 point are not meaningful.
  - We keep **64**.
  - **32 is a valid choice** if flash or RAM gets tight: each enrolled name shrinks from 64 to 32 bytes as int8, and the comparison is twice as fast.
- **GE2E is the best loss here.**
  - The conventional **softmax classifier** comes 2.3 points behind. That's closer than the literature suggests, but it's behind on every same-speaker and MSWC task.
  - **Triplet** comes 7 points behind. This differs from Rusci & Tuytelaars, who found triplet best, but our triplet setup (batch-all, margin 0.3) wasn't tuned.
  - GE2E's training step mirrors enrolment (average the other clips into a prototype, then compare), which is a plausible reason it suits this task.
- **Training longer is the biggest lever we've found:** 12,000 steps instead of 4,800 adds **7 points** on average, far more than any embedding-size or loss change. The obvious next experiment is a longer run (or more training words). On this MacBook Air that means a few hours.

### 7.8 Verdict

| Phase 1 question | Answer (measured) |
|---|---|
| Can unseen words be recognised from ~5 recordings without changing any weight? | **Yes.** 97.4% closed-set; 85.7% accepted at 5% FAR with 0.6% wrong-word (same speaker, unseen words and people). |
| Is training worth it versus no-training baselines? | **Yes** (§7.2). |
| Which embedding size and loss? | **64-d GE2E.** 32–128 are equivalent; GE2E beats softmax by 2.3 and triplet by 7 points; longer training beats both (§7.7). |
| Does it survive int8? | **Yes**, in simulation: no measurable loss |
| Size and compute within the ESP32 budget? | By design: 65 KB of weights, 4.0M MACs. **Latency still to be measured on the device** (Phase 2). |
| Ready for product? | **Not yet.** Noise robustness, other speakers, 100-name vocabularies and threshold calibration need work, and none of this has touched the Core2 microphone. |

**Compared with prior art** (not directly comparable: different test sets and protocols): Rusci & Tuytelaars 2023 report 0.56 (22k weights) and 0.76 (407k) accuracy at 5% FAR for 10-way 10-shot Speech Commands. Our 66k-weight model gets 71.9% on the most similar setting we have (MSWC test words, 10-way, 10 recordings from different people), which is the same range.

## 8. What Phase 1 does not prove yet

- **The Core2 microphone.** All recordings so far are other people's laptops and phones. Phase 2 records an evaluation set on the Core2 itself.
- **Speed and memory on the ESP32.** The model's size and multiply-add count are design figures. Real latency, RAM and tensor arena use are measured in Phase 2.
- **int8 on real hardware.** §7.5 is a faithful simulation. Phase 2 checks the device's actual output against it.
- **Commands in one breath.** This encoder sees single words. "Turn on Jabba-dabba" without a pause is Phase 4.
- **A threshold that works for everyone.** §7.6 shows one global threshold doesn't transfer; per-speaker calibration is needed.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `Backend name 'webgpu' not found` | The `webgpu` package didn't load. Run `npm install`, and check you are on Apple Silicon or a GPU-capable machine. As a slow fallback, set `TINY_VOICE_BACKEND=cpu`. |
| `OffscreenCanvas is not defined` | Some code called `dataSync()`; use `await tensor.data()` |
| `... was extracted with a different feature spec` | `src/features/logmel.ts` changed. Rerun the corpus imports, then retrain. |
| MSWC import stops on a network error | Rerun `npm run corpus:mswc`; finished archives are skipped |
| Disk full | Features are small, but downloads pass through `corpora/archives/`. The Speech Commands archive is deleted after extraction; `corpora/archives/mswc-en-splits.tar.gz` (383 MB) can be deleted once the plan exists. |
| Training gets slower over time | On a fanless MacBook Air the GPU throttles under sustained load (measured: about 1,380 → 650–850 clips/s after ~10 minutes). Expect long runs to take about twice as long; a short pause (stop, then rerun with `--resume`) restores full speed for a while. Memory growth from the WebGPU backend is handled by running Node with `--expose-gc` (already in the npm script). |
| Need to stop training | Ctrl+C, then rerun the same command with `--resume`: it continues from the last checkpoint (saved every `evalEverySteps`). Optimizer momentum restarts, which costs little. |
