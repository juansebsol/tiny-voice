# Phase 2: tiny-voice on the M5Stack Core2

Phase 1 proved on a Mac that the encoder recognises words it has never heard. Phase 2 puts the same encoder on the original ESP32 in the Core2. You enrol a name by saying it eight times into the device's microphone, the name is stored in flash, and it is recognised by voice: no network, no retraining, no reflashing to add a word.

The roadmap is in [ARCHITECTURE.md](ARCHITECTURE.md); the encoder is explained in [ENCODER.md](ENCODER.md).

---

## 1. How the model gets onto the device

```
 models/encoder/ge2e-64/checkpoints/best      (float32 weights from training)
            │
            │  npm run device:export
            ▼
 fold batch norm into the weights → calibrate int8 ranges on dev clips → int8 model
            │                                         │
            ▼                                         ▼
 firmware/lib/tiny_voice/src/tv_model_data.cpp      src/device/engine.ts
 (C++ arrays, compiled into the firmware)           (the same arithmetic in TypeScript:
                                                     measures accuracy, writes golden vectors)
            │
            │  npm run device:test   (C++ on the Mac vs TypeScript, bit for bit)
            │  pio run -e core2 -t upload
            ▼
 Core2: microphone → log-Mel front end → int8 encoder → 64-d embedding → match against enrolled names
```

**Why our own int8 engine** instead of TensorFlow Lite Micro or Edge Impulse:

- The network uses only five operation types (convolution, depthwise convolution, 1×1 convolution, average pooling, a small dense layer), so the engine is about 150 lines of C++.
- Writing it ourselves gives three things the alternatives can't:
  - **Bit-exact verification:** the C++ is checked against the TypeScript reference on the Mac before it ever touches the device.
  - **No Python** step to convert the model.
  - **Full control** over memory.
- If more speed is needed later, the inner loops can call Espressif's ESP-NN kernels.

**How int8 inference works.** Every activation is stored as an 8-bit integer `q` plus two per-tensor constants, `real ≈ scale × (q − zeroPoint)`. Weights are 8-bit too, with one scale per output channel. Each layer:

1. multiplies and adds integers (exact),
2. rescales the 32-bit sum back to 8 bits with one float multiplier per channel,
3. rounds.

The ReLU is free: the output range starts at 0, so clamping at the zero point *is* the ReLU. The last steps (average pooling, the 128 → 64 dense layer, normalising to length 1) run in float32. They are tiny.

## 2. The files

| File | What it is |
|---|---|
| `firmware/lib/tiny_voice/src/` | The engine: portable C++ with no Arduino dependency |
| ↳ `tv_frontend.*` | Audio → 49×40 log-Mel features; picks the loudest 1 s of a recording |
| ↳ `tv_encoder.*` | Features → 64-number embedding (int8 inference) |
| ↳ `tv_matcher.*` | Prototype averaging, the threshold + margin decision, enrolment consistency check |
| ↳ `tv_vocabulary.*` | Enrolled names with stable device IDs; versioned, checksummed storage blob |
| ↳ `tv_model_data.*`, `tv_frontend_tables.cpp` | **Generated** by `npm run device:export`: weights and constants |
| `firmware/src/main.cpp` | The Core2 app: buttons, microphone, flash storage, serial commands |
| `firmware/src/ui.cpp` | The screens: the playground's dark theme, drawn off-screen in PSRAM and shown in one go; the multi-tap keypad for names; sample previews and screenshots for checking them |
| `firmware/test/host_test.cpp` + `golden_data.h` | The host test and its TypeScript-generated expected outputs |
| `firmware/platformio.ini` | Build settings (note `-ffp-contract=off`, explained below) |
| `src/device/engine.ts` | The reference engine in TypeScript (exact device arithmetic) |
| `src/device/export.ts` | Builds the int8 model, measures it, writes the C++ files and `models/encoder/<run>/device/model.json` |
| `src/device/model-file.ts` | Saves and loads that model.json (the int8 model for tools on the Mac) |
| `src/device/pipeline.ts` | The Core2 app's audio steps in TypeScript: 1.5 s recording → loudest 1 s → features → embedding |
| `src/device/takes.ts` | `npm run device:takes`: how many enrolment recordings to ask for, measured on real speakers with the int8 engine |
| `src/playground/` | `npm run playground`: try the engine with your own voice in the browser. `core.ts` is the engine behind the page; the local server and the Hugging Face Space (`browser.ts`, `npm run space:build`) both run it, with bit-identical results |
| `src/device/record.ts` | Records a test set through the Core2's microphone |
| `src/device/mic-test.ts`, `mic-score.ts`, `mic-bench.ts` | The Core2 microphone test: collecting it, scoring it, and the protocol and scoring rules |
| `src/device/screenshot.ts` | `npm run device:screenshot`: PNGs of the Core2's screen over USB (any screen, with sample data) |
| `src/device/serial.ts` | The USB serial link both use (no native modules) |

**`-ffp-contract=off`.** Compilers like to merge `a * b + c` into one fused instruction, which rounds once instead of twice. That is slightly *more* accurate, but different from TypeScript, and the encoder must match bit for bit. The flag turns the fusion off; on the ESP32 it costs nothing measurable.

## 3. Check it on the Mac first

The export also checks that the exact device arithmetic loses nothing against the float model:

```bash
npm run device:export
```

Compile the C++ engine with the Mac's own compiler and compare it against TypeScript:

```bash
npm run device:test
```

Expected: every encoder case `identical`, front-end differences of at most 1 step on under 1% of values, and `0 failed`.

### Try it with your own voice

```bash
npm run playground
```

Open http://localhost:5180 in Chrome or Safari (the Claude app's built-in browser blocks the microphone) and allow the microphone. Teach it a few names with 8 takes each (say them the way you normally would, not identically), then press **Listen** (or Space) and say one. The page draws every stage: the 1.5 s recording with the 1 s window it keeps, the log-Mel picture, the 64-number fingerprint, and each word's score against the threshold. **Test yourself** prompts your words in random order, plus words you haven't taught it, and keeps score. Move the sliders to see the trade-off between false accepts and "Not sure".

What runs is the Core2 app's pipeline (src/device/pipeline.ts) with the int8 model from `models/encoder/ge2e-64/device/model.json`. `device:export` writes that file from the same numbers as the C++, and the 16 golden encoder cases are bit-identical through it. Two things differ from the Core2:

- **The microphone.** It's your Mac's, with the browser's echo cancellation, noise suppression and automatic gain turned off.
- **The front end** runs in float64 instead of float32: at most one 0.5 dB step on under 1% of values.

Audio is processed in memory and never saved; taught words are stored as fingerprints in `.playground/vocabulary.json` (git-ignored).

## 4. Flash the Core2

> ⚠️ Flashing replaces the firmware currently on the Core2 (for example your home-automation app). Keep that project handy so you can flash it back. This test app becomes part of the main app in Phase 5.

1. Connect the Core2 with a USB-C cable that carries data.
2. Build and upload (PlatformIO downloads the ESP32 toolchain and M5Unified the first time):

   ```bash
   cd firmware && pio run -e core2 -t upload
   ```

3. Open the serial monitor:

   ```bash
   cd firmware && pio device monitor -b 115200
   ```

## 5. Enrol "Jabba-dabba" and test it

![The Core2 screens: first start, home with taught words, listening, recognised, not sure, typing a name, teaching takes, the word list, a word's menu](images/core2-ui.png)

The three labels at the bottom of the screen sit over the touch buttons **[A] [B] [C]**; tapping a label works too.

1. **[B] Teach** → type *Jabba-dabba* on the keypad → **Done**. It works like an old phone and like Home Deck's: tap **abc** once for a, twice for b; the letters of the key you're tapping show above the keys, and the letter is chosen after a second or when you tap another key. The first letter is a capital; **⇧** changes case (twice for caps lock), **#+=** has symbols and digits, hold **⌫** to keep deleting, **‹** or **[A]** cancels. The name is only the label: the device learns whatever sound you say in the takes.
2. For each of the 8 takes: press **[A] Record**, then say "Jabba-dabba" normally within 1.5 s. The ring around the microphone grows with your voice, so you can see it hears you.
   - If one take sounds different from the others (consistency below 0.55), the device asks you to redo it.
   - If the new name sounds too much like an existing one (similarity ≥ 0.85), it warns you before saving.
3. Enrol two or three more names the same way (e.g. *Tower fan*, *Coffee machine*). It holds up to 32; past 20, similar words get mixed up more often (closed-set 93% at 10 words, 88% at 20, 80% at 50: [ENCODER.md §7.3](ENCODER.md#73-who-is-speaking-how-many-names-and-invented-words)).
4. **[A] Listen** and say one of them. The screen shows the name, its score against the threshold, the lead over the runner-up and the processing time. Saying something you never enrolled should give **Not sure**, with the closest word and which rule it failed.
5. Power-cycle the Core2: the names are still there (stored in flash, checksummed).
6. **[C] Words** lists the taught words (**[C]** next, or tap one). **[B] Open** → **Rename** (keyboard), **Teach again** (8 new takes, same ID) or **Delete** (asks first: **[C]** deletes, **[A]** keeps).

Serial commands (type `help`):

| Command | What it does |
|---|---|
| `list` | Taught words: ID, name, takes; and the decision rule |
| `name word_004 Zorblax` | Renames a taught word (the sound stays, only the label changes) |
| `delete word_004` / `clear` | Removes one word / all words |
| `threshold 0.75` / `margin 0.08` | Changes the decision rule (saved in flash) |
| `bench` | Measures front-end and encoder time (per layer) on synthetic audio, plus memory |
| `mem` | Free internal RAM and PSRAM |
| `rec <label>` | Records 1.5 s and prints the audio (used by `npm run device:record`) |
| `emb <label> [note]` | Records 1.5 s like Listen, computes the fingerprint on the Core2 and prints it with the level and timings; no audio leaves the device (used by `npm run device:mic-test`) |
| `ui <screen>` / `shot` | Shows a screen with sample data (`ui list` names them; `ui home` goes back) / prints the screen for `npm run device:screenshot` |

Every recognition also prints a JSON event, the format the home-automation app will consume:

```json
{"action":null,"target_id":"device_004","target_name":"Jabba-dabba","status":"recognized","reason":"ok","target_score":0.873,"target_margin":0.214,"best_candidate":"Jabba-dabba","ms":{"record":1500,"frontend":12.3,"encoder":98.7,"match":0.02}}
```

## 6. Measure

Phase 2's done-when list asks for **measured** numbers, not estimates. On the device:

- `bench` → front-end and encoder latency per 1 s clip (and per layer), the CPU clock, and where the activation buffers live.
- `mem` → free internal RAM (and the minimum ever), the largest free block, free PSRAM.
- The build output (`pio run -e core2`) → flash and static RAM use.

Then measure accuracy through the Core2's own microphone (about 11 minutes per person). Each prompt: press Enter, say the word.

```bash
npm run device:mic-test -- --speaker speaker1
npm run device:mic-score -- --speaker speaker1
```

1. **Teach:** 12 words (two invented names, home-device names, and the hard pair "turn on" / "turn off"), 8 takes each, with the Core2's own rules: a too-quiet take is asked again, and the take least like the others is redone.
2. **Use:** 102 prompts in random order: each taught word 6 times, mixed with 10 never-taught words 3 times each (two of them near misses: "bathroom lights", "chicken"). Nothing is recognised on screen, so the test is blind. `r` redoes the previous prompt (wrong word said, interrupted); `q` stops, and the next run carries on.
3. **Optional:** `--phase far` (2 to 3 m away), `--phase noise` (TV or music playing), `--phase guest` (someone else says your taught words).

The Core2 computes every fingerprint itself (`emb`), so only the 64 numbers, the level and the timings reach the Mac; no audio is kept. They go to `recordings/core2/speaker1/mic-test.jsonl` (git-ignored). The score uses the Core2's rule against all 12 words at once, and also shows other thresholds and fewer takes. `npm run device:record` still saves WAV clips for anyone who wants the audio.

## 7. Results

### 7.1 Measured

| Check | Result |
|---|---|
| **Exact device arithmetic vs the float model**, 38,925 held-out test clips | Same speaker, 5 recordings: accept @5% FAR **85.7% → 85.7%** (closed-set 97.4 → 97.1%). Cross-speaker: 33.7 → 33.4%. MSWC 10 names: 66.7 → 66.7%. Embedding cosine against float: mean 0.9989, min 0.9747. |
| **C++ engine vs TypeScript reference** (`npm run device:test`) | Encoder: **16 of 16 clips bit-identical** (every float of every embedding). Front end: 3 of 4 test signals identical; the chirp differs by one 0.5 dB step on 7 of 1,960 values (float32 vs float64), and the whole-chain embedding cosine is 0.9999. **43 checks, 0 failed.** |
| **Default decision rule** | Threshold **0.787**, margin 0.06, calibrated on *same-speaker dev* data. On the same-speaker *test* set (5 recordings): false accepts **4.6%** (target 5%; the global threshold from Phase 1 gave 12%), accepted 83.4%, wrong word **0.4%**. |
| **Enrolment takes** (`npm run device:takes`) | Real people (Speech Commands: 19 people, 135 words said 9+ times; one word taught at a time; 10 random orders): the right word is accepted **83.1% / 86.0% / 88.0%** with 3 / 5 / 8 takes. Untaught words are accepted 0.9% of the time in all three, and enrolment asks to redo 5.2% / 2.8% / 2.0% of takes. The app asks for 8. |
| **Model size** | 72,640 bytes of weights in flash: int8 convolution weights, int32 biases, float32 multipliers, int8 head. Activations: 2 × 32,000 bytes. |
| **Firmware build** (`pio run -e core2`; Arduino core 3.3 / ESP-IDF 5, M5Unified 0.2.29) | Flash 729,719 bytes (11.1% of the app partition), of which about 50 KB are the screen fonts. Static RAM 76,848 bytes; the screen canvas takes 150 KB of PSRAM at startup. |
| **Speed on the Core2** (`bench`: 10 runs of a synthetic 1 s clip, 240 MHz) | **227 ms per clip**, within the < 250 ms budget: front end 40.3 ms, encoder 186.7 ms (first layer 73.6 ms). Before the encoder's loops were reordered to work one output position at a time (same results bit for bit): 704.9 ms, of which 433.5 ms in the first layer. |
| **Memory on the Core2** (`mem`, idle) | Internal RAM free 181,208 bytes (lowest ever 162,912, largest block 51,188); PSRAM free 3,988,340 bytes. The two 32,000-byte activation buffers are in internal RAM. |
| **Speed on real speech** (`npm run device:mic-test`: 198 recordings through the microphone) | Median **228.1 ms** per word (front end 39.6 ms, encoder 188.3 ms), slowest 229.7 ms. |
| **Accuracy through the Core2's microphone** (`npm run device:mic-test` / `device:mic-score`; one speaker, quiet room, about 50 cm; 12 words taught with 8 takes, then 72 blind tries mixed with 30 tries of 10 untaught words; every fingerprint computed on the Core2) | The closest word was the right one **95.8%** of the time (69/72). With the default rule: recognised **65.3%** (47/72; 95% interval 54–75%), "not sure" 33.3% (24), wrong word 1.4% (1: "turn on" taken for "turn off"). Untaught words accepted: **0 of 30** (0–11%). See below. |

What the Core2 test shows (one speaker, so a first look, not a verdict):

- **The default threshold is cautious on this microphone.** No untaught word scored above 0.72 (the closest: "bathroom lights", 0.72 against "desk lamp"), yet 18 of the 24 "not sure" answers were real words scoring below 0.787. With the same tries, threshold 0.75 recognises 72.2% with no untaught word accepted, and 0.70 recognises 77.8% with 1 of 30 accepted. On the laptop and phone data, 0.787 is the point where 5% of untaught words get through, so any lower default needs more Core2 speakers first.
- **"Turn on" and "turn off" are too alike:** their fingerprints are 0.89 similar (the Core2 warns from 0.85), so 5 of their 12 tries were close calls ("not sure") and 1 went to the wrong word. Every other mix-up was a "not sure", never a wrong word.
- **Scores fell during the six minutes of tries:** the mean score of the right word went from 0.86 in the first quarter to 0.79 in the last. Loudness doesn't explain it: the last quarter was exactly as loud as the teaching (median peak −16.7 dBFS both), the first quarter louder (−13.2). The cause isn't measured; a guess is that the way of saying the words loosened with repetition, which a prototype taught in one go doesn't cover. A session on another day would show how much real use drifts.
- **Some words suffer more:** "Jabba-dabba" was recognised 1 of 6 times (median score 0.69) despite consistent takes; "coffee machine" and "television" 6 of 6.
- **Fewer takes:** 3 / 5 / 8 teaching takes recognise 58.3% / 61.1% / 65.3%. Takes the Core2 would ask to redo: 3 of 99.

### 7.2 Still to measure on the Core2

These need the device plugged in and a person speaking. **Unchecked items have not been measured**, and no number here should be read as one.

- [x] Latency per 1 s clip and memory: measured, see 7.1
- [x] Accuracy on the Core2 microphone: one speaker, quiet room, see 7.1
- [x] Real recordings: time per word on 198 recordings, see 7.1
- [ ] More speakers through the Core2 microphone (`npm run device:mic-test`), then decide a Core2 threshold
- [ ] Across the room and with a TV or music playing (`--phase far`, `--phase noise`)
- [ ] Someone else saying your words on the Core2 (`--phase guest`)
- [ ] The Jabba-dabba demo: enrol, recognise, reject an unenrolled word
- [ ] Enrolments survive a power cycle (they survived restarts and repeated reflashing; unplugged power not yet tried)

## 8. Known limits

- **Each word gets an ID** (`word_001`, `word_002`, …) that is never reused, even after a delete, so the home-automation app (Phase 5) can map IDs to devices. Words taught with the first firmware keep their `device_00N` IDs.
- **One word or short phrase per command.** Action + name ("turn on Jabba-dabba") is Phase 3 (staged) and Phase 4 (one breath).
- **Push-to-talk only;** no wake word (deliberately, to avoid false triggers).
- **Up to 32 names** in this storage format (about 9 KB in flash). 100 names would use int8 prototypes or a larger NVS partition.
- **The decision threshold** (0.787) is calibrated on same-speaker dev data from other people's laptop and phone microphones. On the Core2's microphone it is cautious: for one speaker, a third of real tries came out "not sure" while no untaught word came near it (7.1). Changing the default waits for more speakers; `threshold 0.75` over serial tries a lower one.
- **Names that differ only at the end** ("turn on" / "turn off") are often "not sure". Pick names that sound different throughout; the Core2 warns when a new name is this close to a taught one.
