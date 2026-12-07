// tiny-voice on the M5Stack Core2 (original ESP32): teach it any word by voice, then recognise it.
// Everything runs on the device: no network, no retraining, no reflashing to add a word.
//
//   [A] Listen   press, then say a taught word within 1.5 s
//   [B] Teach    type a name on the touchscreen, then say the word 8 times (up to 32 words)
//   [C] Words    step through taught words ([C] next, or tap one); [B] opens it:
//                rename, teach again, or delete (after a confirm)
//
// Each word gets a stable ID (word_001, word_002, ...; never reused) that the
// home-automation app will act on. The name is only what the screen shows: the
// device learns the sound you say, whatever you call it.
//
// The screens are in ui.cpp. Serial (115200 baud), one command per line; `help`
// lists them. Every recognition is also printed as a JSON event, the format the
// home-automation app will consume (docs/ARCHITECTURE.md §3).
//
// The engine (lib/tiny_voice) is the same C++ that `npm run device:test` checks
// bit for bit against the TypeScript reference.
#include <M5Unified.h>
#include <Preferences.h>
#include <esp_heap_caps.h>

#include "tiny_voice.h"
#include "ui.h"

// ---------------------------------------------------------------------------
// Settings

static constexpr int kRecordSamples = 24000;  // 1.5 s at 16 kHz: room to start talking a little late
// More takes give a steadier fingerprint. Measured on real speakers with this engine (npm run device:takes):
// 3 / 5 / 8 takes accept the right word 83.1% / 86.0% / 88.0% of the time, false accepts unchanged (0.9%).
static constexpr int kEnrolTakes = 8;
// A take whose similarity to the other takes is below this gets re-recorded
// (a cough, a different word, starting too late). Start value; tune with real use.
static constexpr float kMinTakeConsistency = 0.55f;
// Warn when a new name's prototype is this close to an existing one: it will often be "ambiguous".
static constexpr float kConfusableSimilarity = 0.85f;
static_assert(ui::kMaxNameChars < tv::kMaxNameLength, "names must fit the vocabulary entry");

// ---------------------------------------------------------------------------
// State

static int16_t* recording = nullptr;  // kRecordSamples, PSRAM
static tv::EncoderScratch* scratch = nullptr;
static uint8_t features[tv::kFeatureSize];
static tv::Vocabulary vocab;
static Preferences prefs;
static float threshold = tv::kDefaultThreshold;
static float minMargin = tv::kDefaultMargin;

struct Timing {
  uint32_t recordMs, frontendUs, encoderUs, matchUs;
};

// ---------------------------------------------------------------------------
// Screens (drawn by ui.cpp)

/** The taught words, for the screens that list them. */
static int vocabWords(ui::Word* out) {
  for (int i = 0; i < vocab.size(); i++) out[i] = {vocab.at(i).name, (int)vocab.at(i).takes};
  return vocab.size();
}

static void homeScreen() {
  ui::Word words[tv::kMaxEntries];
  ui::home(words, vocabWords(words));
}

// ---------------------------------------------------------------------------
// Storage (NVS flash): the vocabulary blob (IDs, names, prototypes), the ID counter, the decision rule

static void saveVocabulary() {
  static uint8_t blob[tv::Vocabulary::serializedSize(tv::kMaxEntries)];
  const size_t n = vocab.serialize(blob, sizeof(blob));
  prefs.putBytes("vocab", blob, n);
}

// IDs are word_001, word_002, ...: the counter lives in flash, so a deleted word's ID is never
// handed to a new word (the home-automation app may still have it mapped to a device).
static void nextWordId(char* id) {
  int n = max(1, (int)prefs.getUInt("nextWord", 1));
  do snprintf(id, tv::kMaxIdLength, "word_%03d", n++);
  while (vocab.find(id) >= 0);
}
static void wordIdUsed(const char* id) {
  if (strncmp(id, "word_", 5) == 0) prefs.putUInt("nextWord", max((int)prefs.getUInt("nextWord", 1), atoi(id + 5) + 1));
}

/** Why `name` can't be used (another word already has it, ignoring case), or nullptr. */
static const char* nameProblem(const char* name, const char* selfId) {
  for (int i = 0; i < vocab.size(); i++)
    if (strcasecmp(vocab.at(i).name, name) == 0 && (!selfId || strcmp(vocab.at(i).id, selfId) != 0)) return "already taught";
  return nullptr;
}

static void renameWord(int index, const char* name) {
  const tv::Entry e = vocab.at(index);  // a copy: put() writes over the entry
  vocab.put(e.id, name, e.prototype, e.takes);
  saveVocabulary();
  Serial.printf("Renamed %s (%s) to %s\n", e.name, e.id, name);
}

static void loadState() {
  prefs.begin("tinyvoice", false);
  const size_t n = prefs.getBytesLength("vocab");
  if (n > 0) {
    static uint8_t blob[tv::Vocabulary::serializedSize(tv::kMaxEntries)];
    if (n <= sizeof(blob) && prefs.getBytes("vocab", blob, n) == n && vocab.deserialize(blob, n)) {
      Serial.printf("Loaded %d enrolled names from flash\n", vocab.size());
    } else {
      Serial.println("Stored vocabulary is invalid or from another model: starting empty");
    }
  }
  // Slot labels from the first firmware are gone: taught words keep their own names and IDs.
  for (int i = 0; i < 8; i++) {
    char key[8];
    snprintf(key, sizeof(key), "slot%d", i);
    if (prefs.isKey(key)) prefs.remove(key);
  }
  threshold = prefs.getFloat("threshold", tv::kDefaultThreshold);
  minMargin = prefs.getFloat("margin", tv::kDefaultMargin);
}

// ---------------------------------------------------------------------------
// Audio -> embedding

// Peak level of what the microphone has written so far, over the last 50 ms (lagging 100 ms behind
// the clock, so it reads samples the recorder has already stored).
static float recentPeak(uint32_t elapsedMs) {
  const int perMs = tv::kSampleRate / 1000;
  const int end = constrain((int)elapsedMs - 100, 0, kRecordSamples / perMs) * perMs;
  int peak = 0;
  for (int i = max(0, end - 50 * perMs); i < end; i++) peak = max(peak, abs((int)recording[i]));
  return peak / 32768.0f;
}

// Records kRecordSamples; the screen (ui::listening, drawn before) shows progress and level meanwhile.
static bool recordClip(Timing* t) {
  memset(recording, 0, kRecordSamples * sizeof(int16_t));  // so the level never shows the previous clip
  const uint32_t start = millis();
  if (!M5.Mic.record(recording, kRecordSamples, tv::kSampleRate)) return false;
  constexpr float kClipMs = kRecordSamples * 1000.0f / tv::kSampleRate;
  uint32_t drawn = 0;
  while (M5.Mic.isRecording()) {
    const uint32_t elapsed = millis() - start;
    if (elapsed - drawn >= 40) {
      drawn = elapsed;
      ui::listeningProgress(elapsed / kClipMs, recentPeak(elapsed));
    }
    M5.delay(1);
  }
  t->recordMs = millis() - start;
  return true;
}

static uint32_t microsNow() { return micros(); }

// The loudest 1 s of the recording -> features -> embedding.
static void embedRecording(float* embedding, Timing* t, tv::EncoderTiming* layers = nullptr) {
  const size_t start = tv::loudestWindowStart(recording, kRecordSamples);
  uint32_t t0 = micros();
  tv::logMelU8(recording + start, tv::kClipSamples, features);
  t->frontendUs = micros() - t0;
  t0 = micros();
  tv::embedTimed(features, embedding, scratch, layers, layers ? microsNow : nullptr);
  t->encoderUs = micros() - t0;
}

static float peakLevel() {
  int peak = 0;
  for (int i = 0; i < kRecordSamples; i++) peak = max(peak, abs((int)recording[i]));
  return peak / 32768.0f;
}

// ---------------------------------------------------------------------------
// Listen

static void printEvent(const tv::Decision& d, const Timing& t) {
  const bool ok = d.recognized;
  const tv::Entry* e = d.index >= 0 ? &vocab.at(d.index) : nullptr;
  Serial.printf(
      "{\"action\":null,\"target_id\":%s%s%s,\"target_name\":%s%s%s,\"status\":\"%s\",\"reason\":\"%s\",\"target_score\":%.3f,\"target_margin\":%.3f,"
      "\"best_candidate\":\"%s\",\"ms\":{\"record\":%u,\"frontend\":%.1f,\"encoder\":%.1f,\"match\":%.2f}}\n",
      ok ? "\"" : "", ok ? e->id : "null", ok ? "\"" : "", ok ? "\"" : "", ok ? e->name : "null", ok ? "\"" : "", ok ? "recognized" : "rejected",
      tv::reasonName(d.reason), d.score, d.margin, e ? e->name : "", (unsigned)t.recordMs, t.frontendUs / 1000.0f, t.encoderUs / 1000.0f, t.matchUs / 1000.0f);
}

static void listen() {
  if (vocab.size() == 0) {
    ui::noWords();
    M5.delay(1500);
    homeScreen();
    return;
  }
  ui::listening("Listening", "Say one of your words");
  Timing t{};
  if (!recordClip(&t)) return homeScreen();
  ui::thinking();
  float embedding[tv::kEmbeddingDim];
  embedRecording(embedding, &t);
  const uint32_t t0 = micros();
  float scores[tv::kMaxEntries];
  const tv::Decision d = vocab.match(embedding, threshold, minMargin, scores);
  t.matchUs = micros() - t0;
  printEvent(d, t);

  const float ms = (t.frontendUs + t.encoderUs + t.matchUs) / 1000.0f;
  if (d.recognized) {
    ui::recognized(vocab.at(d.index).name, d.score, threshold, vocab.size() > 1 ? d.margin : -1, ms);
  } else {
    ui::notSure(d.reason == tv::Reason::kAmbiguous, d.index >= 0 ? vocab.at(d.index).name : nullptr, d.score, threshold, d.margin, minMargin, ms);
  }
}

// ---------------------------------------------------------------------------
// Enrol

static bool waitForButton(bool* cancelled) {
  // A = go, C = cancel (B is busy as "confirm" elsewhere).
  while (true) {
    M5.update();
    if (M5.BtnA.wasPressed()) return true;
    if (M5.BtnC.wasPressed()) {
      *cancelled = true;
      return false;
    }
    M5.delay(10);
  }
}

// Records the takes for word `id` called `name` (new, or taught again), then saves it.
// Ends on the Saved screen, or the home screen if cancelled.
static void teach(const char* id, const char* name) {
  static float takes[kEnrolTakes * tv::kEmbeddingDim];
  bool cancelled = false;
  // 2. Record the takes; 3. re-record any take that doesn't match the others.
  for (int k = 0; k < kEnrolTakes;) {
    ui::takePrompt(name, k, kEnrolTakes);
    if (!waitForButton(&cancelled)) break;
    char title[48];
    snprintf(title, sizeof(title), "Say \"%s\"", name);
    char line[48];
    snprintf(line, sizeof(line), "Take %d of %d", k + 1, kEnrolTakes);
    ui::listening(title, line);
    Timing t{};
    if (!recordClip(&t)) continue;
    if (peakLevel() < 0.01f) {
      ui::tooQuiet();
      if (!waitForButton(&cancelled)) break;
      continue;
    }
    embedRecording(takes + k * tv::kEmbeddingDim, &t);
    k++;
    if (k == kEnrolTakes) {
      float consistency[kEnrolTakes];
      tv::takeConsistency(takes, kEnrolTakes, consistency);
      int worst = 0;
      for (int i = 1; i < kEnrolTakes; i++)
        if (consistency[i] < consistency[worst]) worst = i;
      Serial.printf("Enrol %s: take consistency", name);
      for (int i = 0; i < kEnrolTakes; i++) Serial.printf(" %.2f", consistency[i]);
      Serial.println();
      if (consistency[worst] < kMinTakeConsistency) {
        ui::redoTake(worst + 1, consistency[worst]);
        if (!waitForButton(&cancelled)) break;
        // Move the last take into the bad one's place and record a new last take.
        memcpy(takes + worst * tv::kEmbeddingDim, takes + (kEnrolTakes - 1) * tv::kEmbeddingDim, sizeof(float) * tv::kEmbeddingDim);
        k = kEnrolTakes - 1;
      }
    }
  }
  if (cancelled) return homeScreen();

  // 4. Warn about a confusable name, then save.
  float prototype[tv::kEmbeddingDim];
  tv::buildPrototype(takes, kEnrolTakes, prototype);
  float similarity = 0;
  const int close = vocab.closest(prototype, &similarity, id);
  if (close >= 0 && similarity >= kConfusableSimilarity) {
    ui::similarName(vocab.at(close).name, similarity);
    if (!waitForButton(&cancelled)) return homeScreen();
  }
  if (vocab.put(id, name, prototype, kEnrolTakes) < 0) {
    ui::vocabularyFull();
    M5.delay(1500);
    return homeScreen();
  }
  saveVocabulary();
  wordIdUsed(id);
  Serial.printf("Enrolled %s as %s (%d names)\n", name, id, vocab.size());
  ui::saved(name, vocab.size());
}

// [B] Teach: type a name, then record it.
static void teachNew() {
  if (vocab.size() >= tv::kMaxEntries) {
    ui::vocabularyFull();
    M5.delay(2000);
    return homeScreen();
  }
  char name[ui::kMaxNameChars + 1] = "";
  if (!ui::editText("Name the new word", name, sizeof(name), [](const char* s) { return nameProblem(s, nullptr); })) return homeScreen();
  char id[tv::kMaxIdLength];
  nextWordId(id);
  teach(id, name);
}

// ---------------------------------------------------------------------------
// Manage

// A button (0, 1, 2 for A, B, C) or a tap on the screen above the button labels (button -1, at x, y).
struct Input {
  int button;
  int x, y;
};
static Input nextInput() {
  while (true) {
    M5.update();
    if (M5.BtnA.wasPressed()) return {0, 0, 0};
    if (M5.BtnB.wasPressed()) return {1, 0, 0};
    if (M5.BtnC.wasPressed()) return {2, 0, 0};
    if (M5.Touch.getCount() > 0) {
      const auto& t = M5.Touch.getDetail(0);
      if (t.wasPressed() && t.y < ui::kContentBottom) return {-1, t.x, t.y};
    }
    M5.delay(10);
  }
}

static int nextButton() {
  Input in;
  while ((in = nextInput()).button < 0) {
  }
  return in.button;
}

enum class WordAction { kBack, kRename, kTeachAgain, kDelete };

// Rename / Teach again / Delete for word `index`: [C] next, [B] choose, or tap one; [A] back.
static WordAction wordMenu(int index) {
  int selected = 0;
  while (true) {
    const tv::Entry& e = vocab.at(index);
    ui::wordActions(e.name, e.id, e.takes, selected);
    const Input in = nextInput();
    if (in.button == 0) return WordAction::kBack;
    if (in.button == 2) selected = (selected + 1) % 3;
    if (in.button == 2 || (in.button < 0 && ui::actionsHit(in.x, in.y) < 0)) continue;
    if (in.button < 0) selected = ui::actionsHit(in.x, in.y);
    return selected == 0 ? WordAction::kRename : selected == 1 ? WordAction::kTeachAgain : WordAction::kDelete;
  }
}

// [C] Words: the list ([C] next, or tap one; [B] open; [A] home).
static void manage() {
  if (vocab.size() == 0) {
    ui::noWords();
    M5.delay(1500);
    return homeScreen();
  }
  int i = 0;
  while (true) {
    ui::Word words[tv::kMaxEntries];
    const int count = vocabWords(words);
    ui::words(words, count, i);
    const Input in = nextInput();
    if (in.button == 0) return homeScreen();
    if (in.button == 2) {
      i = (i + 1) % count;
      continue;
    }
    if (in.button < 0) {
      const int hit = ui::wordsHit(count, i, in.x, in.y);
      if (hit < 0) continue;
      i = hit;  // a tap selects and opens
    }
    switch (wordMenu(i)) {
      case WordAction::kBack:
        break;
      case WordAction::kRename: {
        char name[ui::kMaxNameChars + 1];
        strlcpy(name, vocab.at(i).name, sizeof(name));
        char id[tv::kMaxIdLength];
        strlcpy(id, vocab.at(i).id, sizeof(id));
        if (ui::editText("Type the new name", name, sizeof(name), [&](const char* s) { return nameProblem(s, id); }) && strcmp(name, vocab.at(i).name) != 0)
          renameWord(i, name);
        break;
      }
      case WordAction::kTeachAgain: {
        char name[tv::kMaxNameLength], id[tv::kMaxIdLength];  // copies: teach() replaces the entry
        strlcpy(name, vocab.at(i).name, sizeof(name));
        strlcpy(id, vocab.at(i).id, sizeof(id));
        return teach(id, name);
      }
      case WordAction::kDelete: {
        // Asks first; the confirm is on C, so pressing B twice can't delete by accident.
        ui::confirmDelete(vocab.at(i).name);
        int answer;
        while ((answer = nextButton()) == 1) {
        }
        if (answer == 0) break;
        Serial.printf("Deleted %s (%s)\n", vocab.at(i).name, vocab.at(i).id);
        vocab.remove(vocab.at(i).id);
        saveVocabulary();
        if (vocab.size() == 0) return homeScreen();
        i %= vocab.size();
        break;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Serial commands

static void printMemory() {
  Serial.printf("memory: internal free %u B (min ever %u B, largest block %u B), PSRAM free %u B\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL), (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL),
                (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
}

static void bench() {
  // Synthetic audio (deterministic noise + tone), so the numbers don't depend on the room.
  uint32_t seed = 1;
  for (int i = 0; i < kRecordSamples; i++) {
    seed = seed * 1664525u + 1013904223u;
    recording[i] = (int16_t)(((int32_t)(seed >> 16) - 32768) / 16 + 4000 * sinf(i * 0.25f));
  }
  Timing t{};
  tv::EncoderTiming layers{};
  float embedding[tv::kEmbeddingDim];
  embedRecording(embedding, &t, &layers);  // warm-up
  const int reps = 10;
  uint32_t fe = 0, en = 0;
  for (int r = 0; r < reps; r++) {
    embedRecording(embedding, &t, &layers);
    fe += t.frontendUs;
    en += t.encoderUs;
  }
  Serial.printf("bench (%d runs, CPU %u MHz): front end %.1f ms, encoder %.1f ms, total %.1f ms per 1 s clip\n", reps, (unsigned)getCpuFrequencyMhz(), fe / 1000.0f / reps,
                en / 1000.0f / reps, (fe + en) / 1000.0f / reps);
  Serial.print("  per layer (ms):");
  for (int i = 0; i < tv::kLayerCount; i++) Serial.printf(" %.1f", layers.layerMicros[i] / 1000.0f);
  Serial.printf(" | head %.2f\n", layers.headMicros / 1000.0f);
  Serial.printf("  model %s: %d weight bytes in flash, activation buffers %u B in %s\n", tv::kModelName, tv::kModelWeightBytes, (unsigned)sizeof(tv::EncoderScratch),
                esp_ptr_internal(scratch) ? "internal RAM" : "PSRAM");
  printMemory();
}

// `rec`: record 1.5 s now and print the chosen 1 s window as base64 PCM (for collecting a Core2 test set).
static void recordToSerial(const char* label) {
  static const char* b64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  char title[48];
  snprintf(title, sizeof(title), "Say \"%s\"", label);
  ui::listening(title, "Recording for the test set");
  Timing t{};
  if (!recordClip(&t)) return;
  const size_t start = tv::loudestWindowStart(recording, kRecordSamples);
  const uint8_t* bytes = (const uint8_t*)(recording + start);
  const size_t n = tv::kClipSamples * 2;
  Serial.printf("AUDIO %s %u ", label, (unsigned)tv::kSampleRate);
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = (bytes[i] << 16) | ((i + 1 < n ? bytes[i + 1] : 0) << 8) | (i + 2 < n ? bytes[i + 2] : 0);
    Serial.write(b64[(v >> 18) & 63]);
    Serial.write(b64[(v >> 12) & 63]);
    Serial.write(i + 1 < n ? b64[(v >> 6) & 63] : '=');
    Serial.write(i + 2 < n ? b64[v & 63] : '=');
  }
  Serial.println();
  homeScreen();
}

// `emb <label> [note]`: record 1.5 s exactly as Listen does, compute the fingerprint here on the Core2
// and print it with the peak level and this clip's timings. No audio leaves the device.
// npm run device:mic-test collects these to measure accuracy through the Core2's own microphone.
static void embedToSerial(const String& arg) {
  const int space = arg.indexOf(' ');
  const String label = space < 0 ? arg : arg.substring(0, space);
  const String note = space < 0 ? String("Microphone test") : arg.substring(space + 1);
  String shown = label;
  shown.replace('_', ' ');
  char title[48];
  snprintf(title, sizeof(title), "Say \"%s\"", shown.c_str());
  ui::listening(title, note.c_str());
  Timing t{};
  if (!recordClip(&t)) {
    Serial.println("EMB error: the microphone did not start");
    return homeScreen();
  }
  ui::thinking();
  float embedding[tv::kEmbeddingDim];
  embedRecording(embedding, &t);
  Serial.printf("EMB %s %.4f %.2f %.2f ", label.c_str(), peakLevel(), t.frontendUs / 1000.0f, t.encoderUs / 1000.0f);
  for (int i = 0; i < tv::kEmbeddingDim; i++) Serial.printf(i ? ",%.6f" : "%.6f", embedding[i]);
  Serial.println();
  homeScreen();
}

static void handleCommand(String line) {
  line.trim();
  if (!line.length()) return;
  const int space = line.indexOf(' ');
  const String cmd = space < 0 ? line : line.substring(0, space);
  const String arg = space < 0 ? String() : line.substring(space + 1);
  if (cmd == "help") {
    Serial.println("commands: list | name <id> <new name> | delete <id> | clear | threshold <x> | margin <x> | bench | mem | rec <label> | emb <label> [note] | shot | ui <screen>");
  } else if (cmd == "shot") {
    ui::screenshot(Serial);
  } else if (cmd == "ui") {
    if (!arg.length() || arg == "home") {
      homeScreen();
      Serial.println("showing home");
    } else if (ui::preview(arg.c_str())) {
      Serial.printf("showing %s (sample data; press any button to go on)\n", arg.c_str());
    } else {
      Serial.printf("screens: home %s\n", ui::kPreviewNames);
    }
  } else if (cmd == "list") {
    for (int i = 0; i < vocab.size(); i++) Serial.printf("  %s  %-24s %u takes\n", vocab.at(i).id, vocab.at(i).name, vocab.at(i).takes);
    Serial.printf("%d names; threshold %.3f, margin %.3f\n", vocab.size(), threshold, minMargin);
  } else if (cmd == "name") {
    // Renames a taught word: the sound stays, only the name on screen changes.
    const int sp = arg.indexOf(' ');
    String name = sp < 0 ? String() : arg.substring(sp + 1);
    name.trim();
    const int i = sp < 0 ? -1 : vocab.find(arg.substring(0, sp).c_str());
    if (i < 0 || !name.length()) return (void)Serial.println("usage: name <id> <new name>   (ids: list)");
    if ((int)name.length() > ui::kMaxNameChars) return (void)Serial.printf("names are at most %d characters\n", ui::kMaxNameChars);
    if (const char* problem = nameProblem(name.c_str(), vocab.at(i).id)) return (void)Serial.printf("can't: %s\n", problem);
    renameWord(i, name.c_str());
    homeScreen();
  } else if (cmd == "delete") {
    Serial.println(vocab.remove(arg.c_str()) ? "deleted" : "no such id");
    saveVocabulary();
    homeScreen();
  } else if (cmd == "clear") {
    vocab.clear();
    saveVocabulary();
    Serial.println("vocabulary cleared");
    homeScreen();
  } else if (cmd == "threshold" || cmd == "margin") {
    const float v = arg.toFloat();
    if (cmd == "threshold") threshold = v; else minMargin = v;
    prefs.putFloat(cmd.c_str(), v);
    Serial.printf("threshold %.3f, margin %.3f\n", threshold, minMargin);
  } else if (cmd == "bench") {
    bench();
  } else if (cmd == "mem") {
    printMemory();
  } else if (cmd == "rec") {
    recordToSerial(arg.length() ? arg.c_str() : "clip");
  } else if (cmd == "emb") {
    embedToSerial(arg.length() ? arg : String("clip"));
  } else {
    Serial.println("unknown command; try: help");
  }
}

// ---------------------------------------------------------------------------

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  ui::begin();
  Serial.begin(115200);
  // On the Core2 the speaker and microphone share a pin: only one can run.
  M5.Speaker.end();
  M5.Mic.begin();

  recording = (int16_t*)heap_caps_malloc(kRecordSamples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  scratch = (tv::EncoderScratch*)heap_caps_malloc(sizeof(tv::EncoderScratch), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!scratch) scratch = (tv::EncoderScratch*)heap_caps_malloc(sizeof(tv::EncoderScratch), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!recording || !scratch) {
    ui::outOfMemory();
    while (true) M5.delay(1000);
  }
  loadState();
  Serial.printf("\ntiny-voice %s: %d names enrolled, threshold %.3f, margin %.3f. Type `help`.\n", tv::kModelName, vocab.size(), threshold, minMargin);
  printMemory();
  homeScreen();
}

void loop() {
  M5.update();
  if (M5.BtnA.wasPressed()) listen();
  else if (M5.BtnB.wasPressed()) teachNew();
  else if (M5.BtnC.wasPressed()) manage();
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));
  M5.delay(10);
}
