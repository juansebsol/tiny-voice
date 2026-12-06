// tiny-voice on the M5Stack Core2 (original ESP32): enrol new names by voice, then recognise them.
// Everything runs on the device: no network, no retraining, no reflashing to add a word.
//
//   [A] Listen   hold still, press, say an enrolled name within 1.5 s
//   [B] Enrol    pick a name slot ([C] next, [B] confirm), then say it 8 times
//   [C] Manage   step through enrolled names; [B] deletes the one shown
//
// Serial (115200 baud), one command per line; `help` lists them. Every
// recognition is also printed as a JSON event, the format the home-automation
// app will consume (docs/ARCHITECTURE.md §3).
//
// The engine (lib/tiny_voice) is the same C++ that `npm run device:test` checks
// bit for bit against the TypeScript reference.
#include <M5Unified.h>
#include <Preferences.h>
#include <esp_heap_caps.h>

#include "tiny_voice.h"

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

struct Slot {
  const char* id;     // stable device ID the application acts on
  char name[tv::kMaxNameLength];
};
// Until the home-automation integration (Phase 5), names come from fixed slots.
// Rename a slot over serial: `name 4 Zorblax`.
static Slot slots[] = {
    {"device_001", "Bedroom lights"}, {"device_002", "Tower fan"}, {"device_003", "Coffee machine"}, {"device_004", "Jabba-dabba"},
    {"device_005", "Desk lamp"},      {"device_006", "Kitchen"},   {"device_007", "Heater"},         {"device_008", "Television"},
};
static constexpr int kSlotCount = sizeof(slots) / sizeof(slots[0]);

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
// Screen helpers

static void screen(const char* title, const char* line1 = "", const char* line2 = "", uint16_t bg = TFT_NAVY, const char* buttons = "Listen     Enrol     Manage") {
  M5.Display.startWrite();
  M5.Display.fillScreen(bg);
  M5.Display.setTextColor(TFT_WHITE, bg);
  M5.Display.setTextDatum(top_center);
  M5.Display.setTextSize(3);
  M5.Display.drawString(title, 160, 40);
  M5.Display.setTextSize(2);
  M5.Display.drawString(line1, 160, 110);
  M5.Display.drawString(line2, 160, 140);
  M5.Display.setTextDatum(bottom_center);
  M5.Display.drawString(buttons, 160, 236);
  M5.Display.endWrite();
}

static void homeScreen() {
  char line[64];
  snprintf(line, sizeof(line), "%d name%s enrolled", vocab.size(), vocab.size() == 1 ? "" : "s");
  char names[64] = "";
  for (int i = 0; i < vocab.size() && i < 3; i++) {
    if (i) strlcat(names, ", ", sizeof(names));
    strlcat(names, vocab.at(i).name, sizeof(names));
  }
  if (vocab.size() > 3) strlcat(names, ", ...", sizeof(names));
  screen("tiny-voice", line, names);
}

// ---------------------------------------------------------------------------
// Storage (NVS flash): the vocabulary blob plus slot names

static void saveVocabulary() {
  static uint8_t blob[tv::Vocabulary::serializedSize(tv::kMaxEntries)];
  const size_t n = vocab.serialize(blob, sizeof(blob));
  prefs.putBytes("vocab", blob, n);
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
  for (int i = 0; i < kSlotCount; i++) {
    char key[8];
    snprintf(key, sizeof(key), "slot%d", i);
    String name = prefs.getString(key, "");
    if (name.length()) strlcpy(slots[i].name, name.c_str(), sizeof(slots[i].name));
  }
  threshold = prefs.getFloat("threshold", tv::kDefaultThreshold);
  minMargin = prefs.getFloat("margin", tv::kDefaultMargin);
}

// ---------------------------------------------------------------------------
// Audio -> embedding

static bool recordClip(Timing* t) {
  const uint32_t start = millis();
  if (!M5.Mic.record(recording, kRecordSamples, tv::kSampleRate)) return false;
  while (M5.Mic.isRecording()) M5.delay(1);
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
    screen("No names yet", "Press Enrol first", "", TFT_DARKGREY);
    M5.delay(1500);
    homeScreen();
    return;
  }
  screen("Listening...", "Say a name", "", TFT_DARKGREEN, "");
  Timing t{};
  if (!recordClip(&t)) return;
  screen("Thinking...", "", "", TFT_DARKGREEN, "");
  float embedding[tv::kEmbeddingDim];
  embedRecording(embedding, &t);
  const uint32_t t0 = micros();
  float scores[tv::kMaxEntries];
  const tv::Decision d = vocab.match(embedding, threshold, minMargin, scores);
  t.matchUs = micros() - t0;
  printEvent(d, t);

  char detail[48];
  snprintf(detail, sizeof(detail), "score %.2f  margin %.2f", d.score, d.margin);
  char timing[48];
  snprintf(timing, sizeof(timing), "%.0f ms on device", (t.frontendUs + t.encoderUs + t.matchUs) / 1000.0f);
  if (d.recognized) {
    screen(vocab.at(d.index).name, detail, timing, TFT_BLUE);
  } else {
    const char* why = d.reason == tv::Reason::kAmbiguous ? "Two names sound alike" : "Not an enrolled name?";
    char best[48];
    snprintf(best, sizeof(best), "closest: %s (%.2f)", d.index >= 0 ? vocab.at(d.index).name : "-", d.score);
    screen("Not sure", why, best, TFT_MAROON);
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

static void enrol() {
  // 1. Choose a slot.
  int slot = 0;
  while (true) {
    char line[48];
    const bool exists = vocab.find(slots[slot].id) >= 0;
    snprintf(line, sizeof(line), "%s%s", slots[slot].name, exists ? " (re-enrol)" : "");
    screen("Enrol which name?", line, slots[slot].id, TFT_PURPLE, "Back      Choose      Next");
    while (true) {
      M5.update();
      if (M5.BtnA.wasPressed()) return homeScreen();
      if (M5.BtnC.wasPressed()) {
        slot = (slot + 1) % kSlotCount;
        break;
      }
      if (M5.BtnB.wasPressed()) goto record;
      M5.delay(10);
    }
  }
record:
  const char* name = slots[slot].name;
  static float takes[kEnrolTakes * tv::kEmbeddingDim];
  bool cancelled = false;
  // 2. Record the takes; 3. re-record any take that doesn't match the others.
  for (int k = 0; k < kEnrolTakes;) {
    char title[48];
    snprintf(title, sizeof(title), "Say \"%s\"", name);
    char line[48];
    snprintf(line, sizeof(line), "Take %d of %d", k + 1, kEnrolTakes);
    screen(title, line, "press A, then speak", TFT_PURPLE, "Record               Cancel");
    if (!waitForButton(&cancelled)) break;
    screen("Listening...", title, line, TFT_DARKGREEN, "");
    Timing t{};
    if (!recordClip(&t)) continue;
    if (peakLevel() < 0.01f) {
      screen("Too quiet", "Speak a little louder", "press A to retry", TFT_MAROON, "Retry               Cancel");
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
        char why[48];
        snprintf(why, sizeof(why), "Take %d sounded different (%.2f)", worst + 1, consistency[worst]);
        screen("One more time", why, "press A to redo it", TFT_MAROON, "Redo               Cancel");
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
  const int close = vocab.closest(prototype, &similarity, slots[slot].id);
  if (close >= 0 && similarity >= kConfusableSimilarity) {
    char line[48];
    snprintf(line, sizeof(line), "Sounds like \"%s\" (%.2f)", vocab.at(close).name, similarity);
    screen("Similar name", line, "A: save anyway  C: cancel", TFT_ORANGE, "Save               Cancel");
    if (!waitForButton(&cancelled)) return homeScreen();
  }
  if (vocab.put(slots[slot].id, name, prototype, kEnrolTakes) < 0) {
    screen("Vocabulary full", "Delete a name first", "", TFT_MAROON);
    M5.delay(1500);
    return homeScreen();
  }
  saveVocabulary();
  Serial.printf("Enrolled %s as %s (%d names)\n", name, slots[slot].id, vocab.size());
  screen("Saved", name, "Try it: press Listen", TFT_DARKGREEN);
}

// ---------------------------------------------------------------------------
// Manage

static void manage() {
  if (vocab.size() == 0) return homeScreen();
  int i = 0;
  while (true) {
    char line[48];
    snprintf(line, sizeof(line), "%d/%d  %s", i + 1, vocab.size(), vocab.at(i).id);
    screen(vocab.at(i).name, line, "", TFT_DARKCYAN, "Back      Delete      Next");
    while (true) {
      M5.update();
      if (M5.BtnA.wasPressed()) return homeScreen();
      if (M5.BtnC.wasPressed()) {
        i = (i + 1) % vocab.size();
        break;
      }
      if (M5.BtnB.wasPressed()) {
        Serial.printf("Deleted %s (%s)\n", vocab.at(i).name, vocab.at(i).id);
        vocab.remove(vocab.at(i).id);
        saveVocabulary();
        if (vocab.size() == 0) return homeScreen();
        i %= vocab.size();
        break;
      }
      M5.delay(10);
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
  screen("Recording", label, "speak now", TFT_DARKGREEN, "");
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

static void handleCommand(String line) {
  line.trim();
  if (!line.length()) return;
  const int space = line.indexOf(' ');
  const String cmd = space < 0 ? line : line.substring(0, space);
  const String arg = space < 0 ? String() : line.substring(space + 1);
  if (cmd == "help") {
    Serial.println("commands: list | slots | name <1-8> <text> | delete <device_id> | threshold <x> | margin <x> | bench | mem | rec <label> | clear");
  } else if (cmd == "list") {
    for (int i = 0; i < vocab.size(); i++) Serial.printf("  %s  %-24s %u takes\n", vocab.at(i).id, vocab.at(i).name, vocab.at(i).takes);
    Serial.printf("%d names; threshold %.3f, margin %.3f\n", vocab.size(), threshold, minMargin);
  } else if (cmd == "slots") {
    for (int i = 0; i < kSlotCount; i++) Serial.printf("  %d  %s  %s\n", i + 1, slots[i].id, slots[i].name);
  } else if (cmd == "name") {
    const int sp = arg.indexOf(' ');
    const int i = arg.substring(0, sp).toInt() - 1;
    if (sp < 0 || i < 0 || i >= kSlotCount) return (void)Serial.println("usage: name <1-8> <text>");
    strlcpy(slots[i].name, arg.substring(sp + 1).c_str(), sizeof(slots[i].name));
    char key[8];
    snprintf(key, sizeof(key), "slot%d", i);
    prefs.putString(key, slots[i].name);
    Serial.printf("slot %d is now \"%s\" (enrol it to use the new name)\n", i + 1, slots[i].name);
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
  } else {
    Serial.println("unknown command; try: help");
  }
}

// ---------------------------------------------------------------------------

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  // On the Core2 the speaker and microphone share a pin: only one can run.
  M5.Speaker.end();
  M5.Mic.begin();

  recording = (int16_t*)heap_caps_malloc(kRecordSamples * sizeof(int16_t), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  scratch = (tv::EncoderScratch*)heap_caps_malloc(sizeof(tv::EncoderScratch), MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!scratch) scratch = (tv::EncoderScratch*)heap_caps_malloc(sizeof(tv::EncoderScratch), MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!recording || !scratch) {
    screen("Out of memory", "", "", TFT_RED, "");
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
  else if (M5.BtnB.wasPressed()) enrol();
  else if (M5.BtnC.wasPressed()) manage();
  if (Serial.available()) handleCommand(Serial.readStringUntil('\n'));
  M5.delay(10);
}
