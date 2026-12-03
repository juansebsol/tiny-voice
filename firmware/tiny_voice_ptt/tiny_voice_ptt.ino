// tiny-voice: push-to-talk reference sketch for the M5Stack Core2 (original ESP32).
//
// Press button A (the left touch button under the screen) and say a command
// within 2 seconds. The prediction appears on screen and on the serial
// monitor (115200 baud), with timing and memory numbers for benchmarking.
//
// Needs the M5Unified library and the Arduino library you export from your
// own Edge Impulse project (docs/TRAINING.md §15–16). It does not compile
// until that library is installed and the #include below matches its header.

#include <M5Unified.h>
#include <tiny_voice_inferencing.h>  // ← rename to the *_inferencing.h file in your exported library's src/ folder

// Only act on a command when the model is at least this sure. Tune it with
// real recordings (§17): higher means fewer accidental actions but more
// ignored commands.
static constexpr float CONFIDENCE_THRESHOLD = 0.80f;

// One window of audio: EI_CLASSIFIER_RAW_SAMPLE_COUNT = 2 s × 16 kHz = 32,000 int16 samples = 64 KB.
static int16_t *audio = nullptr;

// The classifier pulls audio through this callback, a slice at a time. Converting
// int16 to float on the fly means we never hold a second 128 KB float copy.
static int get_audio(size_t offset, size_t length, float *out) {
  numpy::int16_to_float(audio + offset, out, length);
  return 0;
}

static void show(const char *title, const char *detail, uint16_t background) {
  M5.Display.fillScreen(background);
  M5.Display.setTextColor(TFT_WHITE, background);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextSize(3);
  M5.Display.drawString(title, M5.Display.width() / 2, M5.Display.height() / 2 - 20);
  M5.Display.setTextSize(2);
  M5.Display.drawString(detail, M5.Display.width() / 2, M5.Display.height() / 2 + 20);
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);

  // On the Core2 the speaker and the microphone share a pin (GPIO0), so only one can run at a time.
  M5.Speaker.end();
  auto mic_cfg = M5.Mic.config();
  mic_cfg.sample_rate = EI_CLASSIFIER_FREQUENCY;  // 16000: must match the training data
  M5.Mic.config(mic_cfg);
  M5.Mic.begin();

  const size_t bytes = EI_CLASSIFIER_RAW_SAMPLE_COUNT * sizeof(int16_t);
  audio = (int16_t *)heap_caps_malloc(bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);  // prefer PSRAM
  if (!audio) audio = (int16_t *)malloc(bytes);                                     // fall back to internal RAM
  if (!audio) {
    show("Out of memory", "", TFT_RED);
    while (true) delay(1000);
  }

  Serial.printf("tiny-voice: %d labels, %d samples per window at %d Hz\n",
                (int)EI_CLASSIFIER_LABEL_COUNT, (int)EI_CLASSIFIER_RAW_SAMPLE_COUNT, (int)EI_CLASSIFIER_FREQUENCY);
  Serial.printf("free heap %u bytes, free PSRAM %u bytes\n", (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getFreePsram());
  show("tiny-voice", "Press A, then speak", TFT_NAVY);
}

void loop() {
  M5.update();
  if (!M5.BtnA.wasPressed()) {
    M5.delay(10);
    return;
  }

  // 1. Record exactly one window (2 s).
  show("Listening...", "", TFT_DARKGREEN);
  M5.Mic.record(audio, EI_CLASSIFIER_RAW_SAMPLE_COUNT, EI_CLASSIFIER_FREQUENCY);
  while (M5.Mic.isRecording()) M5.delay(1);

  // 2. Run the impulse: MFCC feature extraction, then the int8 CNN.
  signal_t signal;
  signal.total_length = EI_CLASSIFIER_RAW_SAMPLE_COUNT;
  signal.get_data = &get_audio;
  ei_impulse_result_t result = {0};

  const uint32_t started = millis();
  EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);
  const uint32_t total_ms = millis() - started;
  if (err != EI_IMPULSE_OK) {
    Serial.printf("run_classifier failed (%d)\n", (int)err);
    show("Error", "see serial log", TFT_RED);
    return;
  }

  // 3. Pick the most likely label and print every score.
  size_t best = 0;
  for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
    Serial.printf("  %-11s %.3f\n", result.classification[i].label, result.classification[i].value);
    if (result.classification[i].value > result.classification[best].value) best = i;
  }
  const char *label = result.classification[best].label;
  const float confidence = result.classification[best].value;
  Serial.printf("=> %s (%.2f)   dsp %d ms, nn %d ms, total %u ms, min free heap %u bytes\n", label, confidence,
                (int)result.timing.dsp, (int)result.timing.classification, (unsigned)total_ms, (unsigned)ESP.getMinFreeHeap());

  // 4. Act only on a confident command; "unknown" and "silence" never trigger anything.
  const bool is_command = strcmp(label, "unknown") != 0 && strcmp(label, "silence") != 0;
  if (is_command && confidence >= CONFIDENCE_THRESHOLD) {
    char detail[32];
    snprintf(detail, sizeof(detail), "%.0f%% sure", confidence * 100);
    show(label, detail, TFT_BLUE);
    // §18: call your home-automation action here, e.g. setLights(true).
  } else {
    show("(ignored)", label, TFT_DARKGREY);
  }
}
