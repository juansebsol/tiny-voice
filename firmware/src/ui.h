// The Core2's screens: the playground's dark theme on the 320x240 display.
//
// Every screen is drawn into a full-screen canvas in PSRAM and sent to the
// display in one go, so nothing flickers. The three labels at the bottom sit
// right above the Core2's touch buttons A, B and C, and tapping a label works
// like the button under it.
//
// Serial `shot` sends what is on screen to the Mac (npm run device:screenshot),
// and `ui <screen>` draws any screen with sample data, so the UI can be checked
// without walking through the flows by hand.
#pragma once

#include <Arduino.h>

namespace ui {

struct Word {
  const char* name;
  int takes;
};

/** Creates the canvas (PSRAM) and makes the bottom strip of the screen act as the buttons. */
void begin();

// Home and listening
void home(const Word* words, int count);
void noWords();
void listening(const char* title, const char* subtitle);
/** Updates the recording progress (0..1) and the microphone level (peak, 0..1) while a clip records. */
void listeningProgress(float fraction, float level);
void thinking();
/** margin < 0 hides the margin line (a single taught word has no runner-up). */
void recognized(const char* name, float score, float threshold, float margin, float ms);
/** Shows which rule failed: the score below the threshold, or (ambiguous) the lead over the runner-up below minMargin. */
void notSure(bool ambiguous, const char* closest, float score, float threshold, float margin, float minMargin, float ms);

// Teaching a word
void pickSlot(const char* name, int slot, int slotCount, const bool* taught);
void takePrompt(const char* name, int done, int total);
void tooQuiet();
void redoTake(int take, float consistency);
void similarName(const char* other, float similarity);
void vocabularyFull();
void saved(const char* name);

// Managing words
void words(const Word* words, int count, int selected);
void confirmDelete(const char* name);

void outOfMemory();

/** Draws a screen with sample data. Returns false for an unknown name. */
bool preview(const char* name);
extern const char* const kPreviewNames;
/** Prints "SHOT <w> <h> <base64>": the screen as runs of (count, r, g, b), row by row. */
void screenshot(Print& out);

}  // namespace ui
