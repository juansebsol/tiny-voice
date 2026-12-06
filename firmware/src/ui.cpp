#include "ui.h"

#include <M5Unified.h>

namespace ui {
namespace {

constexpr int W = 320;
constexpr int H = 240;
constexpr int kTop = 34;       // content starts below the header
constexpr int kBottom = 202;   // and ends above the button labels
constexpr int kButtonY = 221;  // centre line of the labels
constexpr int kButtonX[3] = {53, 160, 267};  // over touch buttons A, B, C (thirds of the width)

// The playground's dark theme (src/playground/public/style.css), RGB888.
constexpr uint32_t kBg = 0x15151Au, kCard = 0x1D1D24u, kEdge = 0x3A3A48u;
constexpr uint32_t kInk = 0xECE9E3u, kInk2 = 0xB4AFA6u, kInk3 = 0x7D786Fu, kTrack = 0x2E2E38u;
constexpr uint32_t kAccent = 0x7B9BFFu, kAccentSoft = 0x252C45u;
constexpr uint32_t kGood = 0x4CC38Au, kGoodSoft = 0x193328u;
constexpr uint32_t kWarn = 0xE6A23Cu, kWarnSoft = 0x362A16u;
constexpr uint32_t kBad = 0xF07A66u, kBadSoft = 0x3B211Du;

const lgfx::IFont* const kHuge = &fonts::FreeSansBold24pt7b;
const lgfx::IFont* const kTitle = &fonts::FreeSansBold18pt7b;
const lgfx::IFont* const kHeading = &fonts::FreeSansBold12pt7b;
const lgfx::IFont* const kBody = &fonts::FreeSans9pt7b;
const lgfx::IFont* const kBodyBold = &fonts::FreeSansBold9pt7b;
const lgfx::IFont* const kLarge = &fonts::FreeSans12pt7b;

enum class Style : uint8_t { kNone, kNormal, kPrimary, kDanger, kDim };
struct Button {
  const char* label;
  Style style;
};
constexpr Button kNoButton{nullptr, Style::kNone};
Button primary(const char* l) { return {l, Style::kPrimary}; }
Button normal(const char* l) { return {l, Style::kNormal}; }
Button danger(const char* l) { return {l, Style::kDanger}; }
Button dim(const char* l) { return {l, Style::kDim}; }

enum class Tone : uint8_t { kAccent, kGood, kWarn, kBad };
uint32_t strong(Tone t) { return t == Tone::kGood ? kGood : t == Tone::kWarn ? kWarn : t == Tone::kBad ? kBad : kAccent; }
uint32_t soft(Tone t) { return t == Tone::kGood ? kGoodSoft : t == Tone::kWarn ? kWarnSoft : t == Tone::kBad ? kBadSoft : kAccentSoft; }

M5Canvas canvas(&M5.Display);
bool haveCanvas = false;
// Everything draws here: the canvas, or straight onto the display if there was no PSRAM for it.
lgfx::LovyanGFX& g() { return haveCanvas ? static_cast<lgfx::LovyanGFX&>(canvas) : static_cast<lgfx::LovyanGFX&>(M5.Display); }

void push() {
  if (haveCanvas) canvas.pushSprite(0, 0);
}
void pushRegion(int x, int y, int w, int h) {
  if (!haveCanvas) return;
  M5.Display.setClipRect(x, y, w, h);
  canvas.pushSprite(0, 0);
  M5.Display.clearClipRect();
}

// ---------------------------------------------------------------------------
// Text

void text(const char* s, int x, int y, const lgfx::IFont* font, uint32_t color, textdatum_t datum = middle_center) {
  auto& d = g();
  d.setFont(font);
  d.setTextColor(color);
  d.setTextDatum(datum);
  d.drawString(s, x, y);
}

int widthOf(const char* s, const lgfx::IFont* font) {
  g().setFont(font);
  return g().textWidth(s);
}

/** The first font in the list in which `s` fits `maxWidth` (or the last one). */
const lgfx::IFont* fit(const char* s, int maxWidth, std::initializer_list<const lgfx::IFont*> fonts) {
  const lgfx::IFont* chosen = nullptr;
  for (auto f : fonts) {
    chosen = f;
    if (widthOf(s, f) <= maxWidth) break;
  }
  return chosen;
}

// ---------------------------------------------------------------------------
// Pieces

void outlined(int x, int y, int w, int h, int r, uint32_t edge, uint32_t fill) {
  g().fillSmoothRoundRect(x, y, w, h, r, edge);
  g().fillSmoothRoundRect(x + 1, y + 1, w - 2, h - 2, r - 1, fill);
}

void clear() { g().fillScreen(kBg); }

/** The brand mark and name on the left; an optional status chip on the right. */
void header(const char* chip) {
  auto& d = g();
  static const int bars[] = {6, 14, 10, 5};
  for (int i = 0; i < 4; i++) d.fillSmoothRoundRect(14 + i * 5, 16 - bars[i] / 2, 3, bars[i], 1, kAccent);
  text("tiny-voice", 38, 16, kBodyBold, kInk, middle_left);
  if (chip && *chip) {
    const int w = widthOf(chip, kBody) + 20;
    outlined(W - 10 - w, 5, w, 22, 11, kEdge, kCard);
    text(chip, W - 10 - w / 2, 16, kBody, kInk2);
  }
}

void pill(int cx, Button b) {
  if (b.style == Style::kNone || !b.label) return;
  const int w = 94, h = 30, x = cx - w / 2, y = kButtonY - h / 2;
  uint32_t edge = kEdge, fill = kCard, ink = kInk;
  if (b.style == Style::kPrimary) edge = fill = kAccent, ink = kBg;
  if (b.style == Style::kDanger) edge = fill = kBad, ink = kBg;
  if (b.style == Style::kDim) edge = kTrack, fill = kBg, ink = kInk3;
  outlined(x, y, w, h, h / 2, edge, fill);
  text(b.label, cx, kButtonY, kBodyBold, ink);
}

void footer(Button a, Button b, Button c) {
  pill(kButtonX[0], a);
  pill(kButtonX[1], b);
  pill(kButtonX[2], c);
}

void ring(int cx, int cy, int r, uint32_t edge, uint32_t fill) {
  g().fillSmoothCircle(cx, cy, r, edge);
  g().fillSmoothCircle(cx, cy, r - 2, fill);
}

void checkMark(int cx, int cy, int s, uint32_t color) {
  g().drawWideLine(cx - s, cy, cx - s / 3, cy + s * 2 / 3, s / 6.0f, color);
  g().drawWideLine(cx - s / 3, cy + s * 2 / 3, cx + s, cy - s * 2 / 3, s / 6.0f, color);
}

/** A microphone, about 2*s tall, centred on (cx, cy). */
void micGlyph(int cx, int cy, int s, uint32_t color) {
  auto& d = g();
  const int capW = s * 2 / 3, capH = s * 6 / 5;
  const int capTop = cy - s;
  d.fillSmoothRoundRect(cx - capW / 2, capTop, capW, capH, capW / 2, color);
  const int arcY = capTop + capH - capW / 2, arcR = capW / 2 + s / 4;
  d.fillArc(cx, arcY, arcR - 2, arcR, 0, 180, color);
  d.fillRect(cx - 1, arcY + arcR - 1, 2, s / 4 + 1, color);
  d.fillSmoothRoundRect(cx - capW / 2, arcY + arcR + s / 4 - 1, capW, 3, 1, color);
}

void icon(Tone tone, int cx, int cy, int r, const char* glyph) {
  ring(cx, cy, r, strong(tone), soft(tone));
  if (tone == Tone::kGood && !glyph) checkMark(cx, cy, r / 2, kGood);
  else if (!glyph) micGlyph(cx, cy, r * 3 / 5, strong(tone));
  else text(glyph, cx, cy + 1, kHeading, strong(tone));
}

/** Score from 0 to 1 with a tick at the threshold. */
void scoreBar(int y, float score, float threshold, uint32_t color) {
  auto& d = g();
  const int x0 = 40, w = 240, h = 8;
  d.fillSmoothRoundRect(x0, y, w, h, h / 2, kTrack);
  const float s = constrain(score, 0.0f, 1.0f);
  if (s > 0) d.fillSmoothRoundRect(x0, y, max(h, (int)(w * s)), h, h / 2, color);
  const int tx = x0 + (int)(w * constrain(threshold, 0.0f, 1.0f));
  d.fillRect(tx - 1, y - 4, 2, h + 8, kInk);
}

/** Words as chips, centred rows from `top`; what doesn't fit becomes "+N more". */
void chips(const Word* words, int count, int top, int maxRows) {
  const int h = 26, gap = 6, pad = 12, maxW = 296;
  auto chipW = [&](const char* s) { return widthOf(s, kBody) + 2 * pad; };
  int next = 0;
  for (int row = 0; row < maxRows && next < count; row++) {
    int end = next, width = 0;
    while (end < count) {
      const int w = width + (end > next ? gap : 0) + chipW(words[end].name);
      if (w > maxW && end > next) break;
      width = w;
      end++;
    }
    char more[16] = "";
    if (row == maxRows - 1 && end < count) {
      // Last row: drop words until "+N more" fits after them.
      while (true) {
        snprintf(more, sizeof(more), "+%d more", count - end);
        width = 0;
        for (int i = next; i < end; i++) width += (i > next ? gap : 0) + chipW(words[i].name);
        if (end == next || width + gap + chipW(more) <= maxW) break;
        end--;
      }
      width += (end > next ? gap : 0) + chipW(more);
    }
    int x = (W - width) / 2;
    const int y = top + row * (h + gap);
    for (int i = next; i < end; i++) {
      const int w = chipW(words[i].name);
      outlined(x, y, w, h, h / 2, kEdge, kCard);
      text(words[i].name, x + w / 2, y + h / 2, kBody, kInk);
      x += w + gap;
    }
    if (*more) {
      outlined(x, y, chipW(more), h, h / 2, kTrack, kBg);
      text(more, x + chipW(more) / 2, y + h / 2, kBody, kInk3);
    }
    next = end;
  }
}

/** Icon, title and two lines: the shape of every message screen. */
void message(Tone tone, const char* glyph, const char* title, const char* line1, const char* line2, Button a, Button b, Button c) {
  clear();
  header(nullptr);
  icon(tone, 160, 70, 24, glyph);
  text(title, 160, 118, fit(title, 296, {kTitle, kHeading, kBodyBold}), kInk);
  if (line1) text(line1, 160, 150, fit(line1, 300, {kBody}), kInk2);
  if (line2) text(line2, 160, 172, kBody, kInk2);
  footer(a, b, c);
  push();
}

// ---------------------------------------------------------------------------
// Listening: redrawn as the clip records

struct {
  char title[48];
  char subtitle[48];
  float fraction;
  float level;
  bool thinking;
} live;

void drawListening() {
  auto& d = g();
  d.fillRect(0, kTop, W, kBottom - kTop, kBg);
  const int cx = 160, cy = 88, r = 34;
  // A halo that grows with the loudness, so you can see it hears you (-50 dB .. 0 dB peak).
  const float db = 20 * log10f(live.level + 1e-6f);
  const int halo = live.thinking ? 0 : (int)(12 * constrain((db + 50) / 50, 0.0f, 1.0f));
  if (halo > 0) d.fillSmoothCircle(cx, cy, r + 2 + halo, kAccentSoft);
  ring(cx, cy, r, live.thinking ? kInk3 : kAccent, kAccentSoft);
  micGlyph(cx, cy, 20, live.thinking ? kInk3 : kAccent);
  text(live.title, 160, 146, fit(live.title, 300, {kHeading, kBodyBold}), kInk);
  text(live.subtitle, 160, 170, kBody, kInk2);
  d.fillSmoothRoundRect(70, 188, 180, 6, 3, kTrack);
  d.fillSmoothRoundRect(70, 188, max(6, (int)(180 * constrain(live.fraction, 0.0f, 1.0f))), 6, 3, live.thinking ? kInk3 : kAccent);
}

constexpr Word kSampleWords[] = {{"Jabba-dabba", 8}, {"Tower fan", 8}, {"Coffee machine", 8}, {"Desk lamp", 8}, {"Bedroom lights", 8}, {"Heater", 8}};

}  // namespace

// ---------------------------------------------------------------------------
// Screens

void begin() {
  canvas.setColorDepth(16);
  canvas.setPsram(true);
  haveCanvas = canvas.createSprite(W, H) != nullptr;
  // Touches on the bottom strip (the labels) count as buttons A/B/C, like the circles below the screen.
  M5.setTouchButtonHeight(H - kBottom);
}

void home(const Word* words, int count) {
  clear();
  char chip[24];
  snprintf(chip, sizeof(chip), "%d word%s", count, count == 1 ? "" : "s");
  header(count ? chip : "offline");
  if (count == 0) {
    icon(Tone::kAccent, 160, 82, 30, nullptr);
    text("Teach it a word", 160, 138, kHeading, kInk);
    text("Press Teach, pick a name,", 160, 164, kBody, kInk2);
    text("then say it 8 times.", 160, 184, kBody, kInk2);
    footer(dim("Listen"), primary("Teach"), dim("Words"));
  } else {
    text("Press Listen", 160, 52, kTitle, kInk);
    text("then say one of your words", 160, 80, kBody, kInk2);
    chips(words, count, 98, 3);
    footer(primary("Listen"), normal("Teach"), normal("Words"));
  }
  push();
}

void noWords() {
  message(Tone::kAccent, nullptr, "No words yet", "Press Teach to add one.", nullptr, dim("Listen"), primary("Teach"), dim("Words"));
}

void listening(const char* title, const char* subtitle) {
  strlcpy(live.title, title, sizeof(live.title));
  strlcpy(live.subtitle, subtitle, sizeof(live.subtitle));
  live.fraction = 0;
  live.level = 0;
  live.thinking = false;
  clear();
  header("1.5 s");
  drawListening();
  push();
}

void listeningProgress(float fraction, float level) {
  live.fraction = fraction;
  live.level = level;
  drawListening();
  pushRegion(0, kTop, W, kBottom - kTop);
}

void thinking() {
  strlcpy(live.title, "Thinking", sizeof(live.title));
  live.subtitle[0] = 0;
  live.fraction = 1;
  live.thinking = true;
  drawListening();
  pushRegion(0, kTop, W, kBottom - kTop);
}

void recognized(const char* name, float score, float threshold, float margin, float ms) {
  clear();
  char line[64];
  snprintf(line, sizeof(line), "%.0f ms on device", ms);
  header(line);
  icon(Tone::kGood, 160, 60, 22, nullptr);
  text(name, 160, 110, fit(name, 300, {kHuge, kTitle, kHeading}), kInk);
  scoreBar(142, score, threshold, kGood);
  snprintf(line, sizeof(line), "score %.2f, needs %.2f", score, threshold);
  text(line, 160, 166, kBody, kInk2);
  if (margin >= 0) {
    snprintf(line, sizeof(line), "%.2f ahead of the next word", margin);
    text(line, 160, 186, kBody, kInk3);
  }
  footer(primary("Listen"), normal("Teach"), normal("Words"));
  push();
}

void notSure(bool ambiguous, const char* closest, float score, float threshold, float margin, float minMargin, float ms) {
  clear();
  char line[64];
  snprintf(line, sizeof(line), "%.0f ms on device", ms);
  header(line);
  icon(Tone::kWarn, 160, 60, 22, "?");
  text("Not sure", 160, 104, kTitle, kInk);
  text(ambiguous ? "It sounds like two of your words" : "Not one of the words you taught it", 160, 130, kBody, kInk2);
  scoreBar(148, score, threshold, kWarn);
  snprintf(line, sizeof(line), "closest: %s", closest ? closest : "-");
  text(line, 160, 170, fit(line, 300, {kBody}), kInk2);
  // Say which rule it failed: the score, or the lead over the runner-up.
  if (ambiguous) snprintf(line, sizeof(line), "only %.2f ahead, needs %.2f", margin, minMargin);
  else snprintf(line, sizeof(line), "score %.2f, needs %.2f", score, threshold);
  text(line, 160, 189, fit(line, 300, {kBody}), kInk3);
  footer(primary("Listen"), normal("Teach"), normal("Words"));
  push();
}

void pickSlot(const char* name, int slot, int slotCount, const bool* taught) {
  clear();
  char line[48];
  snprintf(line, sizeof(line), "slot %d of %d", slot + 1, slotCount);
  header(line);
  text("Which name?", 160, 48, kBody, kInk2);
  outlined(24, 62, 272, 78, 14, kEdge, kCard);
  text(name, 160, 92, fit(name, 250, {kTitle, kHeading, kBodyBold}), kInk);
  text(taught[slot] ? "taught (teach again to replace)" : "not taught yet", 160, 122, kBody, taught[slot] ? kGood : kInk3);
  for (int i = 0; i < slotCount; i++) {
    const int x = 160 + (int)((i - (slotCount - 1) / 2.0f) * 20);
    if (i == slot) g().fillSmoothCircle(x, 158, 5, kAccent);
    else g().fillSmoothCircle(x, 158, taught[i] ? 4 : 3, taught[i] ? kGood : kEdge);
  }
  snprintf(line, sizeof(line), "Rename over USB: name %d ...", slot + 1);
  text(line, 160, 184, kBody, kInk3);
  footer(normal("Back"), primary("Choose"), normal("Next"));
  push();
}

void takePrompt(const char* name, int done, int total) {
  clear();
  header("teaching");
  text("Say", 160, 46, kBody, kInk2);
  char line[48];
  snprintf(line, sizeof(line), "\"%s\"", name);
  text(line, 160, 76, fit(line, 300, {kTitle, kHeading, kBodyBold}), kInk);
  const int spacing = total > 1 ? min(30, 260 / (total - 1)) : 0;
  for (int i = 0; i < total; i++) {
    const int x = 160 + (int)((i - (total - 1) / 2.0f) * spacing);
    if (i < done) {
      g().fillSmoothCircle(x, 118, 10, kGood);
      checkMark(x, 118, 5, kBg);
    } else if (i == done) {
      ring(x, 118, 10, kAccent, kAccentSoft);
    } else {
      ring(x, 118, 10, kEdge, kBg);
    }
  }
  snprintf(line, sizeof(line), "Take %d of %d", done + 1, total);
  text(line, 160, 152, kBodyBold, kInk);
  text("Press Record, then say it", 160, 176, kBody, kInk2);
  footer(primary("Record"), kNoButton, normal("Cancel"));
  push();
}

void tooQuiet() {
  message(Tone::kWarn, "!", "Too quiet", "Speak a little louder,", "or hold the Core2 closer.", primary("Retry"), kNoButton, normal("Cancel"));
}

void redoTake(int take, float consistency) {
  char line[64];
  snprintf(line, sizeof(line), "Take %d sounded different (%.2f).", take, consistency);
  message(Tone::kWarn, "!", "One more time", line, "Press Redo and say it again.", primary("Redo"), kNoButton, normal("Cancel"));
}

void similarName(const char* other, float similarity) {
  char line[64];
  snprintf(line, sizeof(line), "Sounds like \"%s\" (%.2f).", other, similarity);
  message(Tone::kWarn, "!", "Similar name", line, "It may often answer Not sure.", primary("Save"), kNoButton, normal("Cancel"));
}

void vocabularyFull() {
  message(Tone::kBad, "!", "No room left", "Delete a word first.", nullptr, normal("Listen"), normal("Teach"), primary("Words"));
}

void saved(const char* name) {
  char line[48];
  snprintf(line, sizeof(line), "\"%s\" is ready.", name);
  message(Tone::kGood, nullptr, "Saved", line, "Press Listen and say it.", primary("Listen"), normal("Teach"), normal("Words"));
}

void words(const Word* words, int count, int selected) {
  clear();
  char line[24];
  snprintf(line, sizeof(line), "%d of %d", selected + 1, count);
  header(line);
  const int rowH = 38, top = kTop + 4, visible = 4;
  const int first = constrain(selected - 1, 0, max(0, count - visible));
  for (int i = first; i < min(count, first + visible); i++) {
    const int y = top + (i - first) * rowH, mid = y + (rowH - 4) / 2;
    const bool on = i == selected;
    if (on) {
      g().fillSmoothRoundRect(12, y, 296, rowH - 4, 10, kAccentSoft);
      g().fillSmoothRoundRect(12, y + 7, 4, rowH - 18, 2, kAccent);
    }
    text(words[i].name, 26, mid, on ? fit(words[i].name, 200, {kHeading, kBodyBold}) : fit(words[i].name, 200, {kLarge, kBody}), on ? kInk : kInk2, middle_left);
    snprintf(line, sizeof(line), "%d takes", words[i].takes);
    text(line, 296, mid, kBody, kInk3, middle_right);
  }
  footer(normal("Back"), normal("Delete"), normal("Next"));
  push();
}

void confirmDelete(const char* name) {
  char title[48];
  snprintf(title, sizeof(title), "Delete \"%s\"?", name);
  message(Tone::kBad, "!", title, "You'd have to teach it again.", nullptr, normal("Keep"), kNoButton, danger("Delete"));
}

void outOfMemory() { message(Tone::kBad, "!", "Out of memory", "The engine couldn't start.", nullptr, kNoButton, kNoButton, kNoButton); }

const char* const kPreviewNames = "sample-home empty nowords listening thinking recognized notsure ambiguous pick takes quiet redo similar full saved words delete";

bool preview(const char* name) {
  const String s(name);
  static const bool taught[8] = {false, true, false, true, false, false, true, false};
  if (s == "sample-home") home(kSampleWords, 6);
  else if (s == "empty") home(nullptr, 0);
  else if (s == "nowords") noWords();
  else if (s == "listening") listening("Listening", "Say one of your words"), listeningProgress(0.45f, 0.12f);
  else if (s == "thinking") listening("Listening", "Say one of your words"), thinking();
  else if (s == "recognized") recognized("Jabba-dabba", 0.93f, 0.787f, 0.21f, 142);
  else if (s == "notsure") notSure(false, "Tower fan", 0.52f, 0.787f, 0.18f, 0.06f, 139);
  else if (s == "ambiguous") notSure(true, "Desk lamp", 0.81f, 0.787f, 0.02f, 0.06f, 141);
  else if (s == "pick") pickSlot("Jabba-dabba", 3, 8, taught);
  else if (s == "takes") takePrompt("Jabba-dabba", 3, 8);
  else if (s == "quiet") tooQuiet();
  else if (s == "redo") redoTake(4, 0.41f);
  else if (s == "similar") similarName("Desk lamp", 0.88f);
  else if (s == "full") vocabularyFull();
  else if (s == "saved") saved("Jabba-dabba");
  else if (s == "words") words(kSampleWords, 6, 1);
  else if (s == "delete") confirmDelete("Jabba-dabba");
  else return false;
  return true;
}

void screenshot(Print& out) {
  static const char b64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  if (!haveCanvas) return (void)out.println("SHOT 0 0 ");
  out.printf("SHOT %d %d ", W, H);
  uint8_t triple[3];
  int have = 0;
  char buf[64];
  int used = 0;
  auto emit = [&](int n) {
    const uint32_t v = (triple[0] << 16) | ((n > 1 ? triple[1] : 0) << 8) | (n > 2 ? triple[2] : 0);
    buf[used++] = b64[(v >> 18) & 63];
    buf[used++] = b64[(v >> 12) & 63];
    buf[used++] = n > 1 ? b64[(v >> 6) & 63] : '=';
    buf[used++] = n > 2 ? b64[v & 63] : '=';
    if (used == sizeof(buf)) out.write((const uint8_t*)buf, used), used = 0;
  };
  auto put = [&](uint8_t b) {
    triple[have++] = b;
    if (have == 3) emit(3), have = 0;
  };
  static uint8_t row[W * 3];
  for (int y = 0; y < H; y++) {
    canvas.readRectRGB(0, y, W, 1, row);
    for (int x = 0; x < W;) {
      int n = 1;
      while (x + n < W && n < 255 && memcmp(row + (x + n) * 3, row + x * 3, 3) == 0) n++;
      put(n);
      put(row[x * 3]);
      put(row[x * 3 + 1]);
      put(row[x * 3 + 2]);
      x += n;
    }
  }
  if (have) emit(have);
  if (used) out.write((const uint8_t*)buf, used);
  out.println();
}

}  // namespace ui
