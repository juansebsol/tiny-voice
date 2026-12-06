#include "ui.h"

#include <M5Unified.h>

namespace ui {
namespace {

constexpr int W = 320;
constexpr int H = 240;
constexpr int kTop = 34;       // content starts below the header
constexpr int kBottom = kContentBottom;  // and ends above the button labels (ui.h)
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

/** A rounded status chip at the right of the header. */
void statusChip(const char* chip, uint32_t edge, uint32_t ink) {
  const int w = widthOf(chip, kBody) + 20;
  outlined(W - 10 - w, 5, w, 22, 11, edge, kCard);
  text(chip, W - 10 - w / 2, 16, kBody, ink);
}

/** The brand mark and name on the left; an optional status chip on the right. */
void header(const char* chip) {
  auto& d = g();
  static const int bars[] = {6, 14, 10, 5};
  for (int i = 0; i < 4; i++) d.fillSmoothRoundRect(14 + i * 5, 16 - bars[i] / 2, 3, bars[i], 1, kAccent);
  text("tiny-voice", 38, 16, kBodyBold, kInk, middle_left);
  if (chip && *chip) statusChip(chip, kEdge, kInk2);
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

// ---------------------------------------------------------------------------
// Lists (words, word menu): layout shared by drawing and tap hit-testing

constexpr int kWordsTop = kTop + 4, kWordRowH = 38, kVisibleWords = 4;
constexpr int kActionTop = 92, kActionH = 36;

// ---------------------------------------------------------------------------
// Keyboard: 4 rows of 33 px between the name field and the button labels

enum class KeyKind : uint8_t { kChar, kSpace, kShift, kBackspace, kPage };
struct Key {
  int16_t x, y, w;
  KeyKind kind;
  char ch;
};
constexpr int kKeyTop = 68, kKeyH = 33, kMaxKeys = 40;

/** Letters (qwerty) or digits and symbols; the bottom row is the same on both. Names are ASCII: the fonts are. */
int layoutKeys(bool symbols, Key* out) {
  static const char* const kLetters[3] = {"qwertyuiop", "asdfghjkl", "zxcvbnm"};
  static const char* const kSymbols[3] = {"1234567890", "&.,!?()@#", "+=/_:;*"};
  const char* const* rows = symbols ? kSymbols : kLetters;
  int n = 0;
  auto add = [&](int x, int row, int w, KeyKind kind, char ch) { out[n++] = {(int16_t)x, (int16_t)(kKeyTop + row * kKeyH), (int16_t)w, kind, ch}; };
  for (int i = 0; rows[0][i]; i++) add(i * 32, 0, 32, KeyKind::kChar, rows[0][i]);
  for (int i = 0; rows[1][i]; i++) add(16 + i * 32, 1, 32, KeyKind::kChar, rows[1][i]);
  if (symbols) add(0, 2, 48, KeyKind::kChar, '%');
  else add(0, 2, 48, KeyKind::kShift, 0);
  for (int i = 0; rows[2][i]; i++) add(48 + i * 32, 2, 32, KeyKind::kChar, rows[2][i]);
  add(272, 2, 48, KeyKind::kBackspace, 0);
  add(0, 3, 64, KeyKind::kPage, 0);
  add(64, 3, 160, KeyKind::kSpace, ' ');
  add(224, 3, 48, KeyKind::kChar, '-');
  add(272, 3, 48, KeyKind::kChar, '\'');
  return n;
}

int keyAt(const Key* keys, int n, int x, int y) {
  for (int i = 0; i < n; i++)
    if (x >= keys[i].x && x < keys[i].x + keys[i].w && y >= keys[i].y && y < keys[i].y + kKeyH) return i;
  return -1;
}

void drawKey(const Key& k, bool symbols, bool shift, bool pressed) {
  auto& d = g();
  const int x = k.x + 2, y = k.y + 2, w = k.w - 4, h = kKeyH - 4, cx = x + w / 2, cy = y + h / 2;
  const bool letterLike = k.kind == KeyKind::kChar || k.kind == KeyKind::kSpace;
  const bool on = k.kind == KeyKind::kShift && shift;
  uint32_t edge = on ? kAccent : kEdge, fill = letterLike ? kCard : on ? kAccentSoft : kTrack, ink = letterLike ? kInk : on ? kAccent : kInk2;
  if (pressed) edge = fill = kAccent, ink = kBg;
  outlined(x, y, w, h, 6, edge, fill);
  switch (k.kind) {
    case KeyKind::kChar: {
      const char s[2] = {shift && !symbols ? (char)toupper(k.ch) : k.ch, 0};
      text(s, cx, cy, kLarge, ink);
      break;
    }
    case KeyKind::kSpace:
      text("space", cx, cy, kBody, pressed ? ink : kInk2);
      break;
    case KeyKind::kPage:
      text(symbols ? "ABC" : "123", cx, cy, kBodyBold, ink);
      break;
    case KeyKind::kShift:  // an up arrow
      d.fillTriangle(cx, cy - 8, cx - 8, cy, cx + 8, cy, ink);
      d.fillRect(cx - 3, cy, 7, 7, ink);
      break;
    case KeyKind::kBackspace:  // a key shape pointing left, with an x in it
      d.fillTriangle(cx - 11, cy, cx - 4, cy - 7, cx - 4, cy + 7, ink);
      d.fillRect(cx - 4, cy - 7, 14, 15, ink);
      d.drawWideLine(cx - 1, cy - 3, cx + 5, cy + 3, 1.0f, fill);
      d.drawWideLine(cx - 1, cy + 3, cx + 5, cy - 3, 1.0f, fill);
      break;
  }
}

/** The name being typed, with a cursor; the end stays in view when it is longer than the field. */
void drawField(const char* value, const char* problem) {
  auto& d = g();
  outlined(8, 35, 304, 30, 8, problem ? kBad : kAccent, kCard);
  d.setClipRect(14, 37, 292, 26);
  const int tw = *value ? widthOf(value, kLarge) : 0;
  const int x = tw > 280 ? 18 + 280 - tw : 18;
  if (*value) text(value, x, 50, kLarge, kInk, middle_left);
  else text("Type a name", 24, 50, kLarge, kInk3, middle_left);
  d.fillRect(*value ? x + tw + 2 : 18, 41, 2, 18, kAccent);
  d.clearClipRect();
}

void drawKeyboard(const char* chip, const char* value, const char* problem, bool symbols, bool shift, int pressed, const Key* keys, int n) {
  clear();
  header(problem ? nullptr : chip);
  if (problem) statusChip(problem, kBad, kBad);
  drawField(value, problem);
  for (int i = 0; i < n; i++) drawKey(keys[i], symbols, shift, i == pressed);
  footer(normal("Cancel"), kNoButton, *value ? primary("Done") : dim("Done"));
  push();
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
    text("Press Teach, type a name,", 160, 164, kBody, kInk2);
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

bool editText(const char* chip, char* value, size_t capacity, const std::function<const char*(const char*)>& check) {
  const size_t limit = min(capacity - 1, (size_t)kMaxNameChars);
  value[limit] = 0;
  bool symbols = false;
  bool shift = value[0] == 0;  // a new name starts with a capital
  const char* problem = nullptr;
  Key keys[kMaxKeys];
  int n = layoutKeys(symbols, keys);
  int lit = -1;                // key drawn as pressed, briefly
  uint32_t litAt = 0;
  int held = -1;               // key under the finger (backspace repeats while held)
  uint32_t heldAt = 0, repeatedAt = 0;
  auto redraw = [&] { drawKeyboard(chip, value, problem, symbols, shift, lit, keys, n); };
  auto press = [&](const Key& k) {
    const size_t len = strlen(value);
    switch (k.kind) {
      case KeyKind::kChar:
      case KeyKind::kSpace:
        if (k.ch == ' ' && (len == 0 || value[len - 1] == ' ')) break;  // no leading or double spaces
        if (len >= limit) break;
        value[len] = shift && !symbols ? (char)toupper(k.ch) : k.ch;
        value[len + 1] = 0;
        if (k.kind == KeyKind::kChar && !symbols) shift = false;
        break;
      case KeyKind::kShift:
        shift = !shift;
        break;
      case KeyKind::kBackspace:
        if (len) value[len - 1] = 0;
        if (len <= 1) shift = true;
        break;
      case KeyKind::kPage:
        symbols = !symbols;
        n = layoutKeys(symbols, keys);
        break;
    }
    problem = nullptr;
  };
  redraw();
  while (true) {
    M5.update();
    if (M5.BtnA.wasPressed()) return false;
    if (M5.BtnC.wasPressed()) {
      // Trim spaces at the ends, then check.
      size_t len = strlen(value);
      while (len && value[len - 1] == ' ') value[--len] = 0;
      problem = !*value ? "type a name first" : check ? check(value) : nullptr;
      if (!problem) return true;
      redraw();
    }
    const uint32_t now = millis();
    if (M5.Touch.getCount() > 0) {
      const auto& t = M5.Touch.getDetail(0);
      if (t.wasPressed() && t.y < kBottom) {
        const int k = keyAt(keys, n, t.x, t.y);
        if (k >= 0) {
          press(keys[k]);
          lit = held = k;
          litAt = heldAt = repeatedAt = now;
          redraw();
        }
      } else if (t.isPressed() && held >= 0 && keys[held].kind == KeyKind::kBackspace && now - heldAt > 450 && now - repeatedAt > 70) {
        press(keys[held]);
        lit = held;
        litAt = repeatedAt = now;
        redraw();
      }
    } else {
      held = -1;
    }
    if (lit >= 0 && held < 0 && now - litAt > 90) {
      lit = -1;
      redraw();
    }
    M5.delay(5);
  }
}

void wordActions(const char* name, const char* id, int takes, int selected) {
  clear();
  header(id);
  text(name, 160, 52, fit(name, 296, {kTitle, kHeading, kBodyBold}), kInk);
  char line[32];
  snprintf(line, sizeof(line), "taught with %d takes", takes);
  text(line, 160, 78, kBody, kInk3);
  static const char* const labels[3] = {"Rename", "Teach again", "Delete"};
  static const char* const hints[3] = {"type a new name", "8 new takes", "asks first"};
  for (int i = 0; i < 3; i++) {
    const int y = kActionTop + i * kActionH, mid = y + (kActionH - 4) / 2;
    const bool on = i == selected;
    if (on) {
      g().fillSmoothRoundRect(12, y, 296, kActionH - 4, 10, kAccentSoft);
      g().fillSmoothRoundRect(12, y + 7, 4, kActionH - 18, 2, kAccent);
    }
    text(labels[i], 26, mid, on ? kHeading : kLarge, i == 2 ? kBad : on ? kInk : kInk2, middle_left);
    text(hints[i], 296, mid, kBody, kInk3, middle_right);
  }
  footer(normal("Back"), primary("Choose"), normal("Next"));
  push();
}

int actionsHit(int x, int y) {
  if (y < kActionTop || y >= kActionTop + 3 * kActionH) return -1;
  return (y - kActionTop) / kActionH;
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
  message(Tone::kBad, "!", "No room left", "It holds 32 words.", "Delete one in Words first.", normal("Listen"), dim("Teach"), primary("Words"));
}

void saved(const char* name, int count) {
  char line[48];
  snprintf(line, sizeof(line), "\"%s\" is ready.", name);
  // Measured: closed-set accuracy falls from 93% at 10 words to 88% at 20 and 80% at 50 (docs/ENCODER.md §7.3).
  const char* tip = count > 20 ? "20+ words: mix-ups get more likely." : "Press Listen and say it.";
  message(Tone::kGood, nullptr, "Saved", line, tip, primary("Listen"), normal("Teach"), normal("Words"));
}

int firstVisibleWord(int count, int selected) { return constrain(selected - 1, 0, max(0, count - kVisibleWords)); }

void words(const Word* words, int count, int selected) {
  clear();
  char line[24];
  snprintf(line, sizeof(line), "%d of %d", selected + 1, count);
  header(line);
  const int first = firstVisibleWord(count, selected);
  for (int i = first; i < min(count, first + kVisibleWords); i++) {
    const int y = kWordsTop + (i - first) * kWordRowH, mid = y + (kWordRowH - 4) / 2;
    const bool on = i == selected;
    if (on) {
      g().fillSmoothRoundRect(12, y, 296, kWordRowH - 4, 10, kAccentSoft);
      g().fillSmoothRoundRect(12, y + 7, 4, kWordRowH - 18, 2, kAccent);
    }
    text(words[i].name, 26, mid, on ? fit(words[i].name, 200, {kHeading, kBodyBold}) : fit(words[i].name, 200, {kLarge, kBody}), on ? kInk : kInk2, middle_left);
    snprintf(line, sizeof(line), "%d takes", words[i].takes);
    text(line, 296, mid, kBody, kInk3, middle_right);
  }
  footer(normal("Back"), primary("Open"), normal("Next"));
  push();
}

int wordsHit(int count, int selected, int x, int y) {
  if (y < kWordsTop || y >= kWordsTop + kVisibleWords * kWordRowH) return -1;
  const int i = firstVisibleWord(count, selected) + (y - kWordsTop) / kWordRowH;
  return i < count ? i : -1;
}

void confirmDelete(const char* name) {
  char title[48];
  snprintf(title, sizeof(title), "Delete \"%s\"?", name);
  message(Tone::kBad, "!", title, "You'd have to teach it again.", nullptr, normal("Keep"), kNoButton, danger("Delete"));
}

void outOfMemory() { message(Tone::kBad, "!", "Out of memory", "The engine couldn't start.", nullptr, kNoButton, kNoButton, kNoButton); }

const char* const kPreviewNames =
    "sample-home empty nowords listening thinking recognized notsure ambiguous keyboard symbols taken takes quiet redo similar full saved saved-many words actions delete";

bool preview(const char* name) {
  const String s(name);
  Key keys[kMaxKeys];
  if (s == "sample-home") home(kSampleWords, 6);
  else if (s == "keyboard") drawKeyboard("new word", "Jabba-dab", nullptr, false, false, 14, keys, layoutKeys(false, keys));
  else if (s == "symbols") drawKeyboard("new word", "Lamp", nullptr, true, false, -1, keys, layoutKeys(true, keys));
  else if (s == "taken") drawKeyboard("new word", "Tower fan", "already taught", false, false, -1, keys, layoutKeys(false, keys));
  else if (s == "actions") wordActions("Jabba-dabba", "word_004", 8, 0);
  else if (s == "saved-many") saved("Jabba-dabba", 21);
  else if (s == "empty") home(nullptr, 0);
  else if (s == "nowords") noWords();
  else if (s == "listening") listening("Listening", "Say one of your words"), listeningProgress(0.45f, 0.12f);
  else if (s == "thinking") listening("Listening", "Say one of your words"), thinking();
  else if (s == "recognized") recognized("Jabba-dabba", 0.93f, 0.787f, 0.21f, 142);
  else if (s == "notsure") notSure(false, "Tower fan", 0.52f, 0.787f, 0.18f, 0.06f, 139);
  else if (s == "ambiguous") notSure(true, "Desk lamp", 0.81f, 0.787f, 0.02f, 0.06f, 141);
  else if (s == "takes") takePrompt("Jabba-dabba", 3, 8);
  else if (s == "quiet") tooQuiet();
  else if (s == "redo") redoTake(4, 0.41f);
  else if (s == "similar") similarName("Desk lamp", 0.88f);
  else if (s == "full") vocabularyFull();
  else if (s == "saved") saved("Jabba-dabba", 3);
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
