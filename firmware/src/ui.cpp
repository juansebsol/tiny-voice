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
    char more[24] = "";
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
// Keypad for names: phone-style multi-tap, like Home Deck's (m5-home, ui/components/MultiTapInput).
// It takes the whole screen while open: a back key and the name field on top, the letters of the
// key being tapped below them, then 4 rows of big keys (3 letter columns and a function column).

constexpr uint32_t kCommitMs = 1000;  // taps on the same key within this cycle through its letters
constexpr int kPadTop = 72, kPadRowH = 38, kPadGap = 4, kPadSide = 6, kPadColW = 74;
constexpr int kStripTop = 42, kStripH = 28;
constexpr uint32_t kRaised = 0x2A2A35u;  // key colour: a step lighter than the cards
// The last character of each letter group is its digit; space is on the 0 key.
const char* const kTapLetters[12] = {".-'&1", "abc2", "def3", "ghi4", "jkl5", "mno6", "pqrs7", "tuv8", "wxyz9", "!?#@%", " 0", "()+/*"};
const char* const kTapSymbols[12] = {".,-_", "@#$%", "&*+=", "!?'\"", "()[]", "{}<>", "/\\|~", ":;^`", "123", "456", " 0", "789"};
// Keys 0..11 are the 3x4 character keys; then the function column, then the back key.
enum PadKey : int { kPadBackspace = 12, kPadShift, kPadMode, kPadDone, kPadBack, kPadKeys, kPadNone = -1 };
enum class Case : uint8_t { kLower, kOnce, kCaps };

struct Keypad {
  const char* placeholder = "";
  char* value = nullptr;
  size_t limit = 0;
  bool symbols = false;
  Case letterCase = Case::kLower;
  int active = kPadNone;  // key being cycled: its character is the last one in `value`
  uint8_t cycle = 0;
  uint32_t lastTap = 0;
  uint32_t lastShiftTap = 0;
  const char* problem = nullptr;
  int lit = kPadNone;  // key drawn pressed

  const char* group(int key) const { return symbols ? kTapSymbols[key] : kTapLetters[key]; }
  char cased(char c) const { return letterCase == Case::kLower ? c : (char)toupper((unsigned char)c); }
};

void padRect(int key, int* x, int* y, int* w, int* h) {
  if (key == kPadBack) {
    *x = 6, *y = 4, *w = 36, *h = 34;
    return;
  }
  const int col = key < 12 ? key % 3 : 3, row = key < 12 ? key / 3 : key - kPadBackspace;
  *x = kPadSide + col * (kPadColW + kPadGap);
  *y = kPadTop + row * (kPadRowH + kPadGap);
  *w = kPadColW;
  *h = kPadRowH;
}

/** The key under a touch; the gaps between keys count as the nearer key. */
int padHit(int px, int py) {
  for (int k = 0; k < kPadKeys; k++) {
    int x, y, w, h;
    padRect(k, &x, &y, &w, &h);
    if (px >= x - 2 && px < x + w + 2 && py >= y - 2 && py < y + h + 2) return k;
  }
  return kPadNone;
}

// Short buzz on each key, longer on a refusal, like Home Deck (non-blocking: stopped by buzzTick).
uint32_t buzzUntil = 0;
void buzz(bool refused = false) {
  M5.Power.setVibration(refused ? 220 : 180);
  buzzUntil = millis() + (refused ? 160 : 35);
}
void buzzTick() {
  if (buzzUntil && (int32_t)(millis() - buzzUntil) >= 0) {
    M5.Power.setVibration(0);
    buzzUntil = 0;
  }
}

void drawPadKey(const Keypad& p, int key) {
  auto& d = g();
  int x, y, w, h;
  padRect(key, &x, &y, &w, &h);
  const int cx = x + w / 2, cy = y + h / 2;
  const bool pressed = key == p.lit;
  const bool shiftOn = key == kPadShift && !p.symbols && p.letterCase != Case::kLower;
  uint32_t fill = kRaised, ink = key < 12 ? kInk : kInk2;
  if (key == kPadDone) fill = *p.value ? kAccent : kTrack, ink = *p.value ? kBg : kInk3;
  if (shiftOn) fill = kAccent, ink = kBg;
  if (key == kPadShift && p.symbols) ink = kEdge;  // case doesn't apply to symbols
  if (pressed) fill = kAccent, ink = kBg;
  d.fillSmoothRoundRect(x, y, w, h, 9, fill);
  if (key < 12) {
    const char* grp = p.group(key);
    const size_t n = strlen(grp);
    char main[8] = {};
    const char* digit = nullptr;
    const bool letters = !p.symbols && key >= 1 && key <= 8;
    if (key == 10) {
      strlcpy(main, "space", sizeof(main));
      digit = "0";
    } else if (!p.symbols && key <= 8) {  // all but the last character, which is the key's digit
      for (size_t i = 0; i + 1 < n && i < sizeof(main) - 1; i++) main[i] = letters ? p.cased(grp[i]) : grp[i];
      digit = grp + n - 1;
    } else {
      strlcpy(main, grp, sizeof(main));
    }
    // Letters sit a little low and the digit high in the corner, so capitals never touch it.
    const lgfx::IFont* font = key == 10 ? kBody : letters ? kHeading : kLarge;
    if (!letters && widthOf(main, font) > w - 10) font = kBody;  // e.g. "!?#@%"; letter groups always fit
    text(main, cx, cy + 3, font, ink);
    if (digit) text(digit, x + w - 5, y + 2, &fonts::DejaVu9, pressed ? kBg : kInk3, top_right);
    return;
  }
  switch (key) {
    case kPadBackspace:  // a key shape pointing left, with an x in it
      d.fillTriangle(cx - 12, cy, cx - 5, cy - 8, cx - 5, cy + 8, ink);
      d.fillRect(cx - 5, cy - 8, 16, 17, ink);
      d.drawWideLine(cx - 1, cy - 4, cx + 6, cy + 4, 1.2f, fill);
      d.drawWideLine(cx - 1, cy + 4, cx + 6, cy - 4, 1.2f, fill);
      break;
    case kPadShift:  // an up arrow; with a bar under it for caps lock
      d.fillTriangle(cx, cy - 9, cx - 9, cy + 1, cx + 9, cy + 1, ink);
      d.fillRect(cx - 4, cy + 1, 9, 6, ink);
      if (p.letterCase == Case::kCaps && !p.symbols) d.fillRect(cx - 7, cy + 9, 15, 2, ink);
      break;
    case kPadMode:
      text(p.symbols ? "abc" : "#+=", cx, cy, kBodyBold, ink);
      break;
    case kPadDone:
      text("Done", cx, cy, kBodyBold, ink);
      break;
    case kPadBack:  // a chevron
      d.drawWideLine(cx + 3, cy - 8, cx - 5, cy, 1.6f, ink);
      d.drawWideLine(cx - 5, cy, cx + 3, cy + 8, 1.6f, ink);
      break;
  }
}

/** The name so far, the character being cycled in a highlight, a cursor; the end stays in view. */
void drawPadField(const Keypad& p) {
  auto& d = g();
  const int fx = 48, fy = 4, fw = 266, fh = 34, mid = fy + fh / 2;
  outlined(fx, fy, fw, fh, 10, p.problem ? kBad : kAccent, kCard);
  const size_t len = strlen(p.value);
  const bool composing = p.active != kPadNone && len > 0;
  char committed[kMaxNameChars + 1];
  strlcpy(committed, p.value, composing ? len : len + 1);  // all but the character being cycled
  const char shown[2] = {composing ? (p.value[len - 1] == ' ' ? '_' : p.value[len - 1]) : '\0', '\0'};
  const int tw = *committed ? widthOf(committed, kLarge) : 0;
  const int cw = composing ? widthOf(shown, kLarge) + 6 : 0;
  const int x0 = fx + 10 - max(0, tw + cw - (fw - 24));
  d.setClipRect(fx + 4, fy + 2, fw - 8, fh - 4);
  if (!len) text(p.placeholder, fx + 16, mid, kBody, kInk3, middle_left);
  if (*committed) text(committed, x0, mid, kLarge, kInk, middle_left);
  if (composing) {
    d.fillSmoothRoundRect(x0 + tw + 1, fy + 7, cw, fh - 14, 4, kAccent);
    text(shown, x0 + tw + 1 + cw / 2, mid, kLarge, kBg);
  }
  d.fillRect(len ? x0 + tw + cw + 3 : fx + 10, fy + 8, 2, fh - 16, kAccent);
  d.clearClipRect();
}

/** The characters of the key being tapped (the current one lit) and the time left to pick; else a hint. */
void drawPadStrip(const Keypad& p) {
  auto& d = g();
  d.fillRect(0, kStripTop, W, kStripH, kBg);
  const int cy = kStripTop + 12;
  if (p.active == kPadNone) {
    text(p.problem ? p.problem : "Tap a key again for its next letter", 160, cy, kBody, p.problem ? kBad : kInk3);
    return;
  }
  const char* grp = p.group(p.active);
  const int n = min((int)strlen(grp), 8);
  char labels[8][6];
  int widths[8], total = 0;
  for (int i = 0; i < n; i++) {
    if (grp[i] == ' ') strlcpy(labels[i], "space", sizeof(labels[i]));
    else labels[i][0] = p.cased(grp[i]), labels[i][1] = 0;
    widths[i] = widthOf(labels[i], kBodyBold) + 14;
    total += widths[i] + (i ? 6 : 0);
  }
  int x = (W - total) / 2;
  for (int i = 0; i < n; i++) {
    const bool cur = i == p.cycle;
    d.fillSmoothRoundRect(x, cy - 10, widths[i], 21, 6, cur ? kAccent : kCard);
    text(labels[i], x + widths[i] / 2, cy, kBodyBold, cur ? kBg : kInk2);
    x += widths[i] + 6;
  }
  const uint32_t left = kCommitMs - min(kCommitMs, (uint32_t)(millis() - p.lastTap));
  const int bw = (int)(120 * left / kCommitMs);
  if (bw > 0) d.fillRect(160 - bw / 2, kStripTop + kStripH - 4, bw, 2, kAccent);
}

void drawKeypad(const Keypad& p) {
  clear();
  drawPadField(p);
  drawPadStrip(p);
  for (int k = 0; k < kPadKeys; k++) drawPadKey(p, k);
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

bool editText(const char* placeholder, char* value, size_t capacity, const std::function<const char*(const char*)>& check) {
  Keypad p;
  p.placeholder = placeholder;
  p.value = value;
  p.limit = min(capacity - 1, (size_t)kMaxNameChars);
  value[p.limit] = 0;
  p.letterCase = value[0] ? Case::kLower : Case::kOnce;  // a new name starts with a capital
  int held = kPadNone;
  uint32_t heldAt = 0, repeatedAt = 0, litAt = 0, stripAt = 0;
  // The keypad uses the whole screen, so the bottom strip stops being the A/B/C buttons until it
  // closes. The circles below the screen still are: [A] cancels, [C] is Done.
  // Switch only with no finger on the screen: a finger still on the Teach label (or, at the end, on
  // Done, which sits over [C]) would otherwise land as a key press or a button press on the next screen.
  auto untilReleased = [] {
    do {
      M5.update();
      M5.delay(5);
    } while (M5.Touch.getCount() > 0);
  };
  untilReleased();
  M5.setTouchButtonHeight(0);
  auto finish = [&](bool done) {
    M5.Power.setVibration(0);
    buzzUntil = 0;
    untilReleased();
    M5.setTouchButtonHeight(H - kBottom);
    M5.update();  // let the buttons see the strip as released before the next screen reads them
    return done;
  };
  auto commit = [&] {
    if (p.active == kPadNone) return;
    p.active = kPadNone;
    if (p.letterCase == Case::kOnce) p.letterCase = Case::kLower;
  };
  auto tryDone = [&] {
    commit();
    size_t len = strlen(value), lead = 0;
    while (len && value[len - 1] == ' ') value[--len] = 0;
    while (value[lead] == ' ') lead++;
    memmove(value, value + lead, len - lead + 1);
    p.problem = !*value ? "type a name first" : check ? check(value) : nullptr;
    if (p.problem) buzz(true);
    return !p.problem;
  };
  // A key: 1 = done, -1 = back, 0 = keep typing.
  auto press = [&](int key, uint32_t now) {
    const size_t len = strlen(value);
    p.problem = nullptr;
    if (key < 12) {
      const char* grp = p.group(key);
      if (key == p.active && now - p.lastTap < kCommitMs) {
        p.cycle = (p.cycle + 1) % strlen(grp);
        value[len - 1] = p.cased(grp[p.cycle]);
      } else {
        commit();
        if (len >= p.limit) {
          buzz(true);
          return 0;
        }
        p.active = key;
        p.cycle = 0;
        value[len] = p.cased(grp[0]);
        value[len + 1] = 0;
      }
      p.lastTap = now;
    } else if (key == kPadBackspace) {
      if (len) value[len - 1] = 0;
      p.active = kPadNone;
      if (len <= 1) p.letterCase = Case::kOnce;
    } else if (key == kPadShift) {  // tap: next letter capital; double-tap: caps lock; tap again: lower
      if (p.symbols) return 0;
      if (p.letterCase == Case::kOnce && now - p.lastShiftTap < 400) p.letterCase = Case::kCaps;
      else p.letterCase = p.letterCase == Case::kLower ? Case::kOnce : Case::kLower;
      p.lastShiftTap = now;
      if (p.active != kPadNone) value[len - 1] = p.cased(p.group(p.active)[p.cycle]);
    } else if (key == kPadMode) {
      commit();
      p.symbols = !p.symbols;
    } else if (key == kPadDone) {
      return tryDone() ? 1 : 0;
    } else if (key == kPadBack) {
      return -1;
    }
    if (!p.problem) buzz();
    return 0;
  };
  drawKeypad(p);
  while (true) {
    M5.update();
    buzzTick();
    const uint32_t now = millis();
    if (M5.BtnA.wasPressed()) return finish(false);
    if (M5.BtnC.wasPressed()) {
      if (tryDone()) return finish(true);
      drawKeypad(p);
    }
    if (M5.Touch.getCount() > 0) {
      const auto& t = M5.Touch.getDetail(0);
      if (t.wasPressed()) {
        const int key = padHit(t.x, t.y);
        if (key != kPadNone) {
          const int result = press(key, now);
          if (result) return finish(result > 0);
          p.lit = held = key;
          litAt = heldAt = repeatedAt = now;
          drawKeypad(p);
        }
      } else if (t.isPressed() && held == kPadBackspace && now - heldAt > 450 && now - repeatedAt > 70) {
        press(kPadBackspace, now);  // hold backspace to keep deleting
        repeatedAt = litAt = now;
        drawKeypad(p);
      }
    } else {
      held = kPadNone;
    }
    if (p.active != kPadNone && now - p.lastTap >= kCommitMs) {
      commit();  // the letter is chosen
      drawKeypad(p);
    } else if (p.active != kPadNone && now - stripAt >= 50) {
      stripAt = now;
      drawPadStrip(p);
      pushRegion(0, kStripTop, W, kStripH);
    }
    if (p.lit != kPadNone && held == kPadNone && now - litAt > 90) {
      p.lit = kPadNone;
      drawKeypad(p);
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
    "sample-home empty nowords listening thinking recognized notsure ambiguous keyboard keyboard-new symbols taken takes quiet redo similar full saved saved-many words actions delete";

bool preview(const char* name) {
  const String s(name);
  if (s == "keyboard" || s == "keyboard-new" || s == "symbols" || s == "taken") {
    static char value[kMaxNameChars + 1];
    Keypad p;
    p.value = value;
    p.limit = kMaxNameChars;
    p.placeholder = "Name the new word";
    value[0] = 0;
    if (s == "keyboard") strlcpy(value, "Jabba-dab", sizeof(value)), p.active = 1, p.cycle = 1, p.lastTap = millis() - 300;  // cycling a-b-c
    if (s == "keyboard-new") p.letterCase = Case::kOnce;
    if (s == "symbols") strlcpy(value, "Lamp", sizeof(value)), p.symbols = true;
    if (s == "taken") strlcpy(value, "Tower fan", sizeof(value)), p.problem = "already taught";
    drawKeypad(p);
    return true;
  }
  if (s == "sample-home") home(kSampleWords, 6);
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
