// See tv_frontend.h. Mirrors melPowerFrames / powerToDb / quantizeDb in src/features/logmel.ts.
#include "tv_frontend.h"

#include <math.h>

namespace tv {

namespace {

constexpr int kSpectrumBins = kFftSize / 2 + 1;
constexpr int kFftBits = 9;  // log2(512)
constexpr float kPowerEps = 1e-11f;  // 10^(kDbFloor / 10)

uint16_t bitReverse(uint16_t i) {
  uint16_t r = 0;
  for (int b = 0; b < kFftBits; b++) r |= ((i >> b) & 1) << (kFftBits - 1 - b);
  return r;
}

// Iterative radix-2 FFT, same structure as fftInPlace in logmel.ts.
void fftInPlace(float* re, float* im) {
  for (int i = 0; i < kFftSize; i++) {
    const int j = bitReverse(i);
    if (j > i) {
      float t = re[i]; re[i] = re[j]; re[j] = t;
      t = im[i]; im[i] = im[j]; im[j] = t;
    }
  }
  for (int size = 2; size <= kFftSize; size *= 2) {
    const int half = size / 2;
    const int step = kFftSize / size;
    for (int start = 0; start < kFftSize; start += size) {
      for (int k = 0; k < half; k++) {
        const float tr = kTwiddleCos[k * step];
        const float ti = kTwiddleSin[k * step];
        const int a = start + k;
        const int b = a + half;
        const float xr = re[b] * tr - im[b] * ti;
        const float xi = re[b] * ti + im[b] * tr;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

}  // namespace

void logMelU8(const int16_t* audio, size_t samples, uint8_t* features) {
  static float re[kFftSize];
  static float im[kFftSize];
  static float power[kSpectrumBins];
  for (int t = 0; t < kFrames; t++) {
    const size_t offset = (size_t)t * kFrameStep;
    for (int n = 0; n < kFftSize; n++) {
      re[n] = 0.0f;
      im[n] = 0.0f;
    }
    for (int n = 0; n < kFrameLength; n++) {
      const size_t i = offset + n;
      re[n] = i < samples ? ((float)audio[i] / 32768.0f) * kHann[n] : 0.0f;
    }
    fftInPlace(re, im);
    for (int k = 0; k < kSpectrumBins; k++) power[k] = (re[k] * re[k] + im[k] * im[k]) * kPowerScale;
    const float* w = kMelWeights;
    for (int m = 0; m < kMelBins; m++) {
      float acc = 0.0f;
      for (int i = 0; i < kMelLength[m]; i++) acc += power[kMelStart[m] + i] * w[i];
      w += kMelLength[m];
      float db = 10.0f * log10f(acc + kPowerEps);
      if (db < kDbFloor) db = kDbFloor;
      if (db > kDbMax) db = kDbMax;
      int q = (int)floorf((db - kDbFloor) * 2.0f + 0.5f);
      features[t * kMelBins + m] = (uint8_t)(q < 0 ? 0 : q > 255 ? 255 : q);
    }
  }
}

size_t loudestWindowStart(const int16_t* audio, size_t samples) {
  if (samples <= (size_t)kClipSamples) return 0;
  // Energy per 20 ms hop, then a sliding sum over one second's worth of hops.
  const size_t hops = samples / kFrameStep;
  const size_t windowHops = kClipSamples / kFrameStep;  // 50
  double best = -1.0;
  double sum = 0.0;
  size_t bestStart = 0;
  // Running sums keep this O(samples).
  static double energy[1024];
  const size_t usable = hops < 1024 ? hops : 1024;
  for (size_t h = 0; h < usable; h++) {
    double e = 0.0;
    for (int n = 0; n < kFrameStep; n++) {
      const double v = audio[h * kFrameStep + n];
      e += v * v;
    }
    energy[h] = e;
  }
  for (size_t h = 0; h < usable; h++) {
    sum += energy[h];
    if (h >= windowHops) sum -= energy[h - windowHops];
    if (h + 1 >= windowHops && sum > best) {
      best = sum;
      bestStart = (h + 1 - windowHops) * kFrameStep;
    }
  }
  if (bestStart + kClipSamples > samples) bestStart = samples - kClipSamples;
  return bestStart;
}

}  // namespace tv
