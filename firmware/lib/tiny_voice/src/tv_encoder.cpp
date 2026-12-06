// See tv_encoder.h. The arithmetic matches src/device/engine.ts exactly; runLayer orders its
// loops for speed on the ESP32, which changes nothing in the results: the integer sums are exact
// in any order (no overflow: at most 1,152 terms of 255 x 127), and skipped zero inputs add 0.
// npm run device:test checks the embeddings bit for bit.
#include "tv_encoder.h"

#include <math.h>

namespace tv {

namespace {

// One int32 accumulator per output channel of the position being computed (512 bytes of stack).
constexpr int kMaxChannels = 128;

inline int8_t clampI8(int32_t v) { return (int8_t)(v < -128 ? -128 : v > 127 ? 127 : v); }

// int32 accumulator -> int8: floor(acc * M + 0.5) + zeroPoint, in float32 (two separate roundings).
inline int8_t requantize(int32_t acc, float multiplier, int32_t zeroPoint) {
  const float scaled = (float)acc * multiplier;
  return clampI8((int32_t)floorf(scaled + 0.5f) + zeroPoint);
}

// Features (dB codes) -> int8 model input. Mirrors normalizeF32 + quantizeInput.
void quantizeInput(const uint8_t* features, int8_t* out) {
  float ref = -INFINITY;
  for (int t = 0; t < kFrames; t++) {
    float sum = 0.0f;
    for (int m = 0; m < kMelBins; m++) sum = sum + ((float)features[t * kMelBins + m] * 0.5f + kDbFloor);
    const float mean = sum / (float)kMelBins;
    if (mean > ref) ref = mean;
  }
  for (int i = 0; i < kFeatureSize; i++) {
    const float db = (float)features[i] * 0.5f + kDbFloor;
    float x = (db - ref) / kModelScaleDb;
    if (x < kModelFloor) x = kModelFloor;
    const float scaled = x / kInputScale;
    out[i] = clampI8((int32_t)floorf(scaled + 0.5f) + kInputZeroPoint);
  }
}

// Straightforward loops, one output value at a time: the shape of engine.ts. Used for layers wider
// than kMaxChannels (none in the current model).
void runLayerReference(const ConvLayer& l, const int8_t* in, int8_t* out) {
  const int32_t zIn = l.inZeroPoint;
  if (l.kind == LayerKind::kPointwise) {
    const int positions = l.outH * l.outW;
    for (int p = 0; p < positions; p++) {
      const int8_t* x = in + p * l.inC;
      for (int oc = 0; oc < l.outC; oc++) {
        int32_t acc = l.bias[oc];
        const int8_t* w = l.weights + oc;
        for (int ic = 0; ic < l.inC; ic++) acc += (x[ic] - zIn) * w[ic * l.outC];
        out[p * l.outC + oc] = requantize(acc, l.multiplier[oc], l.outZeroPoint);
      }
    }
    return;
  }
  for (int oy = 0; oy < l.outH; oy++) {
    for (int ox = 0; ox < l.outW; ox++) {
      for (int oc = 0; oc < l.outC; oc++) {
        int32_t acc = l.bias[oc];
        for (int ky = 0; ky < l.kernelH; ky++) {
          const int iy = oy * l.strideH - l.padTop + ky;
          if (iy < 0 || iy >= l.inH) continue;  // padding is real 0, i.e. (q - z) = 0
          for (int kx = 0; kx < l.kernelW; kx++) {
            const int ix = ox * l.strideW - l.padLeft + kx;
            if (ix < 0 || ix >= l.inW) continue;
            const int8_t* x = in + (iy * l.inW + ix) * l.inC;
            if (l.kind == LayerKind::kDepthwise) {
              acc += (x[oc] - zIn) * l.weights[(ky * l.kernelW + kx) * l.inC + oc];
            } else {
              const int8_t* w = l.weights + ((ky * l.kernelW + kx) * l.inC) * l.outC + oc;
              for (int ic = 0; ic < l.inC; ic++) acc += (x[ic] - zIn) * w[ic * l.outC];
            }
          }
        }
        out[(oy * l.outW + ox) * l.outC + oc] = requantize(acc, l.multiplier[oc], l.outZeroPoint);
      }
    }
  }
}

// The same results, computed one output POSITION at a time: every kernel tap is bounds-checked once
// and then updates all output channels together, reading weights in a straight line (they are stored
// with the output channel last). Inputs at the zero point contribute nothing and are skipped; after a
// ReLU most of them are. On the Core2 (240 MHz) the first layer went from 434 to 74 ms and the whole
// encoder from 665 to 187 ms per clip (bench, DEVICE.md §7).
void runLayer(const ConvLayer& l, const int8_t* in, int8_t* out) {
  if (l.outC > kMaxChannels) return runLayerReference(l, in, out);
  const int32_t zIn = l.inZeroPoint;
  const int inC = l.inC, outC = l.outC;
  int32_t acc[kMaxChannels];
  for (int oy = 0; oy < l.outH; oy++) {
    for (int ox = 0; ox < l.outW; ox++) {
      for (int c = 0; c < outC; c++) acc[c] = l.bias[c];
      if (l.kind == LayerKind::kPointwise) {  // 1x1, stride 1: same position in the input
        const int8_t* x = in + (oy * l.inW + ox) * inC;
        for (int ic = 0; ic < inC; ic++) {
          const int32_t v = x[ic] - zIn;
          if (v == 0) continue;
          const int8_t* w = l.weights + ic * outC;
          for (int c = 0; c < outC; c++) acc[c] += v * w[c];
        }
      } else {
        for (int ky = 0; ky < l.kernelH; ky++) {
          const int iy = oy * l.strideH - l.padTop + ky;
          if (iy < 0 || iy >= l.inH) continue;  // padding is real 0, i.e. (q - z) = 0
          for (int kx = 0; kx < l.kernelW; kx++) {
            const int ix = ox * l.strideW - l.padLeft + kx;
            if (ix < 0 || ix >= l.inW) continue;
            const int8_t* x = in + (iy * l.inW + ix) * inC;
            const int tap = ky * l.kernelW + kx;
            if (l.kind == LayerKind::kDepthwise) {  // channel c only sees input channel c
              const int8_t* w = l.weights + tap * inC;
              for (int c = 0; c < outC; c++) acc[c] += (x[c] - zIn) * w[c];
            } else {
              for (int ic = 0; ic < inC; ic++) {
                const int32_t v = x[ic] - zIn;
                if (v == 0) continue;
                const int8_t* w = l.weights + (tap * inC + ic) * outC;
                for (int c = 0; c < outC; c++) acc[c] += v * w[c];
              }
            }
          }
        }
      }
      int8_t* o = out + (oy * l.outW + ox) * outC;
      for (int c = 0; c < outC; c++) o[c] = requantize(acc[c], l.multiplier[c], l.outZeroPoint);
    }
  }
}

void head(const int8_t* act, float* embedding) {
  const ConvLayer& last = kLayers[kLayerCount - 1];
  float pooled[kPooledChannels];
  for (int c = 0; c < kPooledChannels; c++) {
    int32_t sum = 0;
    for (int p = 0; p < kPooledPositions; p++) sum += act[p * kPooledChannels + c] - last.outZeroPoint;
    pooled[c] = (float)sum * kPoolScale;
  }
  float ss = 0.0f;
  for (int c = 0; c < kEmbeddingDim; c++) {
    float acc = 0.0f;
    for (int k = 0; k < kPooledChannels; k++) acc = acc + pooled[k] * (float)kHeadWeights[k * kEmbeddingDim + c];
    const float y = acc * kHeadScales[c] + kHeadBias[c];
    embedding[c] = y;
    ss = ss + y * y;
  }
  const float norm = sqrtf(ss + 1e-12f);
  for (int c = 0; c < kEmbeddingDim; c++) embedding[c] = embedding[c] / norm;
}

}  // namespace

void embedTimed(const uint8_t* features, float* embedding, EncoderScratch* scratch, EncoderTiming* timing, uint32_t (*micros)()) {
  int8_t* in = scratch->a;
  int8_t* out = scratch->b;
  quantizeInput(features, in);
  for (int i = 0; i < kLayerCount; i++) {
    const uint32_t t0 = micros ? micros() : 0;
    runLayer(kLayers[i], in, out);
    if (timing && micros) timing->layerMicros[i] = micros() - t0;
    int8_t* tmp = in;
    in = out;
    out = tmp;
  }
  const uint32_t t0 = micros ? micros() : 0;
  head(in, embedding);
  if (timing && micros) timing->headMicros = micros() - t0;
}

void embed(const uint8_t* features, float* embedding, EncoderScratch* scratch) {
  embedTimed(features, embedding, scratch, nullptr, nullptr);
}

}  // namespace tv
