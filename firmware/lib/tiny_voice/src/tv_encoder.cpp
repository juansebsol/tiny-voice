// See tv_encoder.h. Every line here has a twin in src/device/engine.ts.
#include "tv_encoder.h"

#include <math.h>

namespace tv {

namespace {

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

void runLayer(const ConvLayer& l, const int8_t* in, int8_t* out) {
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
