// tiny-voice acoustic encoder: uint8 log-Mel features -> 64-number unit-length embedding.
//
// Integer inference with int8 weights and activations and int32 accumulators,
// float32 requantisation, pooling, head and L2 norm. It mirrors
// src/device/engine.ts operation for operation, and host_test.cpp checks the
// output bit for bit. Compile with -ffp-contract=off: a fused multiply-add
// rounds differently and breaks bit-exactness.
#pragma once
#include <stdint.h>

#include "tv_frontend.h"
#include "tv_model_data.h"

namespace tv {

// Two ping-pong activation buffers (int8). About 2 x 32 KB: give it internal RAM if you can.
struct EncoderScratch {
  int8_t a[kLargestActivation];
  int8_t b[kLargestActivation];
};

// features: kFeatureSize bytes from logMelU8. embedding: kEmbeddingDim floats, unit length.
void embed(const uint8_t* features, float* embedding, EncoderScratch* scratch);

// Optional per-stage timing hook (microseconds), filled when non-null.
struct EncoderTiming {
  uint32_t layerMicros[kLayerCount];
  uint32_t headMicros;
};
void embedTimed(const uint8_t* features, float* embedding, EncoderScratch* scratch, EncoderTiming* timing, uint32_t (*micros)());

}  // namespace tv
