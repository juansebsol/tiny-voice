// tiny-voice front end: 16 kHz int16 audio -> 49 x 40 uint8 log-Mel features.
//
// The C++ port of src/features/logmel.ts (feature spec "logmel-v1"). The tables
// (Hann window, Mel filters, FFT twiddles) are generated from the TypeScript
// spec into tv_frontend_tables.cpp, so both sides use identical constants.
// TypeScript computes in float64 and the device in float32; after rounding to
// 0.5 dB steps the outputs agree except for rare off-by-one codes (checked by
// firmware/test/host_test.cpp).
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace tv {

constexpr int kSampleRate = 16000;
constexpr int kClipSamples = 16000;  // the encoder sees exactly 1.0 s
constexpr int kFrameLength = 480;    // 30 ms
constexpr int kFrameStep = 320;      // 20 ms
constexpr int kFftSize = 512;
constexpr int kMelBins = 40;
constexpr int kFrames = 1 + (kClipSamples - kFrameLength) / kFrameStep;  // 49
constexpr int kFeatureSize = kFrames * kMelBins;                          // 1960
constexpr float kDbFloor = -110.0f;
constexpr float kDbMax = 17.5f;  // kDbFloor + 255 / 2
constexpr float kModelScaleDb = 20.0f;
constexpr float kModelFloor = -4.0f;

extern const float kHann[kFrameLength];
extern const float kPowerScale;
extern const float kTwiddleCos[kFftSize / 2];
extern const float kTwiddleSin[kFftSize / 2];
extern const uint16_t kMelStart[kMelBins];
extern const uint16_t kMelLength[kMelBins];
extern const float kMelWeights[];

// One clip (up to kClipSamples samples; shorter input is zero-padded) -> kFeatureSize bytes.
// Not re-entrant (uses static FFT buffers, keeping the stack small).
void logMelU8(const int16_t* audio, size_t samples, uint8_t* features);

// Push-to-talk records a little more than 1 s. Returns the start of the 1 s window
// with the most energy (searched in 20 ms steps), so the word sits inside the
// window the way it does in the training clips.
size_t loudestWindowStart(const int16_t* audio, size_t samples);

}  // namespace tv
