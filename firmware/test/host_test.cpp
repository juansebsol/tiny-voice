// Host test for the tiny-voice C++ engine: compiled with clang on the Mac by
// `npm run device:test`, checked against golden vectors that `npm run device:export`
// generates from the TypeScript reference (src/device/engine.ts, src/features/logmel.ts).
//
//   encoder:   features -> embedding must match TypeScript BIT FOR BIT
//   front end: audio -> features within 1 step (0.5 dB) on < 1% of values
//              (TypeScript computes in float64, the device in float32)
//   matcher, vocabulary storage and window selection: behaviour checks
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "golden_data.h"
#include "tiny_voice.h"

static int failures = 0;
static int checks = 0;
#define CHECK(cond, ...)                  \
  do {                                    \
    checks++;                             \
    if (!(cond)) {                        \
      failures++;                         \
      std::printf("  FAIL: " __VA_ARGS__); \
      std::printf("\n");                  \
    }                                     \
  } while (0)

static float cosine(const float* a, const float* b, int n) {
  double ab = 0, aa = 0, bb = 0;
  for (int i = 0; i < n; i++) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return (float)(ab / std::sqrt(aa * bb));
}

static void fromBits(const uint32_t* bits, float* out, int n) { std::memcpy(out, bits, n * sizeof(float)); }

int main() {
  static_assert(kGoldenFeatureSize == tv::kFeatureSize, "feature size mismatch");
  static_assert(kGoldenEmbeddingDim == tv::kEmbeddingDim, "embedding size mismatch");
  static tv::EncoderScratch scratch;
  float embedding[tv::kEmbeddingDim];
  float expected[tv::kEmbeddingDim];

  std::printf("tiny-voice host test — model %s, %d int8 layers, %d weight bytes\n", tv::kModelName, tv::kLayerCount, tv::kModelWeightBytes);

  // 1. Encoder: bit-exact against the TypeScript reference engine.
  std::printf("\n[encoder] %d clips, features -> embedding, bit-exact\n", kGoldenEncoderCases);
  for (int c = 0; c < kGoldenEncoderCases; c++) {
    tv::embed(kEncoderFeatures[c], embedding, &scratch);
    uint32_t got[tv::kEmbeddingDim];
    std::memcpy(got, embedding, sizeof(got));
    int differing = 0;
    for (int d = 0; d < tv::kEmbeddingDim; d++) differing += got[d] != kEncoderExpectedBits[c][d];
    fromBits(kEncoderExpectedBits[c], expected, tv::kEmbeddingDim);
    std::printf("  %-34s %s (cosine %.9f)\n", kEncoderLabels[c], differing ? "DIFFERS" : "identical", cosine(embedding, expected, tv::kEmbeddingDim));
    CHECK(differing == 0, "%s: %d of %d embedding values differ from TypeScript", kEncoderLabels[c], differing, tv::kEmbeddingDim);
  }

  // 2. Front end: float32 (device) vs float64 (TypeScript), then the whole chain.
  std::printf("\n[front end] %d signals, audio -> features (tolerance: 1 step on < 1%% of values)\n", kGoldenFrontendCases);
  static uint8_t features[tv::kFeatureSize];
  for (int c = 0; c < kGoldenFrontendCases; c++) {
    tv::logMelU8(kFrontendAudio[c], kGoldenAudioSamples, features);
    int mismatches = 0;
    int maxDiff = 0;
    for (int i = 0; i < tv::kFeatureSize; i++) {
      const int diff = std::abs((int)features[i] - (int)kFrontendExpected[c][i]);
      mismatches += diff != 0;
      if (diff > maxDiff) maxDiff = diff;
    }
    tv::embed(features, embedding, &scratch);
    fromBits(kChainExpectedBits[c], expected, tv::kEmbeddingDim);
    const float chain = cosine(embedding, expected, tv::kEmbeddingDim);
    std::printf("  %-28s %4d/%d codes differ (max %d) | whole chain embedding cosine %.6f\n", kFrontendNames[c], mismatches, tv::kFeatureSize, maxDiff, chain);
    CHECK(maxDiff <= 1, "%s: a feature differs by %d steps", kFrontendNames[c], maxDiff);
    CHECK(mismatches * 100 < tv::kFeatureSize, "%s: %d codes differ (more than 1%%)", kFrontendNames[c], mismatches);
    CHECK(chain > 0.999f, "%s: chain embedding cosine %.6f", kFrontendNames[c], chain);
  }

  // 3. Matcher decision rule (same cases as test/fewshot.test.ts).
  std::printf("\n[matcher]\n");
  {
    const float a[] = {0.9f, 0.5f, 0.2f};
    CHECK(tv::decide(a, 3, 0.7f, 0.1f).recognized && tv::decide(a, 3, 0.7f, 0.1f).index == 0, "clear winner should be recognised");
    const float b[] = {0.6f, 0.5f};
    CHECK(tv::decide(b, 2, 0.7f, 0.1f).reason == tv::Reason::kLowSimilarity, "below threshold should be low-similarity");
    const float c[] = {0.82f, 0.8f};
    CHECK(tv::decide(c, 2, 0.7f, 0.1f).reason == tv::Reason::kAmbiguous, "two close names should be ambiguous");
    CHECK(tv::decide(nullptr, 0, 0.7f, 0.1f).reason == tv::Reason::kEmptyVocabulary, "empty vocabulary");
    const float d[] = {0.75f};
    CHECK(tv::decide(d, 1, 0.7f, 0.1f).recognized, "single word above threshold should be recognised");
    // Consistency: four similar takes and one outlier.
    float takes[5 * tv::kEmbeddingDim] = {};
    for (int t = 0; t < 5; t++) {
      takes[t * tv::kEmbeddingDim + (t == 4 ? 1 : 0)] = 1.0f;
      takes[t * tv::kEmbeddingDim + 2] = 0.1f * t;
    }
    float consistency[5];
    tv::takeConsistency(takes, 5, consistency);
    CHECK(consistency[4] < 0.5f && consistency[0] > 0.9f, "outlier take should stand out (%.2f vs %.2f)", consistency[4], consistency[0]);
    std::printf("  decision rule and take-consistency checks done\n");
  }

  // 4. Vocabulary: enrol from real embeddings, match, persist, reject corruption.
  std::printf("\n[vocabulary]\n");
  {
    tv::Vocabulary vocab;
    float protoA[tv::kEmbeddingDim], protoB[tv::kEmbeddingDim];
    tv::embed(kEncoderFeatures[0], protoA, &scratch);
    tv::embed(kEncoderFeatures[1], protoB, &scratch);
    CHECK(vocab.put("device_004", "Jabba-dabba", protoA, 5) == 0, "put first entry");
    CHECK(vocab.put("device_007", "Tower fan", protoB, 5) == 1, "put second entry");
    CHECK(vocab.put("device_004", "Jabba-dabba", protoA, 5) == 0, "same id replaces, not duplicates");
    const tv::Decision m = vocab.match(protoA, tv::kDefaultThreshold, tv::kDefaultMargin);
    CHECK(m.recognized && m.index == 0, "an enrolled prototype must match itself");
    static uint8_t blob[8192];
    const size_t n = vocab.serialize(blob, sizeof(blob));
    CHECK(n == tv::Vocabulary::serializedSize(2), "serialized size");
    tv::Vocabulary restored;
    CHECK(restored.deserialize(blob, n) && restored.size() == 2 && std::strcmp(restored.at(1).name, "Tower fan") == 0, "round trip");
    blob[n - 1] ^= 0x5a;  // corrupt one byte
    tv::Vocabulary corrupted;
    CHECK(!corrupted.deserialize(blob, n) && corrupted.size() == 0, "corrupted blob must be rejected");
    CHECK(vocab.remove("device_004") && vocab.size() == 1 && vocab.find("device_007") == 0, "remove");
    std::printf("  put/replace/match/serialize/corruption/remove checks done (blob %zu bytes for 2 names)\n", n);
  }

  // 5. Window selection: the loud part of a 1.5 s recording lands inside the chosen 1 s window.
  std::printf("\n[window]\n");
  {
    static int16_t audio[24000];
    for (int i = 0; i < 24000; i++) audio[i] = (i >= 15000 && i < 21000) ? (int16_t)(8000 * std::sin(i * 0.3)) : 3;
    const size_t start = tv::loudestWindowStart(audio, 24000);
    CHECK(start <= 15000 && start + tv::kClipSamples >= 21000, "burst 15000..21000 must fit in window starting at %zu", start);
    std::printf("  burst at 0.94-1.31 s -> window starts at %.2f s\n", start / 16000.0);
  }

  // 6. Host timing (for information only; the ESP32 is measured on the device).
  {
    const int reps = 50;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) tv::logMelU8(kFrontendAudio[0], kGoldenAudioSamples, features);
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; r++) tv::embed(kEncoderFeatures[0], embedding, &scratch);
    auto t2 = std::chrono::steady_clock::now();
    std::printf("\n[timing on this Mac] front end %.2f ms, encoder %.2f ms per 1 s clip\n",
                std::chrono::duration<double, std::milli>(t1 - t0).count() / reps, std::chrono::duration<double, std::milli>(t2 - t1).count() / reps);
  }

  std::printf("\n%d checks, %d failed\n", checks, failures);
  return failures ? 1 : 0;
}
