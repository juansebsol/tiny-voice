// See tv_matcher.h.
#include "tv_matcher.h"

#include <math.h>

namespace tv {

float dot(const float* a, const float* b) {
  float s = 0.0f;
  for (int d = 0; d < kEmbeddingDim; d++) s += a[d] * b[d];
  return s;
}

static void normalize(float* v) {
  float s = 0.0f;
  for (int d = 0; d < kEmbeddingDim; d++) s += v[d] * v[d];
  const float inv = 1.0f / sqrtf(s + 1e-12f);
  for (int d = 0; d < kEmbeddingDim; d++) v[d] *= inv;
}

void buildPrototype(const float* embeddings, int count, float* prototype) {
  for (int d = 0; d < kEmbeddingDim; d++) prototype[d] = 0.0f;
  for (int i = 0; i < count; i++)
    for (int d = 0; d < kEmbeddingDim; d++) prototype[d] += embeddings[i * kEmbeddingDim + d];
  normalize(prototype);
}

const char* reasonName(Reason r) {
  switch (r) {
    case Reason::kOk: return "ok";
    case Reason::kLowSimilarity: return "low-similarity";
    case Reason::kAmbiguous: return "ambiguous";
    case Reason::kEmptyVocabulary: return "empty-vocabulary";
  }
  return "?";
}

Decision decide(const float* scores, int count, float threshold, float minMargin) {
  if (count <= 0) return {false, -1, 0.0f, 0.0f, Reason::kEmptyVocabulary};
  int best = 0;
  int second = -1;
  for (int i = 1; i < count; i++) {
    if (scores[i] > scores[best]) {
      second = best;
      best = i;
    } else if (second < 0 || scores[i] > scores[second]) {
      second = i;
    }
  }
  const float score = scores[best];
  const float margin = second < 0 ? score + 1.0f : score - scores[second];
  if (score < threshold) return {false, best, score, margin, Reason::kLowSimilarity};
  if (margin < minMargin) return {false, best, score, margin, Reason::kAmbiguous};
  return {true, best, score, margin, Reason::kOk};
}

void takeConsistency(const float* embeddings, int count, float* consistency) {
  float others[kEmbeddingDim];
  for (int i = 0; i < count; i++) {
    for (int d = 0; d < kEmbeddingDim; d++) others[d] = 0.0f;
    for (int j = 0; j < count; j++) {
      if (j == i) continue;
      for (int d = 0; d < kEmbeddingDim; d++) others[d] += embeddings[j * kEmbeddingDim + d];
    }
    normalize(others);
    consistency[i] = dot(embeddings + i * kEmbeddingDim, others);
  }
}

}  // namespace tv
