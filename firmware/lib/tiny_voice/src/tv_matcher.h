// tiny-voice enrolment and matching: the C++ port of src/fewshot/matcher.ts.
//
// No neural-network weights change here. Enrolling a word averages its
// recordings' embeddings into one prototype; recognising compares a new
// embedding with every prototype and either names the best match or answers
// "unknown". It never guesses.
#pragma once
#include <stdint.h>

#include "tv_model_data.h"

namespace tv {

float dot(const float* a, const float* b);

// prototype = normalise(mean of `count` embeddings stored back to back).
void buildPrototype(const float* embeddings, int count, float* prototype);

enum class Reason : uint8_t { kOk, kLowSimilarity, kAmbiguous, kEmptyVocabulary };
const char* reasonName(Reason r);

struct Decision {
  bool recognized;
  int index;     // best-matching entry (also set when rejected, for diagnostics); -1 if none
  float score;   // cosine similarity of the best match
  float margin;  // best minus second best
  Reason reason;
};

// Accept the best match only if score >= threshold AND it beats the runner-up by >= minMargin.
Decision decide(const float* scores, int count, float threshold, float minMargin);

// Enrolment quality: for each take, the cosine similarity to the prototype of the
// OTHER takes. A take far below the rest (a cough, a different word, clipping) should be re-recorded.
void takeConsistency(const float* embeddings, int count, float* consistency);

}  // namespace tv
