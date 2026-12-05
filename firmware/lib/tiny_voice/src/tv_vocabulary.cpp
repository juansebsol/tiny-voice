// See tv_vocabulary.h.
#include "tv_vocabulary.h"

#include <string.h>

namespace tv {

namespace {

constexpr uint32_t kMagic = 0x31565654;  // "TVV1"
constexpr uint16_t kFormat = 1;

struct BlobHeader {
  uint32_t magic;
  uint16_t format;
  uint16_t embeddingDim;  // a vocabulary from a different model must not load
  uint32_t count;
  uint32_t checksum;      // FNV-1a over the entries
};

uint32_t fnv1a(const uint8_t* data, size_t length) {
  uint32_t h = 2166136261u;
  for (size_t i = 0; i < length; i++) {
    h ^= data[i];
    h *= 16777619u;
  }
  return h;
}

void copyText(char* dst, const char* src, size_t capacity) {
  size_t n = 0;
  if (src)
    for (; n + 1 < capacity && src[n]; n++) dst[n] = src[n];
  memset(dst + n, 0, capacity - n);
}

}  // namespace

int Vocabulary::find(const char* id) const {
  for (int i = 0; i < count_; i++)
    if (strncmp(entries_[i].id, id, kMaxIdLength) == 0) return i;
  return -1;
}

int Vocabulary::put(const char* id, const char* name, const float* prototype, uint8_t takes) {
  int i = find(id);
  if (i < 0) {
    if (count_ >= kMaxEntries) return -1;
    i = count_++;
  }
  Entry& e = entries_[i];
  copyText(e.id, id, kMaxIdLength);
  copyText(e.name, name, kMaxNameLength);
  memcpy(e.prototype, prototype, sizeof(e.prototype));
  e.takes = takes;
  return i;
}

bool Vocabulary::remove(const char* id) {
  const int i = find(id);
  if (i < 0) return false;
  for (int j = i; j + 1 < count_; j++) entries_[j] = entries_[j + 1];
  count_--;
  return true;
}

void Vocabulary::score(const float* embedding, float* scores) const {
  for (int i = 0; i < count_; i++) scores[i] = dot(embedding, entries_[i].prototype);
}

Decision Vocabulary::match(const float* embedding, float threshold, float minMargin, float* scoresOut) const {
  float local[kMaxEntries];
  float* scores = scoresOut ? scoresOut : local;
  score(embedding, scores);
  return decide(scores, count_, threshold, minMargin);
}

int Vocabulary::closest(const float* prototype, float* similarity, const char* excludeId) const {
  int best = -1;
  float bestScore = -2.0f;
  for (int i = 0; i < count_; i++) {
    if (excludeId && strncmp(entries_[i].id, excludeId, kMaxIdLength) == 0) continue;
    const float s = dot(prototype, entries_[i].prototype);
    if (s > bestScore) {
      bestScore = s;
      best = i;
    }
  }
  if (similarity) *similarity = bestScore;
  return best;
}

static_assert(sizeof(BlobHeader) == Vocabulary::kBlobHeaderSize, "blob header layout");

size_t Vocabulary::serialize(uint8_t* out, size_t capacity) const {
  const size_t need = serializedSize(count_);
  if (capacity < need) return 0;
  BlobHeader h{kMagic, kFormat, (uint16_t)kEmbeddingDim, (uint32_t)count_, 0};
  memcpy(out + sizeof(h), entries_, (size_t)count_ * sizeof(Entry));
  h.checksum = fnv1a(out + sizeof(h), (size_t)count_ * sizeof(Entry));
  memcpy(out, &h, sizeof(h));
  return need;
}

bool Vocabulary::deserialize(const uint8_t* data, size_t length) {
  if (length < sizeof(BlobHeader)) return false;
  BlobHeader h;
  memcpy(&h, data, sizeof(h));
  if (h.magic != kMagic || h.format != kFormat || h.embeddingDim != kEmbeddingDim || h.count > (uint32_t)kMaxEntries) return false;
  if (length != serializedSize((int)h.count)) return false;
  if (fnv1a(data + sizeof(h), h.count * sizeof(Entry)) != h.checksum) return false;
  memcpy(entries_, data + sizeof(h), h.count * sizeof(Entry));
  count_ = (int)h.count;
  return true;
}

}  // namespace tv
