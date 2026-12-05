// tiny-voice vocabulary: the enrolled names, independent of where they are stored.
//
// Each entry is a stable device ID (never the display name), a display name and
// one prototype. serialize() and deserialize() turn the whole vocabulary into
// one versioned, checksummed byte blob. The Core2 app keeps that blob in flash
// (NVS), so enrolments survive a restart. A corrupt or incompatible blob is
// rejected rather than half-loaded.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "tv_matcher.h"

namespace tv {

constexpr int kMaxEntries = 32;
constexpr int kMaxIdLength = 16;
constexpr int kMaxNameLength = 32;

struct Entry {
  char id[kMaxIdLength];      // e.g. "device_004": what the application acts on
  char name[kMaxNameLength];  // e.g. "Jabba-dabba": shown on screen
  float prototype[kEmbeddingDim];
  uint8_t takes;              // how many recordings were averaged
};

class Vocabulary {
 public:
  int size() const { return count_; }
  const Entry& at(int i) const { return entries_[i]; }
  int find(const char* id) const;

  // Adds or replaces (same id) an entry. Returns its index, or -1 if full.
  int put(const char* id, const char* name, const float* prototype, uint8_t takes);
  bool remove(const char* id);
  void clear() { count_ = 0; }

  // Cosine similarity of `embedding` to every entry (scores must hold size() floats).
  void score(const float* embedding, float* scores) const;
  Decision match(const float* embedding, float threshold, float minMargin, float* scoresOut = nullptr) const;

  // Most similar existing entry to a new prototype (to warn about confusable names). -1 if empty.
  int closest(const float* prototype, float* similarity, const char* excludeId = nullptr) const;

  static constexpr size_t kBlobHeaderSize = 16;  // magic, format, embedding size, count, checksum
  static constexpr size_t serializedSize(int entries) { return kBlobHeaderSize + (size_t)entries * sizeof(Entry); }
  size_t serialize(uint8_t* out, size_t capacity) const;  // bytes written, 0 if it doesn't fit
  bool deserialize(const uint8_t* data, size_t length);   // false (and unchanged) if invalid

 private:
  Entry entries_[kMaxEntries];
  int count_ = 0;
};

}  // namespace tv
