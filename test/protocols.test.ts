import { test } from "node:test";
import assert from "node:assert/strict";
import type { Clips, ClipIndex } from "../src/corpus/store.ts";
import { FEATURE_SPEC } from "../src/features/logmel.ts";
import { crossSpeakerEpisodes, multiSpeakerEpisodes, sameSpeakerEpisodes, type Episode } from "../src/fewshot/protocols.ts";
import { Rng } from "../src/random.ts";

/** A fake corpus: `speakers` people each say every one of `words` words `reps` times. */
function fakeCorpus(words: number, speakers: number, reps: number): Clips {
  const index: ClipIndex = {
    name: "fake", spec: FEATURE_SPEC, source: "", license: "", created: "",
    words: Array.from({ length: words }, (_, i) => `w${i}`),
    speakers: Array.from({ length: speakers }, (_, i) => `s${i}`),
    word: [], speaker: [], rep: [], split: [], file: [], notes: [],
  };
  for (let s = 0; s < speakers; s++) for (let w = 0; w < words; w++) for (let r = 0; r < reps; r++) {
    index.word.push(w);
    index.speaker.push(s);
    index.rep.push(r);
    index.split.push(0);
    index.file.push(`${w}-${s}-${r}`);
  }
  return { index, data: Buffer.alloc(0), count: index.word.length, features: () => new Uint8Array(0) };
}

function checkCommon(store: Clips, episodes: Episode[], shots: number): void {
  assert.ok(episodes.length > 0);
  for (const ep of episodes) {
    const enrolled = new Set(ep.enroll.flat());
    const vocabWords = ep.enroll.map((rows) => store.index.word[rows[0]]);
    ep.enroll.forEach((rows) => {
      assert.equal(rows.length, shots);
      assert.equal(new Set(rows.map((r) => store.index.word[r])).size, 1, "one word per prototype");
    });
    for (const q of ep.known) {
      assert.ok(!enrolled.has(q.clip), "an enrolment clip is never also a query");
      assert.equal(store.index.word[q.clip], vocabWords[q.word], "known query labelled with its own word");
    }
    for (const u of ep.unknown) assert.ok(!vocabWords.includes(store.index.word[u]), "unknown queries are never enrolled words");
  }
}

test("same-speaker: one person enrols and is queried", () => {
  const store = fakeCorpus(12, 6, 7);
  const episodes = sameSpeakerEpisodes(store, () => true, 5, 10, 2, new Rng(1), 3);
  checkCommon(store, episodes, 5);
  for (const ep of episodes) {
    const people = new Set([...ep.enroll.flat(), ...ep.known.map((q) => q.clip), ...ep.unknown].map((c) => store.index.speaker[c]));
    assert.equal(people.size, 1);
  }
  assert.equal(episodes.length, 6 * 3);
});

test("cross-speaker: queries never come from the person who enrolled that word", () => {
  const store = fakeCorpus(25, 8, 5);
  const episodes = crossSpeakerEpisodes(store, () => true, 5, 10, 10, 5, 30, new Rng(2));
  checkCommon(store, episodes, 5);
  for (const ep of episodes) {
    for (const q of ep.known) {
      const enroller = store.index.speaker[ep.enroll[q.word][0]];
      assert.notEqual(store.index.speaker[q.clip], enroller);
      assert.equal(new Set(ep.enroll[q.word].map((r) => store.index.speaker[r])).size, 1, "a single enroller per word");
    }
  }
});

test("multi-speaker: k different enrollers, none of whom appear in that word's queries", () => {
  const store = fakeCorpus(30, 12, 1);
  const episodes = multiSpeakerEpisodes(store, () => true, 5, 10, 20, 5, 20, new Rng(3));
  checkCommon(store, episodes, 5);
  for (const ep of episodes) {
    for (const q of ep.known) {
      const enrollers = new Set(ep.enroll[q.word].map((r) => store.index.speaker[r]));
      assert.equal(enrollers.size, 5);
      assert.ok(!enrollers.has(store.index.speaker[q.clip]));
    }
  }
});

test("filters restrict every clip in every episode", () => {
  const store = fakeCorpus(25, 8, 6);
  const allowed = (i: number) => store.index.speaker[i] < 4;
  for (const ep of [...sameSpeakerEpisodes(store, allowed, 3, 10, 2, new Rng(4)), ...crossSpeakerEpisodes(store, allowed, 3, 10, 10, 5, 10, new Rng(5))]) {
    for (const c of [...ep.enroll.flat(), ...ep.known.map((q) => q.clip), ...ep.unknown]) assert.ok(allowed(c));
  }
});
