/**
 * Few-shot evaluation episodes. Each episode simulates a user's vocabulary:
 * some words are ENROLLED (k recordings each), and then queries arrive: more
 * recordings of the enrolled words (should be recognised as the right word)
 * and recordings of other words (should come back "unknown").
 *
 * Three protocols, from most to least like the product:
 *
 *   same-speaker   One person enrols all their words and then speaks to the
 *                  device. Queries are that person's other repetitions;
 *                  unknowns are that person saying words they never enrolled.
 *                  Needs corpora where one speaker repeats a word k+1 times
 *                  (Speech Commands).
 *   cross-speaker  One person enrols each word; a *different* person speaks it.
 *                  ("Will my partner be understood?")
 *   multi-speaker  Enrolment recordings come from k different people (MSWC has
 *                  few repeats per person). Used to scale the vocabulary to 100 words.
 */
import type { Clips } from "../corpus/store.ts";
import type { Rng } from "../random.ts";

export interface Episode {
  /** Clip indices enrolled for each word of the vocabulary. */
  enroll: number[][];
  /** Queries of enrolled words: clip and the vocabulary position it should match. */
  known: { clip: number; word: number }[];
  /** Queries of words that are NOT enrolled. Any acceptance is a false accept. */
  unknown: number[];
}

type Filter = (clip: number) => boolean;

function groupBy(store: Clips, filter: Filter, key: (i: number) => string): Map<string, number[]> {
  const out = new Map<string, number[]>();
  for (let i = 0; i < store.count; i++) {
    if (!filter(i)) continue;
    const k = key(i);
    const list = out.get(k);
    if (list) list.push(i);
    else out.set(k, [i]);
  }
  return out;
}

export function sameSpeakerEpisodes(store: Clips, filter: Filter, shots: number, maxWays: number, queriesPerWord: number, rng: Rng, repeats = 1): Episode[] {
  const { word, speaker } = store.index;
  const bySpeaker = groupBy(store, filter, (i) => String(speaker[i]));
  const episodes: Episode[] = [];
  for (const spk of [...bySpeaker.keys()].sort((a, b) => Number(a) - Number(b))) {
    const clips = bySpeaker.get(spk)!;
    const byWord = new Map<number, number[]>();
    for (const c of clips) byWord.set(word[c], [...(byWord.get(word[c]) ?? []), c]);
    const enrollable = [...byWord.keys()].filter((w) => byWord.get(w)!.length >= shots + 1).sort((a, b) => a - b);
    if (enrollable.length < 2) continue;
    for (let r = 0; r < repeats; r++) {
      const vocab = rng.shuffle(enrollable).slice(0, maxWays);
      const vocabSet = new Set(vocab);
      const episode: Episode = { enroll: [], known: [], unknown: [] };
      vocab.forEach((w, position) => {
        const reps = rng.shuffle(byWord.get(w)!);
        episode.enroll.push(reps.slice(0, shots));
        for (const c of reps.slice(shots, shots + queriesPerWord)) episode.known.push({ clip: c, word: position });
      });
      for (const [w, cs] of byWord) if (!vocabSet.has(w)) episode.unknown.push(...rng.shuffle(cs).slice(0, 2));
      episodes.push(episode);
    }
  }
  return episodes;
}

export function crossSpeakerEpisodes(
  store: Clips,
  filter: Filter,
  shots: number,
  ways: number,
  unknownWords: number,
  queriesPerWord: number,
  count: number,
  rng: Rng,
): Episode[] {
  const { word, speaker } = store.index;
  const byWord = groupBy(store, filter, (i) => String(word[i]));
  const enrollers = new Map<string, number[][]>(); // word → per-speaker clip lists with ≥ shots clips
  for (const [w, clips] of byWord) {
    const bySpeaker = new Map<number, number[]>();
    for (const c of clips) bySpeaker.set(speaker[c], [...(bySpeaker.get(speaker[c]) ?? []), c]);
    const ok = [...bySpeaker.values()].filter((l) => l.length >= shots);
    if (ok.length) enrollers.set(w, ok);
  }
  const enrollableWords = [...enrollers.keys()].sort();
  const allWords = [...byWord.keys()].sort();
  if (enrollableWords.length < ways) throw new Error(`cross-speaker: only ${enrollableWords.length} words have a speaker with ${shots} repetitions`);
  const episodes: Episode[] = [];
  for (let e = 0; e < count; e++) {
    const vocab = rng.shuffle(enrollableWords).slice(0, ways);
    const others = rng.shuffle(allWords.filter((w) => !vocab.includes(w))).slice(0, unknownWords);
    const episode: Episode = { enroll: [], known: [], unknown: [] };
    vocab.forEach((w, position) => {
      const reps = rng.shuffle(rng.pick(enrollers.get(w)!)).slice(0, shots);
      episode.enroll.push(reps);
      const enroller = speaker[reps[0]];
      const queries = rng.shuffle(byWord.get(w)!.filter((c) => speaker[c] !== enroller)).slice(0, queriesPerWord);
      for (const c of queries) episode.known.push({ clip: c, word: position });
    });
    for (const w of others) episode.unknown.push(...rng.shuffle(byWord.get(w)!).slice(0, queriesPerWord));
    episodes.push(episode);
  }
  return episodes;
}

export function multiSpeakerEpisodes(
  store: Clips,
  filter: Filter,
  shots: number,
  ways: number,
  unknownWords: number,
  queriesPerWord: number,
  count: number,
  rng: Rng,
): Episode[] {
  const { word, speaker } = store.index;
  const byWord = groupBy(store, filter, (i) => String(word[i]));
  const words = [...byWord.keys()].sort();
  if (words.length < ways + unknownWords) throw new Error(`multi-speaker: need ${ways + unknownWords} words, have ${words.length}`);
  const episodes: Episode[] = [];
  for (let e = 0; e < count; e++) {
    const picked = rng.shuffle(words);
    const vocab = picked.slice(0, ways);
    const others = picked.slice(ways, ways + unknownWords);
    const episode: Episode = { enroll: [], known: [], unknown: [] };
    vocab.forEach((w, position) => {
      const clips = rng.shuffle(byWord.get(w)!);
      const enroll: number[] = [];
      const used = new Set<number>();
      for (const c of clips) {
        if (enroll.length >= shots) break;
        if (!used.has(speaker[c])) {
          enroll.push(c);
          used.add(speaker[c]);
        }
      }
      episode.enroll.push(enroll);
      const queries = clips.filter((c) => !used.has(speaker[c])).slice(0, queriesPerWord);
      for (const c of queries) episode.known.push({ clip: c, word: position });
    });
    for (const w of others) episode.unknown.push(...rng.shuffle(byWord.get(w)!).slice(0, queriesPerWord));
    episodes.push(episode);
  }
  return episodes;
}
