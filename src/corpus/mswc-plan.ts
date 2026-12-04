/**
 * Plan which slice of the Multilingual Spoken Words Corpus (MSWC, English,
 * CC BY 4.0) to download.
 *
 *   npm run corpus:mswc:plan
 *
 * MSWC English holds 38k words and 5.3M training clips, spread over 88
 * archives (58.9 GB). We want ~1,000 words with ~200 clips each, from as
 * little download as possible. The archives are sorted alphabetically by
 * file name (`<word>_common_voice_en_<id>.wav`), so:
 *
 *   1. read the first file name in every archive (a 256 KB range request),
 *      which gives each archive's alphabetical range;
 *   2. stream the official split list (train.csv) to see every word's clips
 *      and speakers and which archive each clip lives in;
 *   3. greedily pick the archives that add the most new eligible words per GB;
 *   4. pick each word's clips round-robin across speakers (speaker diversity
 *      matters more than quantity);
 *   5. assign every selected word to train, dev or test. Dev and test words
 *      are never trained on.
 *
 * Writes corpora/mswc-en.plan.json, which corpus:mswc then follows.
 */
import { existsSync, readFileSync, writeFileSync, createReadStream, mkdirSync } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { constants, createGunzip, gunzipSync } from "node:zlib";
import { Rng, seedFrom } from "../random.ts";
import { isHeldOut, loadEncoderConfig } from "../encoder/config.ts";
import { download } from "./download.ts";
import { ARCHIVES_DIR } from "./store.ts";
import { HF_BASE, PLAN_PATH, type MswcPlan } from "./mswc-common.ts";
import { readTarStreaming } from "./tar.ts";

const SPLITS_URL = `${HF_BASE}/splits/en/splits.tar.gz`;
const SPLITS_ARCHIVE = path.join(ARCHIVES_DIR, "mswc-en-splits.tar.gz");
const BOUNDARIES = path.join(ARCHIVES_DIR, "mswc-en-train-boundaries.json");
const TREE_URL = "https://huggingface.co/api/datasets/MLCommons/ml_spoken_words/tree/main/data/wav/en/train/audio";

const config = loadEncoderConfig();
const settings = config.mswc;
mkdirSync(ARCHIVES_DIR, { recursive: true });

// 1. Archive sizes and alphabetical boundaries -------------------------------
type ArchiveInfo = { index: number; url: string; bytes: number; first: string };
let archives: ArchiveInfo[];
if (existsSync(BOUNDARIES)) {
  archives = JSON.parse(readFileSync(BOUNDARIES, "utf8"));
} else {
  console.log("Reading the first file name of each training archive...");
  const tree = (await (await fetch(TREE_URL)).json()) as { path: string; size: number; lfs?: { size: number } }[];
  const files = tree
    .map((t) => ({ index: Number(/(\d+)\.tar\.gz$/.exec(t.path)?.[1]), bytes: t.lfs?.size ?? t.size }))
    .filter((t) => Number.isInteger(t.index))
    .sort((a, b) => a.index - b.index);
  archives = [];
  for (const f of files) {
    const url = `${HF_BASE}/wav/en/train/audio/${f.index}.tar.gz`;
    const res = await fetch(url, { headers: { Range: "bytes=0-262143" } });
    const head = gunzipSync(Buffer.from(await res.arrayBuffer()), { finishFlush: constants.Z_SYNC_FLUSH });
    let first = "";
    try {
      await readTarStreaming(Readable.from([head]), (name) => {
        if (!first && name.endsWith(".wav")) first = name;
        return null;
      });
    } catch {
      // The range ends mid-archive; we only needed the first name.
    }
    if (!first) throw new Error(`Could not read the first file name of archive ${f.index}`);
    archives.push({ ...f, url, first });
    process.stdout.write(`  ${f.index}: ${first}\n`);
  }
  for (let i = 1; i < archives.length; i++) {
    if (!(archives[i - 1].first < archives[i].first)) throw new Error(`Archives are not in alphabetical order at ${i}`);
  }
  writeFileSync(BOUNDARIES, JSON.stringify(archives, null, 1));
}
const archiveOf = (file: string) => {
  let lo = 0;
  let hi = archives.length - 1;
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1;
    if (archives[mid].first <= file) lo = mid;
    else hi = mid - 1;
  }
  return lo;
};

// 2. Every eligible training clip ---------------------------------------------
await download(SPLITS_URL, SPLITS_ARCHIVE, 382_747_534);
console.log("Reading train.csv (5M+ rows, streamed)...");
const speakers: string[] = [];
const speakerIds = new Map<string, number>();
const clipsByWord = new Map<string, { ids: string[]; speaker: number[]; archive: number[] }>();
const rejected = { heldOut: new Set<string>(), shape: 0, invalid: 0 };
let rows = 0;
let partial = "";
let header: string[] | null = null;

function onLine(line: string): void {
  if (!line) return;
  const cols = line.split(",");
  if (!header) {
    header = cols;
    return;
  }
  rows++;
  const [link, word, valid, speaker] = cols;
  if (valid !== "True") {
    rejected.invalid++;
    return;
  }
  if (word.length < settings.minWordLength || !/^[a-z]+$/.test(word)) {
    rejected.shape++;
    return;
  }
  if (isHeldOut(word, config)) {
    rejected.heldOut.add(word);
    return;
  }
  const id = /common_voice_en_(\d+)\.opus$/.exec(link)?.[1];
  if (!id) return;
  let s = speakerIds.get(speaker);
  if (s === undefined) {
    s = speakers.length;
    speakers.push(speaker);
    speakerIds.set(speaker, s);
  }
  let entry = clipsByWord.get(word);
  if (!entry) clipsByWord.set(word, (entry = { ids: [], speaker: [], archive: [] }));
  entry.ids.push(id);
  entry.speaker.push(s);
  entry.archive.push(archiveOf(`${word}_common_voice_en_${id}.wav`));
}

await readTarStreaming(createReadStream(SPLITS_ARCHIVE).pipe(createGunzip()), (name) => {
  if (!/(^|\/)train\.csv$/.test(name)) return null;
  return (chunk) => {
    const text = partial + chunk.toString("utf8");
    const lines = text.split("\n");
    partial = lines.pop() ?? "";
    for (const l of lines) onLine(l.trimEnd());
  };
});
onLine(partial.trimEnd());
console.log(
  `  ${rows} rows, ${clipsByWord.size} eligible words, ${speakers.length} speakers ` +
    `(skipped: ${rejected.invalid} not VALID, ${rejected.shape} short/non-alphabetic, ${rejected.heldOut.size} held-out words)`,
);
console.log(`  held-out words present in MSWC and excluded: ${[...rejected.heldOut].sort().join(", ")}`);

// 3. Greedy archive choice -----------------------------------------------------
const perArchive = archives.map(() => new Map<string, number>());
for (const [word, entry] of clipsByWord) {
  for (const a of entry.archive) perArchive[a].set(word, (perArchive[a].get(word) ?? 0) + 1);
}
const target = settings.targetTrainWords + settings.devWords + settings.testWords;
const covered = new Set<string>();
const chosen: number[] = [];
while (covered.size < target) {
  let best = -1;
  let bestScore = 0;
  for (let a = 0; a < archives.length; a++) {
    if (chosen.includes(a)) continue;
    let gain = 0;
    for (const [word, n] of perArchive[a]) if (n >= settings.minClipsPerWord && !covered.has(word)) gain++;
    const score = gain / archives[a].bytes;
    if (score > bestScore) [best, bestScore] = [a, score];
  }
  if (best < 0) break;
  chosen.push(best);
  for (const [word, n] of perArchive[best]) if (n >= settings.minClipsPerWord) covered.add(word);
}
chosen.sort((a, b) => a - b);
const bytes = chosen.reduce((sum, a) => sum + archives[a].bytes, 0);
console.log(`Chose ${chosen.length} of ${archives.length} archives (${(bytes / 1e9).toFixed(1)} GB to stream) covering ${covered.size} words (target ${target}).`);

// 4–5. Word roles and clip selection -------------------------------------------
const rng = new Rng(seedFrom(config.seed, "mswc-words"));
const words = rng.shuffle([...covered].sort());
const dev = words.slice(0, settings.devWords).sort();
const test = words.slice(settings.devWords, settings.devWords + settings.testWords).sort();
const train = words.slice(settings.devWords + settings.testWords, settings.devWords + settings.testWords + settings.targetTrainWords).sort();
const chosenSet = new Set(chosen);
const clips: MswcPlan["clips"] = Object.fromEntries(chosen.map((a) => [String(a), []]));
let total = 0;
for (const word of [...train, ...dev, ...test]) {
  const entry = clipsByWord.get(word)!;
  const bySpeaker = new Map<number, number[]>();
  entry.ids.forEach((_, i) => {
    if (!chosenSet.has(entry.archive[i])) return;
    const list = bySpeaker.get(entry.speaker[i]) ?? [];
    list.push(i);
    bySpeaker.set(entry.speaker[i], list);
  });
  const wordRng = new Rng(seedFrom(config.seed, "mswc-clips", word));
  const order = wordRng.shuffle([...bySpeaker.keys()].sort((a, b) => a - b));
  const picked: number[] = [];
  for (let round = 0; round < settings.maxClipsPerSpeaker && picked.length < settings.clipsPerWord; round++) {
    for (const s of order) {
      const list = bySpeaker.get(s)!;
      if (round < list.length) picked.push(list[round]);
      if (picked.length >= settings.clipsPerWord) break;
    }
  }
  for (const i of picked) {
    clips[String(entry.archive[i])].push([`${word}_common_voice_en_${entry.ids[i]}.wav`, word, entry.speaker[i]]);
  }
  total += picked.length;
}

const plan: MswcPlan = {
  source: "Multilingual Spoken Words Corpus, English (Mazumder et al. 2021), via huggingface.co/datasets/MLCommons/ml_spoken_words",
  license: "CC-BY-4.0",
  created: new Date().toISOString(),
  config: settings,
  archives: chosen.map((a) => ({ index: archives[a].index, url: archives[a].url, bytes: archives[a].bytes })),
  words: { train, dev, test },
  speakers,
  clips,
};
writeFileSync(PLAN_PATH, JSON.stringify(plan));
console.log(`Plan: ${train.length} train / ${dev.length} dev / ${test.length} test words, ${total} clips → ${PLAN_PATH}`);
console.log(`Next: npm run corpus:mswc   (streams ${(bytes / 1e9).toFixed(1)} GB; stores only ~${((total * 1960) / 1e6).toFixed(0)} MB of features)`);
