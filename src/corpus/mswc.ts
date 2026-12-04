/**
 * Import the MSWC English subset chosen by `npm run corpus:mswc:plan`.
 *
 *   npm run corpus:mswc
 *
 * Each chosen archive is streamed straight from Hugging Face through gunzip
 * and the tar reader. Only the planned clips are kept, as log-Mel features;
 * nothing else touches the disk. Every finished archive is saved as a shard,
 * so an interrupted import resumes at the next archive. When all shards are
 * done they are merged into corpora/features/mswc-en.{u8,json}.
 *
 * The corpus's own split column is replaced by our *word* roles:
 *   train words → "train"   dev words → "validation"   test words → "test"
 * Dev and test words never reach the encoder during training.
 */
import { existsSync, readFileSync, rmSync } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { createGunzip } from "node:zlib";
import { decodeWav } from "../audio/wav.ts";
import { FEATURE_SPEC, logMelU8 } from "../features/logmel.ts";
import { PLAN_PATH, type MswcPlan } from "./mswc-common.ts";
import { ClipWriter, FEATURES_DIR, loadClips, type SourceSplit } from "./store.ts";
import { readTar } from "./tar.ts";

const CONCURRENCY = Number(process.argv.includes("--concurrency") ? process.argv[process.argv.indexOf("--concurrency") + 1] : 3);

if (!existsSync(PLAN_PATH)) throw new Error(`${PLAN_PATH} not found. Run: npm run corpus:mswc:plan`);
const plan = JSON.parse(readFileSync(PLAN_PATH, "utf8")) as MswcPlan;
const role = new Map<string, SourceSplit>();
for (const w of plan.words.train) role.set(w, "train");
for (const w of plan.words.dev) role.set(w, "validation");
for (const w of plan.words.test) role.set(w, "test");
const shortSpeaker = (i: number) => plan.speakers[i].slice(0, 16); // 64-bit prefix of the corpus's hashed speaker ID

const partName = (index: number) => `mswc-en.part-${index}`;
const started = Date.now();
let doneBytes = 0;
const totalBytes = plan.archives.reduce((s, a) => s + a.bytes, 0);

async function importArchive(archive: MswcPlan["archives"][number]): Promise<void> {
  if (existsSync(path.join(FEATURES_DIR, `${partName(archive.index)}.json`))) {
    doneBytes += archive.bytes;
    return;
  }
  const wanted = new Map(plan.clips[String(archive.index)].map(([file, word, speaker]) => [file, { word, speaker }]));
  for (let attempt = 1; ; attempt++) {
    try {
      const writer = new ClipWriter(partName(archive.index), plan.source, plan.license);
      const res = await fetch(archive.url);
      if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`);
      const body = Readable.fromWeb(res.body as import("node:stream/web").ReadableStream);
      let seen = 0;
      for await (const entry of readTar(body.pipe(createGunzip()))) {
        seen++;
        const meta = wanted.get(entry.name);
        if (!meta) continue;
        const { info, samples } = decodeWav(entry.data);
        if (info.sampleRate !== FEATURE_SPEC.sampleRate) throw new Error(`${entry.name}: ${info.sampleRate} Hz`);
        const clip = samples.length > FEATURE_SPEC.clipSamples ? samples.subarray(0, FEATURE_SPEC.clipSamples) : samples;
        writer.add(logMelU8(clip), { word: meta.word, speaker: shortSpeaker(meta.speaker), rep: -1, split: role.get(meta.word)!, file: entry.name });
      }
      const missing = wanted.size - writer.count;
      if (missing) writer.index.notes.push(`${missing} planned clips were not found in archive ${archive.index}`);
      writer.finish();
      doneBytes += archive.bytes;
      const mins = (Date.now() - started) / 60000;
      console.log(
        `  archive ${archive.index}: kept ${writer.count}/${wanted.size} clips of ${seen} files` +
          `${missing ? ` (${missing} missing)` : ""} — ${((100 * doneBytes) / totalBytes).toFixed(0)}% of ${(totalBytes / 1e9).toFixed(1)} GB after ${mins.toFixed(1)} min`,
      );
      return;
    } catch (err) {
      if (attempt >= 3) throw err;
      console.log(`  archive ${archive.index}: ${(err as Error).message}; retrying (${attempt}/3)`);
    }
  }
}

console.log(`Streaming ${plan.archives.length} archives (${(totalBytes / 1e9).toFixed(1)} GB), ${CONCURRENCY} at a time...`);
const queue = [...plan.archives];
await Promise.all(
  Array.from({ length: CONCURRENCY }, async () => {
    for (let a = queue.shift(); a; a = queue.shift()) await importArchive(a);
  }),
);

console.log("Merging shards...");
const merged = new ClipWriter("mswc-en", plan.source, plan.license);
for (const archive of plan.archives) {
  const part = loadClips(partName(archive.index));
  for (let i = 0; i < part.count; i++) {
    merged.add(part.features(i), {
      word: part.index.words[part.index.word[i]],
      speaker: part.index.speakers[part.index.speaker[i]],
      rep: -1,
      split: (["train", "validation", "test"] as const)[part.index.split[i]],
      file: part.index.file[i],
    });
  }
  merged.index.notes.push(...part.index.notes);
}
merged.finish();
for (const archive of plan.archives) {
  for (const ext of ["u8", "json"]) rmSync(path.join(FEATURES_DIR, `${partName(archive.index)}.${ext}`));
}
const counts = [0, 0, 0];
for (const s of merged.index.split) counts[s]++;
console.log(
  `Done: ${merged.count} clips, ${merged.index.words.length} words, ${merged.index.speakers.length} speakers ` +
    `(train ${counts[0]}, dev ${counts[1]}, test ${counts[2]}) in ${((Date.now() - started) / 60000).toFixed(1)} min`,
);
