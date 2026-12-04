/**
 * Import Google Speech Commands v2 (CC BY 4.0): 35 words, ~2,600 speakers,
 * ~105k one-second clips.
 *
 *   npm run corpus:speech-commands
 *
 * Downloads the 2.4 GB archive into corpora/archives/ (resumable), then
 * streams it straight into log-Mel features (no WAVs are unpacked to disk)
 * and deletes the archive unless you pass --keep-archive.
 * The archive's 6 background-noise recordings become a separate noise store.
 *
 * Splits: the corpus assigns every *speaker* to train/validation/test by a
 * hash of their ID (validation_list.txt / testing_list.txt). We keep that, so
 * no speaker appears in two splits.
 */
import { createReadStream, rmSync } from "node:fs";
import path from "node:path";
import { createGunzip } from "node:zlib";
import { decodeWav } from "../audio/wav.ts";
import { FEATURE_SPEC, logMelFramesU8, logMelU8 } from "../features/logmel.ts";
import { download } from "./download.ts";
import { ARCHIVES_DIR, ClipWriter, writeNoise, type SourceSplit } from "./store.ts";
import { readTar } from "./tar.ts";

const URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz";
const ARCHIVE = path.join(ARCHIVES_DIR, "speech_commands_v0.02.tar.gz");
const SOURCE = "Google Speech Commands v0.02 (Warden 2018), https://arxiv.org/abs/1804.03209";
const LICENSE = "CC-BY-4.0";

await download(URL, ARCHIVE, 2_428_923_189);

console.log("Extracting features (streaming, nothing is unpacked to disk)...");
const started = Date.now();
const writer = new ClipWriter("speech-commands", SOURCE, LICENSE);
const noise: { name: string; source: string; license: string; frames: Uint8Array }[] = [];
const lists = { validation: new Set<string>(), test: new Set<string>() };
let trimmed = 0;
let skipped = 0;

for await (const entry of readTar(createReadStream(ARCHIVE).pipe(createGunzip()))) {
  if (entry.name === "validation_list.txt" || entry.name === "testing_list.txt") {
    const set = entry.name.startsWith("validation") ? lists.validation : lists.test;
    for (const line of entry.data.toString("utf8").split("\n")) if (line.trim()) set.add(line.trim());
    continue;
  }
  if (!entry.name.endsWith(".wav")) continue;
  const [folder, file] = entry.name.split("/");
  const { info, samples } = decodeWav(entry.data);
  if (info.sampleRate !== FEATURE_SPEC.sampleRate) throw new Error(`${entry.name}: ${info.sampleRate} Hz, expected 16000`);

  if (folder === "_background_noise_") {
    noise.push({ name: file, source: SOURCE, license: LICENSE, frames: logMelFramesU8(samples) });
    continue;
  }
  const match = /^([0-9a-f]+)_nohash_(\d+)\.wav$/.exec(file);
  if (!match) {
    skipped++;
    continue;
  }
  let clip = samples;
  if (clip.length > FEATURE_SPEC.clipSamples) {
    clip = clip.subarray(0, FEATURE_SPEC.clipSamples);
    trimmed++;
  }
  // Split is resolved below, once both list files have been read.
  writer.add(logMelU8(clip), { word: folder, speaker: match[1], rep: Number(match[2]), split: "train", file: entry.name });
  if (writer.count % 10000 === 0) console.log(`  ${writer.count} clips (${((Date.now() - started) / 1000).toFixed(0)} s)`);
}

const splitOf = (file: string): SourceSplit => (lists.test.has(file) ? "test" : lists.validation.has(file) ? "validation" : "train");
writer.index.split = writer.index.file.map((f) => ["train", "validation", "test"].indexOf(splitOf(f)));
if (trimmed) writer.index.notes.push(`${trimmed} clips longer than 1 s were trimmed to 1 s`);
writer.finish();
writeNoise("speech-commands-noise", noise);
if (!process.argv.includes("--keep-archive")) {
  rmSync(ARCHIVE); // features are extracted; rerunning re-downloads it (pass --keep-archive to keep the 2.4 GB file)
  console.log(`Deleted ${ARCHIVE} to save disk space (use --keep-archive to keep it).`);
}

const counts = [0, 0, 0];
for (const s of writer.index.split) counts[s]++;
console.log(`Done in ${((Date.now() - started) / 1000).toFixed(0)} s: ${writer.count} clips, ${writer.index.words.length} words, ${writer.index.speakers.length} speakers`);
console.log(`  train ${counts[0]}, validation ${counts[1]}, test ${counts[2]}; ${noise.length} noise recordings; ${trimmed} trimmed, ${skipped} skipped`);
