/**
 * npm run dataset:stats
 *
 * Summarises what is in the dataset: how many samples each class and split
 * has, which voices went where, how long the spoken commands are, and how
 * often each augmentation was applied. Read it before uploading: a model can
 * only learn what is in its data.
 */
import path from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_CONFIG_PATH, loadConfig, SPLITS } from "../config.ts";
import { readManifest, type ManifestEntry } from "./manifest.ts";

const { values: args } = parseArgs({ options: { config: { type: "string", default: DEFAULT_CONFIG_PATH } } });
const config = loadConfig(args.config);
const manifest = readManifest(path.resolve(config.outputDir));
if (manifest.length === 0) {
  console.error(`No samples in ${config.outputDir}/. Run: npm run generate`);
  process.exit(1);
}

const pct = (n: number, total: number) => (total ? `${((100 * n) / total).toFixed(0)}%` : "-");
const quantiles = (values: number[]) => {
  if (values.length === 0) return { min: "-", median: "-", max: "-" };
  const sorted = [...values].sort((a, b) => a - b);
  const at = (q: number) => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]!.toFixed(2);
  return { min: at(0), median: at(0.5), max: at(1) };
};

// 1. Samples per class and split
const counts: Record<string, Record<string, number | string>> = {};
for (const cls of config.classes) {
  const rows = manifest.filter((e) => e.label === cls.label);
  counts[cls.label] = {
    ...Object.fromEntries(SPLITS.map((s) => [s, rows.filter((e) => e.split === s).length])),
    total: rows.length,
    planned: cls.samples,
  };
}
const totalSeconds = manifest.reduce((sum, e) => sum + e.durationSeconds, 0);
console.log(`\nSamples per class and split (${manifest.length} files, ${(totalSeconds / 60).toFixed(1)} minutes of audio)`);
console.table(counts);

// 2. Speakers
console.log("Voices (speakers) per split. Every voice must appear in exactly one split:");
const voiceRows: Record<string, Record<string, string | number>> = {};
for (const split of SPLITS) {
  const rows = manifest.filter((e) => e.split === split && e.voice);
  const voices = new Set(rows.map((e) => e.voice));
  voiceRows[split] = {
    voices: voices.size,
    american: new Set(rows.filter((e) => e.accent === "american").map((e) => e.voice)).size,
    british: new Set(rows.filter((e) => e.accent === "british").map((e) => e.voice)).size,
    female: new Set(rows.filter((e) => e.gender === "female").map((e) => e.voice)).size,
    male: new Set(rows.filter((e) => e.gender === "male").map((e) => e.voice)).size,
    "speech samples": rows.length,
  };
}
console.table(voiceRows);

// 3. Speech timing per class
console.log("Spoken length and position inside the window (seconds):");
const timing: Record<string, Record<string, string>> = {};
for (const cls of config.classes.filter((c) => c.source === "tts")) {
  const rows = manifest.filter((e) => e.label === cls.label && e.speech);
  const length = quantiles(rows.map((e) => e.speech!.end - e.speech!.start));
  const start = quantiles(rows.map((e) => e.speech!.start));
  const end = quantiles(rows.map((e) => e.speech!.end));
  timing[cls.label] = {
    "length min": length.min, "length median": length.median, "length max": length.max,
    "earliest start": start.min, "latest end": end.max,
    "TTS retries": String(rows.filter((e) => (e.tts?.attempts ?? 1) > 1).length),
  };
}
console.table(timing);

// 4. Augmentation coverage
console.log("Augmentation coverage (share of samples):");
const aug: Record<string, Record<string, string>> = {};
const groups: Array<[string, ManifestEntry[]]> = [
  ["speech", manifest.filter((e) => e.source === "tts")],
  ["silence", manifest.filter((e) => e.source === "noise")],
];
for (const [name, rows] of groups) {
  if (rows.length === 0) continue;
  const noiseTypes = new Map<string, number>();
  for (const e of rows) if (e.augmentation.noise) noiseTypes.set(e.augmentation.noise.type, (noiseTypes.get(e.augmentation.noise.type) ?? 0) + 1);
  aug[name] = {
    reverb: pct(rows.filter((e) => e.augmentation.reverb).length, rows.length),
    "mic filter": pct(rows.filter((e) => e.augmentation.mic).length, rows.length),
    clipped: pct(rows.filter((e) => e.augmentation.mic?.clipDrive).length, rows.length),
    "background noise": pct(rows.filter((e) => e.augmentation.noise).length, rows.length),
    "noise types": [...noiseTypes].map(([t, n]) => `${t} ${pct(n, rows.length)}`).join(", "),
  };
}
console.table(aug);

const speech = manifest.filter((e) => e.source === "tts");
const snr = quantiles(speech.flatMap((e) => (e.augmentation.noise?.snrDb != null ? [e.augmentation.noise.snrDb] : [])));
const level = quantiles(speech.flatMap((e) => (e.augmentation.speechLevelDbfs != null ? [e.augmentation.speechLevelDbfs] : [])));
const tempo = quantiles(speech.flatMap((e) => (e.tts ? [e.tts.tempo] : [])));
const pitch = quantiles(speech.flatMap((e) => (e.tts ? [e.tts.pitchSemitones] : [])));
console.table({
  "speech level (dBFS)": level,
  "SNR when noisy (dB)": snr,
  "tempo (×)": tempo,
  "pitch (semitones)": pitch,
});

// 5. Phrases
console.log("Phrases per class (how often each text was spoken):");
for (const cls of config.classes.filter((c) => c.source === "tts")) {
  const texts = new Map<string, number>();
  for (const e of manifest) if (e.label === cls.label && e.text) texts.set(e.text, (texts.get(e.text) ?? 0) + 1);
  const list = [...texts].sort((a, b) => b[1] - a[1]).map(([t, n]) => `${t} ×${n}`);
  console.log(`  ${cls.label.padEnd(11)} ${list.length} distinct: ${list.slice(0, 8).join(" · ")}${list.length > 8 ? " · …" : ""}`);
}
