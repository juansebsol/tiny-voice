/**
 * npm run dataset:validate
 *
 * Checks the generated dataset before you trust it, and before any of it
 * leaves your machine:
 *  - format: every file is a 16 kHz, mono, 16-bit PCM WAV of exactly one window
 *  - content: speech sits inside the window margins (never truncated) and is audible
 *  - leakage: no speaker, recording or identical audio appears in two splits
 *  - completeness: every planned sample exists, and there are no stray files
 *
 * Exits with code 1 if any error is found, so it can gate the upload.
 */
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_CONFIG_PATH, loadConfig, SPLITS, type Split } from "../config.ts";
import { decodeWav } from "../audio/wav.ts";
import { gainToDb, rms } from "../audio/dsp.ts";
import { buildPlan } from "../generate/plan.ts";
import { readManifest } from "./manifest.ts";

const { values: args } = parseArgs({ options: { config: { type: "string", default: DEFAULT_CONFIG_PATH } } });
const config = loadConfig(args.config);
const dir = path.resolve(config.outputDir);
const manifest = readManifest(dir);

const errors: string[] = [];
const warnings: string[] = [];
const MAX_LISTED = 10;
const report = (list: string[], message: string) => list.push(message);

if (manifest.length === 0) {
  console.error(`No samples found in ${config.outputDir}/${"manifest.jsonl"}. Run: npm run generate`);
  process.exit(1);
}

const { sampleRate, windowSeconds, edgeMarginSeconds } = config.audio;
const expectedFrames = Math.round(windowSeconds * sampleRate);
const labels = new Set(config.classes.map((c) => c.label));
const splitsBy = { voice: new Map<string, Set<Split>>(), recording: new Map<string, Set<Split>>(), audio: new Map<string, string[]>() };
const track = (map: Map<string, Set<Split>>, key: string, split: Split) => map.set(key, (map.get(key) ?? new Set()).add(split));

console.log(`Validating ${manifest.length} samples in ${config.outputDir}/ …`);
for (const entry of manifest) {
  const file = path.join(dir, entry.file);
  if (!labels.has(entry.label)) report(errors, `${entry.id}: label "${entry.label}" is not in the config`);
  if (!entry.file.startsWith(`${entry.split}/${entry.label}/`)) report(errors, `${entry.id}: file path does not match split/label`);
  if (!existsSync(file)) {
    report(errors, `${entry.id}: file is missing (${entry.file}); run npm run generate to recreate it`);
    continue;
  }

  const bytes = readFileSync(file);
  const sha = createHash("sha256").update(bytes).digest("hex");
  if (sha !== entry.sha256) report(errors, `${entry.id}: file content changed since it was generated (checksum mismatch)`);

  let decoded;
  try {
    decoded = decodeWav(bytes);
  } catch (error) {
    report(errors, `${entry.id}: unreadable WAV (${(error as Error).message})`);
    continue;
  }
  const { info, samples } = decoded;
  if (info.audioFormat !== 1 || info.bitsPerSample !== 16) report(errors, `${entry.id}: not 16-bit PCM`);
  if (info.channels !== 1) report(errors, `${entry.id}: ${info.channels} channels, expected mono`);
  if (info.sampleRate !== sampleRate) report(errors, `${entry.id}: ${info.sampleRate} Hz, expected ${sampleRate} Hz`);
  if (info.frames !== expectedFrames) report(errors, `${entry.id}: ${info.frames} samples, expected ${expectedFrames}`);

  let fullScale = 0;
  for (const s of samples) if (Math.abs(s) >= 0.9999) fullScale++;
  if (fullScale > 0) report(warnings, `${entry.id}: ${fullScale} sample(s) at full scale (clipping)`);

  if (entry.source === "tts") {
    if (!entry.speech) {
      report(errors, `${entry.id}: speech sample without speech boundaries`);
    } else {
      const tolerance = 1 / sampleRate;
      if (entry.speech.start < edgeMarginSeconds - tolerance || entry.speech.end > windowSeconds - edgeMarginSeconds + tolerance) {
        report(errors, `${entry.id}: speech ${entry.speech.start}–${entry.speech.end}s crosses the ${edgeMarginSeconds}s edge margin (risk of truncation)`);
      }
      const level = gainToDb(rms(samples, Math.round(entry.speech.start * sampleRate), Math.round(entry.speech.end * sampleRate)));
      if (level < -55) report(warnings, `${entry.id}: speech is very quiet (${level.toFixed(1)} dBFS)`);
    }
    if (!entry.voice) report(errors, `${entry.id}: speech sample without a voice`);
    else if (!config.voices[entry.split].includes(entry.voice)) {
      report(errors, `${entry.id}: voice ${entry.voice} is not assigned to split ${entry.split} in the config`);
    }
  }

  if (entry.voice) track(splitsBy.voice, entry.voice, entry.split);
  track(splitsBy.recording, entry.recordingId, entry.split);
  // Hash only the samples, not the header, to catch identical audio under different names.
  const audioHash = createHash("sha256").update(bytes.subarray(44)).digest("hex");
  splitsBy.audio.set(audioHash, [...(splitsBy.audio.get(audioHash) ?? []), `${entry.split}/${entry.id}`]);
}

// ── leakage ──
for (const [voice, splits] of splitsBy.voice) {
  if (splits.size > 1) report(errors, `LEAK: voice ${voice} appears in ${[...splits].join(" + ")}`);
}
for (const [recording, splits] of splitsBy.recording) {
  if (splits.size > 1) report(errors, `LEAK: recording ${recording} appears in ${[...splits].join(" + ")}`);
}
for (const ids of splitsBy.audio.values()) {
  if (ids.length < 2) continue;
  const splits = new Set(ids.map((id) => id.split("/")[0]));
  report(splits.size > 1 ? errors : warnings, `${splits.size > 1 ? "LEAK: " : ""}identical audio: ${ids.join(", ")}`);
}

// ── completeness and stray files ──
const plan = buildPlan(config);
const present = new Set(manifest.map((e) => e.id));
const missing = plan.filter((s) => !present.has(s.id));
if (missing.length) report(warnings, `${missing.length} of ${plan.length} planned samples are not generated yet (npm run generate resumes)`);
const planned = new Set(plan.map((s) => s.id));
const extra = manifest.filter((e) => !planned.has(e.id));
if (extra.length) report(warnings, `${extra.length} sample(s) in the manifest are no longer in the plan (e.g. "samples" was lowered): ${extra.slice(0, 3).map((e) => e.id).join(", ")}…`);

const known = new Set(manifest.map((e) => e.file));
for (const split of SPLITS) {
  for (const file of listFiles(path.join(dir, split))) {
    const rel = path.relative(dir, file).split(path.sep).join("/");
    if (rel.endsWith(".wav") && !known.has(rel)) report(warnings, `stray file not in manifest: ${rel}`);
  }
}

// ── class balance per split ──
for (const split of SPLITS) {
  const counts = config.classes.map((c) => manifest.filter((e) => e.split === split && e.label === c.label).length);
  const [min, max] = [Math.min(...counts), Math.max(...counts)];
  if (min === 0 && max > 0) report(warnings, `${split}: some classes have no samples`);
  else if (min > 0 && max / min > 1.5) report(warnings, `${split}: classes are imbalanced (${min}–${max} samples per class)`);
}

function listFiles(folder: string): string[] {
  if (!existsSync(folder)) return [];
  return readdirSync(folder).flatMap((name) => {
    const full = path.join(folder, name);
    return statSync(full).isDirectory() ? listFiles(full) : [full];
  });
}

function printList(title: string, list: string[]): void {
  if (list.length === 0) return;
  console.log(`\n${title} (${list.length}):`);
  for (const line of list.slice(0, MAX_LISTED)) console.log(`  - ${line}`);
  if (list.length > MAX_LISTED) console.log(`  … and ${list.length - MAX_LISTED} more`);
}

printList("Errors", errors);
printList("Warnings", warnings);
const voicesPerSplit = SPLITS.map((s) => `${s}: ${[...splitsBy.voice].filter(([, set]) => set.has(s)).length} voices`).join(", ");
console.log(`\nSpeaker separation: ${voicesPerSplit}`);
if (errors.length === 0) {
  console.log(`✓ ${manifest.length} samples passed validation${warnings.length ? ` with ${warnings.length} warning(s)` : ""}.`);
} else {
  console.log(`✗ Validation failed with ${errors.length} error(s).`);
  process.exitCode = 1;
}
