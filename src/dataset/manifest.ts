/**
 * The manifest is the dataset's database. It is a JSON Lines file
 * (manifest.jsonl) with one JSON object per generated WAV, appended as soon as
 * the file is written. Appending one line at a time means an interrupted run
 * loses at most the sample it was working on.
 */
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Split } from "../config.ts";
import type { AugmentParams } from "../augment/augment.ts";

export const MANIFEST_FILE = "manifest.jsonl";
export const GENERATION_FILE = "generation.json";

export interface ManifestEntry {
  id: string;
  /** Path relative to the dataset folder, always with forward slashes. */
  file: string;
  label: string;
  split: Split;
  source: "tts" | "noise";
  /** All variants of one TTS recording share this id, and always the same split. */
  recordingId: string;
  variant: number;
  voice: string | null;
  accent: "american" | "british" | null;
  gender: "female" | "male" | null;
  text: string | null;
  /** Where the speech sits inside the window, in seconds. */
  speech: { start: number; end: number } | null;
  tts: {
    kokoroSpeed: number;
    pitchSemitones: number;
    /** Effective speaking rate after pitch shifting (1 = Kokoro's normal pace). */
    tempo: number;
    attempts: number;
  } | null;
  augmentation: AugmentParams;
  durationSeconds: number;
  sha256: string;
}

/** Information about the run that created the dataset, used to make resuming safe. */
export interface GenerationInfo {
  configHash: string;
  seed: number;
  modelId: string;
  dtype: string;
  kokoroJsVersion: string;
  createdAt: string;
  updatedAt: string;
}

/** Reads the manifest. If a sample appears twice (re-generated), the last line wins. */
export function readManifest(datasetDir: string): ManifestEntry[] {
  const file = path.join(datasetDir, MANIFEST_FILE);
  if (!existsSync(file)) return [];
  const byId = new Map<string, ManifestEntry>();
  const lines = readFileSync(file, "utf8").split("\n");
  lines.forEach((line, i) => {
    if (line.trim() === "") return;
    try {
      const entry = JSON.parse(line) as ManifestEntry;
      byId.set(entry.id, entry);
    } catch {
      // A half-written last line from an interrupted run is harmless: that sample is regenerated.
      if (i < lines.length - 2) throw new Error(`${file}: line ${i + 1} is not valid JSON`);
    }
  });
  return [...byId.values()];
}

export function appendManifest(datasetDir: string, entry: ManifestEntry): void {
  appendFileSync(path.join(datasetDir, MANIFEST_FILE), JSON.stringify(entry) + "\n");
}

export function readGenerationInfo(datasetDir: string): GenerationInfo | null {
  const file = path.join(datasetDir, GENERATION_FILE);
  return existsSync(file) ? (JSON.parse(readFileSync(file, "utf8")) as GenerationInfo) : null;
}

export function writeGenerationInfo(datasetDir: string, info: GenerationInfo): void {
  writeFileSync(path.join(datasetDir, GENERATION_FILE), JSON.stringify(info, null, 2) + "\n");
}
