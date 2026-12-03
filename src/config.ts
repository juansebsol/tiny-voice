/**
 * Loads and checks config/commands.json, the single source of truth for the
 * dataset: classes, phrases, sample counts, voices, splits and augmentation.
 */
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

export const DEFAULT_CONFIG_PATH = "config/commands.json";

export const SPLITS = ["training", "validation", "testing"] as const;
export type Split = (typeof SPLITS)[number];

export type Range = [number, number];
export type NoiseType = "white" | "pink" | "brown" | "hum" | "fan" | "file";
export const NOISE_TYPES: readonly NoiseType[] = ["white", "pink", "brown", "hum", "fan", "file"];
export type Dtype = "fp32" | "fp16" | "q8" | "q4" | "q4f16";

export interface ClassConfig {
  label: string;
  /** "tts" = spoken by Kokoro, "noise" = background noise only (the silence class). */
  source: "tts" | "noise";
  /** Total samples for this class across all three splits. */
  samples: number;
  phrases?: string[];
}

export interface AugmentationConfig {
  tempo: Range;
  pitchSemitones: Range;
  speechLevelDbfs: Range;
  reverb: { probability: number; rt60Seconds: Range; wet: Range };
  microphone: {
    probability: number;
    highpassHz: Range;
    lowpassHz: Range;
    clipProbability: number;
    clipDrive: Range;
  };
  noise: {
    probability: number;
    snrDb: Range;
    types: Partial<Record<NoiseType, number>>;
    directory: string;
  };
  noiseFloorDbfs: Range;
  silenceLevelDbfs: Range;
}

export interface Config {
  seed: number;
  outputDir: string;
  audio: { sampleRate: number; windowSeconds: number; edgeMarginSeconds: number };
  tts: { modelId: string; dtype: Dtype; device: "cpu"; variantsPerRecording: number };
  voices: Record<Split, string[]>;
  classes: ClassConfig[];
  augmentation: AugmentationConfig;
  demo: { outputDir: string; samplesPerClass: number; voices: string[] };
}

export function loadConfig(file = DEFAULT_CONFIG_PATH): Config {
  let raw: unknown;
  try {
    raw = JSON.parse(readFileSync(file, "utf8"));
  } catch (error) {
    throw new Error(`Could not read ${file}: ${(error as Error).message}`);
  }
  const errors = checkConfig(raw as Config);
  if (errors.length > 0) {
    throw new Error(`Invalid ${file}:\n  - ${errors.join("\n  - ")}`);
  }
  return raw as Config;
}

/** Returns a list of human-readable problems (empty when the config is valid). */
function checkConfig(c: Config): string[] {
  const errors: string[] = [];
  const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
  const range = (name: string, r: unknown) => {
    if (!Array.isArray(r) || r.length !== 2 || !isNum(r[0]) || !isNum(r[1]) || r[0] > r[1]) {
      errors.push(`${name} must be [min, max] with min <= max`);
    }
  };
  const probability = (name: string, p: unknown) => {
    if (!isNum(p) || p < 0 || p > 1) errors.push(`${name} must be a number between 0 and 1`);
  };

  if (!Number.isInteger(c.seed)) errors.push("seed must be an integer");
  if (typeof c.outputDir !== "string" || c.outputDir.length === 0) errors.push("outputDir must be a folder name");

  const a = c.audio ?? ({} as Config["audio"]);
  if (!isNum(a.sampleRate) || a.sampleRate <= 0) errors.push("audio.sampleRate must be positive");
  if (!isNum(a.windowSeconds) || !isNum(a.edgeMarginSeconds) || a.windowSeconds <= 2 * a.edgeMarginSeconds) {
    errors.push("audio.windowSeconds must be larger than 2 × audio.edgeMarginSeconds");
  }

  if (!c.tts || typeof c.tts.modelId !== "string") errors.push("tts.modelId is required");
  if (!c.tts || !Number.isInteger(c.tts.variantsPerRecording) || c.tts.variantsPerRecording < 1) {
    errors.push("tts.variantsPerRecording must be an integer >= 1");
  }

  const seen = new Map<string, Split>();
  for (const split of SPLITS) {
    const list = c.voices?.[split];
    if (!Array.isArray(list) || list.length === 0) {
      errors.push(`voices.${split} must list at least one voice`);
      continue;
    }
    for (const voice of list) {
      if (!/^[ab][fm]_[a-z]+$/.test(voice)) {
        errors.push(`voices.${split}: "${voice}" is not an American (a*) or British (b*) English Kokoro voice id`);
      }
      const other = seen.get(voice);
      if (other) errors.push(`voice "${voice}" is in both ${other} and ${split} (that would leak speakers between splits)`);
      seen.set(voice, split);
    }
  }

  const labels = new Set<string>();
  if (!Array.isArray(c.classes) || c.classes.length === 0) errors.push("classes must be a non-empty list");
  for (const cls of c.classes ?? []) {
    if (!/^[a-z0-9_]+$/.test(cls.label ?? "")) errors.push(`class label "${cls.label}" must match [a-z0-9_]+`);
    if (labels.has(cls.label)) errors.push(`class label "${cls.label}" is duplicated`);
    labels.add(cls.label);
    if (cls.source !== "tts" && cls.source !== "noise") errors.push(`${cls.label}.source must be "tts" or "noise"`);
    if (!Number.isInteger(cls.samples) || cls.samples < 0) errors.push(`${cls.label}.samples must be an integer >= 0`);
    if (cls.source === "tts" && (!Array.isArray(cls.phrases) || cls.phrases.length === 0)) {
      errors.push(`${cls.label}.phrases must list at least one phrase`);
    }
  }

  const g = c.augmentation;
  if (!g) {
    errors.push("augmentation section is missing");
  } else {
    range("augmentation.tempo", g.tempo);
    range("augmentation.pitchSemitones", g.pitchSemitones);
    range("augmentation.speechLevelDbfs", g.speechLevelDbfs);
    probability("augmentation.reverb.probability", g.reverb?.probability);
    range("augmentation.reverb.rt60Seconds", g.reverb?.rt60Seconds);
    range("augmentation.reverb.wet", g.reverb?.wet);
    probability("augmentation.microphone.probability", g.microphone?.probability);
    range("augmentation.microphone.highpassHz", g.microphone?.highpassHz);
    range("augmentation.microphone.lowpassHz", g.microphone?.lowpassHz);
    probability("augmentation.microphone.clipProbability", g.microphone?.clipProbability);
    range("augmentation.microphone.clipDrive", g.microphone?.clipDrive);
    if (isNum(a.sampleRate) && g.microphone?.lowpassHz?.[1] >= a.sampleRate / 2) {
      errors.push("augmentation.microphone.lowpassHz must stay below sampleRate / 2 (the Nyquist frequency)");
    }
    probability("augmentation.noise.probability", g.noise?.probability);
    range("augmentation.noise.snrDb", g.noise?.snrDb);
    const types = g.noise?.types ?? {};
    for (const [type, weight] of Object.entries(types)) {
      if (!NOISE_TYPES.includes(type as NoiseType)) errors.push(`augmentation.noise.types: unknown type "${type}"`);
      if (!isNum(weight) || weight < 0) errors.push(`augmentation.noise.types.${type} must be a weight >= 0`);
    }
    if (!Object.values(types).some((w) => isNum(w) && w > 0)) errors.push("augmentation.noise.types needs a weight > 0");
    range("augmentation.noiseFloorDbfs", g.noiseFloorDbfs);
    range("augmentation.silenceLevelDbfs", g.silenceLevelDbfs);
  }

  if (!c.demo || !Array.isArray(c.demo.voices) || c.demo.voices.length === 0) errors.push("demo.voices is required");
  if (!c.demo || !Number.isInteger(c.demo.samplesPerClass) || c.demo.samplesPerClass < 1) {
    errors.push("demo.samplesPerClass must be an integer >= 1");
  }
  return errors;
}

/**
 * A fingerprint of every setting that changes the audio itself. Sample counts
 * and demo settings are excluded, so you can raise `samples` and resume
 * without regenerating what already exists.
 */
export function configHash(config: Config): string {
  const relevant = {
    ...config,
    classes: config.classes.map(({ samples: _samples, ...rest }) => rest),
    demo: undefined,
  };
  return createHash("sha256").update(JSON.stringify(relevant)).digest("hex").slice(0, 16);
}

export function splitOfVoice(config: Config): Map<string, Split> {
  const map = new Map<string, Split>();
  for (const split of SPLITS) for (const voice of config.voices[split]) map.set(voice, split);
  return map;
}

export function allVoices(config: Config): string[] {
  return SPLITS.flatMap((split) => config.voices[split]);
}

/** Share of voices in each split, e.g. { training: 0.71, validation: 0.14, testing: 0.14 }. */
export function splitFractions(config: Config): Record<Split, number> {
  const total = allVoices(config).length;
  return {
    training: config.voices.training.length / total,
    validation: config.voices.validation.length / total,
    testing: config.voices.testing.length / total,
  };
}

/** Kokoro voice ids encode accent and gender: a=American, b=British, f=female, m=male. */
export function describeVoice(voice: string): { accent: "american" | "british"; gender: "female" | "male" } {
  return {
    accent: voice.startsWith("b") ? "british" : "american",
    gender: voice[1] === "m" ? "male" : "female",
  };
}
