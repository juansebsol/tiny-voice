/**
 * Settings for the acoustic-embedding encoder (config/encoder.json): which
 * corpus words to use, which words are held out for evaluation, the model
 * shape, training and augmentation.
 */
import { readFileSync } from "node:fs";
import type { Range } from "../config.ts";

export const ENCODER_CONFIG_PATH = "config/encoder.json";

export interface BlockConfig {
  filters: number;
  stride: number;
}

export interface ModelConfig {
  stem: { filters: number; kernel: [number, number]; strides: [number, number] };
  blocks: BlockConfig[];
  embeddingDim: number;
}

export type LossName = "ge2e" | "triplet" | "softmax";

export interface TrainingConfig {
  loss: LossName;
  wordsPerBatch: number;
  clipsPerWord: number;
  epochs: number;
  stepsPerEpoch: number;
  learningRate: number;
  minLearningRate: number;
  warmupSteps: number;
  weightDecay: number;
  tripletMargin: number;
  evalEverySteps: number;
  /** Augmentation strength ramps from 0 to 1 over this many steps. */
  curriculumSteps: number;
}

export type NoiseSource = "speechCommandsNoise" | "babble" | "white" | "pink" | "brown" | "hum" | "fan";

export interface AugmentationConfig {
  probabilityNoise: number;
  snrDb: Range;
  noiseMix: Record<NoiseSource, number>;
  babbleTalkers: Range;
  probabilityReverb: number;
  rt60Seconds: Range;
  reverbWet: Range;
  probabilityEq: number;
  eqTiltDb: Range;
  eqBumpDb: Range;
  highpassHz: Range;
  lowpassHz: Range;
  tempo: Range;
  shiftFrames: number;
  specAugment: { timeMasks: number; maxTimeMask: number; freqMasks: number; maxFreqMask: number };
  noiseFloorDb: Range;
}

export interface EncoderConfig {
  seed: number;
  mswc: {
    minClipsPerWord: number;
    clipsPerWord: number;
    maxClipsPerSpeaker: number;
    minWordLength: number;
    targetTrainWords: number;
    devWords: number;
    testWords: number;
  };
  heldOut: { speechCommands: string[]; inventedNames: string[] };
  model: ModelConfig;
  training: TrainingConfig;
  augmentation: AugmentationConfig;
  evaluation: {
    episodes: number;
    ways: number;
    shots: number[];
    queriesPerWord: number;
    unknownWords: number;
    targetFalseAcceptRates: number[];
  };
}

export function loadEncoderConfig(file = ENCODER_CONFIG_PATH): EncoderConfig {
  const config = JSON.parse(readFileSync(file, "utf8")) as EncoderConfig;
  if (!["ge2e", "triplet", "softmax"].includes(config.training.loss)) throw new Error(`${file}: unknown loss "${config.training.loss}"`);
  if (config.training.clipsPerWord < 2) throw new Error(`${file}: training.clipsPerWord must be at least 2`);
  return config;
}

/**
 * True if a corpus word must stay out of training: a held-out word itself, its
 * plural, or (for held-out words of 4+ letters) a close variant that starts
 * with it and adds at most 3 letters ("house" → "houses", "housed").
 */
export function isHeldOut(word: string, config: EncoderConfig): boolean {
  return [...config.heldOut.speechCommands, ...config.heldOut.inventedNames].some((h) => isVariantOf(word, h));
}

/** `word` is `base`, its plural, or (bases of 4+ letters) `base` plus at most 3 letters. */
export function isVariantOf(word: string, base: string): boolean {
  if (word === base || word === `${base}s` || word === `${base}es`) return true;
  return base.length >= 4 && word.startsWith(base) && word.length - base.length <= 3;
}

/** Either word is a variant of the other ("garden" / "gardens"). */
export function areRelated(a: string, b: string): boolean {
  return isVariantOf(a, b) || isVariantOf(b, a);
}
