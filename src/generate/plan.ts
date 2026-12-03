/**
 * The plan: a deterministic list of every sample the dataset should contain.
 *
 * It is computed from the config alone, before any audio exists. That gives us
 * three things:
 *  - Resuming: compare the plan with the manifest and generate only what is missing.
 *  - No duplicates: every sample has a stable id.
 *  - No leakage: the split is decided by the voice (speaker), never at random
 *    per file. A speaker, and every variant of every recording they made, can
 *    only ever appear in one split.
 */
import { allVoices, splitOfVoice, type Config, type Split } from "../config.ts";
import { Rng, seedFrom } from "../random.ts";

export interface PlannedSample {
  id: string;
  label: string;
  source: "tts" | "noise";
  split: Split;
  voice: string | null;
  /** Position of this sample within its class (0-based). */
  index: number;
  recordingIndex: number;
  recordingId: string;
  variant: number;
  /** Relative path inside the dataset folder. */
  file: string;
}

const pad = (n: number) => String(n).padStart(4, "0");

export function buildPlan(config: Config): PlannedSample[] {
  const voiceSplit = splitOfVoice(config);
  const voices = allVoices(config);
  const perClass: PlannedSample[][] = [];

  for (const cls of config.classes) {
    // Each class cycles through every voice in a (seeded) shuffled order, so
    // every speaker gets an equal share of every class.
    const order = new Rng(seedFrom(config.seed, cls.label, "voice-order")).shuffle(voices);
    const samples: PlannedSample[] = [];
    for (let index = 0; index < cls.samples; index++) {
      if (cls.source === "tts") {
        const variants = config.tts.variantsPerRecording;
        const recordingIndex = Math.floor(index / variants);
        const variant = index % variants;
        const voice = order[recordingIndex % order.length]!;
        const split = voiceSplit.get(voice)!;
        const recordingId = `${cls.label}.${voice}.r${pad(recordingIndex)}`;
        const id = `${recordingId}.v${variant}`;
        samples.push({ id, label: cls.label, source: "tts", split, voice, index, recordingIndex, recordingId, variant, file: `${split}/${cls.label}/${id}.wav` });
      } else {
        // Noise has no speaker. It borrows the voice rotation only to get the same split proportions.
        const split = voiceSplit.get(order[index % order.length]!)!;
        const id = `${cls.label}.noise.${pad(index)}`;
        samples.push({ id, label: cls.label, source: "noise", split, voice: null, index, recordingIndex: index, recordingId: id, variant: 0, file: `${split}/${cls.label}/${id}.wav` });
      }
    }
    perClass.push(samples);
  }

  // Interleave classes (sample 0 of every class, then sample 1, ...) so that a
  // partial run, such as `--limit 30`, still covers all classes evenly.
  const plan: PlannedSample[] = [];
  const longest = Math.max(0, ...perClass.map((s) => s.length));
  for (let i = 0; i < longest; i++) for (const samples of perClass) if (samples[i]) plan.push(samples[i]!);
  return plan;
}
