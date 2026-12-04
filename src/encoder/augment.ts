/**
 * Training-time augmentation in the Mel-power domain.
 *
 * WHY: the encoder must recognise a word whether it is spoken fast or slow,
 * near or far, in a quiet bedroom or next to a TV. Training on many randomly
 * distorted copies of every clip teaches it to ignore those differences.
 *
 * WHY HERE: we store features, not audio (see corpus/store.ts), so effects are
 * applied to the Mel power spectrogram. For sounds that don't correlate,
 * power adds, so mixing noise power into speech power is a close stand-in for
 * mixing the waveforms. Equalisation is a per-band gain. Reverb is modelled
 * as each band's energy decaying exponentially (that is what RT60 measures).
 * Tempo is a resampling of the time axis. This is an approximation (it
 * ignores phase), but it is standard practice and keeps augmentation cheap
 * enough to run fresh for every batch.
 *
 * Augmentation is never applied at evaluation time.
 */
import { generateNoise, type ProceduralNoise } from "../augment/noise.ts";
import { FEATURE_SPEC, FRAMES, MEL_BINS, FEATURE_SIZE, hzToMel, melToHz, logMelFramesU8, normalizeForModel, dequantizeDb } from "../features/logmel.ts";
import { Rng, seedFrom } from "../random.ts";
import type { AugmentationConfig, NoiseSource } from "./config.ts";

const HOP_SECONDS = FEATURE_SPEC.frameStep / FEATURE_SPEC.sampleRate;
const BAND_HZ = Array.from({ length: MEL_BINS }, (_, m) => {
  const lo = hzToMel(FEATURE_SPEC.fMin);
  const hi = hzToMel(FEATURE_SPEC.fMax);
  return melToHz(lo + ((hi - lo) * (m + 1)) / (MEL_BINS + 1));
});

/** A long noise recording as Mel power frames [frames × MEL_BINS]. */
export interface NoiseTrack {
  name: string;
  power: Float32Array;
  frames: number;
}

export function u8FramesToPower(frames: Uint8Array): Float32Array {
  const out = new Float32Array(frames.length);
  for (let i = 0; i < frames.length; i++) out[i] = 10 ** (dequantizeDb(frames[i]) / 10);
  return out;
}

/** 20 s of each procedural noise type (generated once, deterministic). */
export function proceduralNoiseTracks(seed: number): Map<ProceduralNoise, NoiseTrack> {
  const tracks = new Map<ProceduralNoise, NoiseTrack>();
  for (const type of ["white", "pink", "brown", "hum", "fan"] as ProceduralNoise[]) {
    const audio = generateNoise(type, FEATURE_SPEC.sampleRate * 20, FEATURE_SPEC.sampleRate, new Rng(seedFrom(seed, "noise", type)));
    for (let i = 0; i < audio.length; i++) audio[i] *= 0.05;
    const power = u8FramesToPower(logMelFramesU8(audio));
    tracks.set(type, { name: type, power, frames: power.length / MEL_BINS });
  }
  return tracks;
}

export interface NoiseBank {
  speechCommandsNoise: NoiseTrack[];
  procedural: Map<ProceduralNoise, NoiseTrack>;
  /** Random training clip (uint8 features) for babble: several other people talking. */
  babbleClip: (rng: Rng) => Uint8Array;
}

/** What was applied to one clip (for debugging and the demo). */
export interface AugmentInfo {
  tempo: number;
  shift: number;
  reverb: boolean;
  noise: NoiseSource | null;
  snrDb: number | null;
  eq: boolean;
}

export class Augmenter {
  readonly #cfg: AugmentationConfig;
  readonly #bank: NoiseBank;
  // Scratch buffers, reused for every clip.
  readonly #db = new Float64Array(FEATURE_SIZE);
  readonly #warped = new Float64Array(FEATURE_SIZE);
  readonly #power = new Float64Array(FEATURE_SIZE);
  readonly #noise = new Float64Array(FEATURE_SIZE);
  readonly #gainDb = new Float64Array(MEL_BINS);

  constructor(cfg: AugmentationConfig, bank: NoiseBank) {
    this.#cfg = cfg;
    this.#bank = bank;
  }

  /**
   * Augment one clip and write the normalised model input into `out` at `offset`.
   * `strength` (0–1) scales every effect. Training ramps it up from 0 (a curriculum):
   * a fresh network facing full-strength distortion finds no signal and stalls at
   * chance level (measured: loss 3.94 → 3.83 in 400 steps, versus 3.68 → 2.66 in
   * 200 steps without augmentation). Easing in avoids that.
   */
  apply(clip: Uint8Array, rng: Rng, out: Float32Array, offset: number, strength = 1): AugmentInfo {
    const cfg = this.#cfg;
    const db = this.#db;
    for (let i = 0; i < FEATURE_SIZE; i++) db[i] = dequantizeDb(clip[i]);

    // Per-band background level (10th percentile over time) fills frames that tempo/shift move in.
    const floor = new Float64Array(MEL_BINS);
    const column = new Float64Array(FRAMES);
    for (let m = 0; m < MEL_BINS; m++) {
      for (let t = 0; t < FRAMES; t++) column[t] = db[t * MEL_BINS + m];
      column.sort();
      floor[m] = column[Math.floor(FRAMES * 0.1)];
    }

    // Where is the speech? Frames within 25 dB of the loudest frame. These must never leave the window.
    const energy = new Float64Array(FRAMES);
    let maxEnergy = -Infinity;
    for (let t = 0; t < FRAMES; t++) {
      let e = 0;
      for (let m = 0; m < MEL_BINS; m++) e += 10 ** (db[t * MEL_BINS + m] / 10);
      energy[t] = 10 * Math.log10(e + 1e-12);
      maxEnergy = Math.max(maxEnergy, energy[t]);
    }
    let first = 0;
    let last = FRAMES - 1;
    while (first < last && energy[first] < maxEnergy - 25) first++;
    while (last > first && energy[last] < maxEnergy - 25) last--;
    const centre = (first + last) / 2;

    // 1. Tempo and time shift as one time-axis remap: output frame t reads source frame
    //    centre + (t − shift − centre)·tempo. Both are limited so speech is never cut off.
    let tempo = 1 + (rng.uniform(cfg.tempo[0], cfg.tempo[1]) - 1) * strength;
    const halfSpan = (last - first) / 2 / tempo;
    if (halfSpan > (FRAMES - 1) / 2) tempo = Math.min(1, (last - first) / (FRAMES - 1));
    const outFirst = centre - (centre - first) / tempo;
    const outLast = centre + (last - centre) / tempo;
    const shiftLimit = cfg.shiftFrames * strength;
    const minShift = Math.max(-shiftLimit, -outFirst);
    const maxShift = Math.min(shiftLimit, FRAMES - 1 - outLast);
    const shift = minShift <= maxShift ? rng.uniform(minShift, maxShift) : 0;
    const warped = this.#warped;
    for (let t = 0; t < FRAMES; t++) {
      const src = centre + (t - shift - centre) * tempo;
      const i0 = Math.floor(src);
      const frac = src - i0;
      for (let m = 0; m < MEL_BINS; m++) {
        const a = i0 >= 0 && i0 < FRAMES ? db[i0 * MEL_BINS + m] : floor[m];
        const b = i0 + 1 >= 0 && i0 + 1 < FRAMES ? db[(i0 + 1) * MEL_BINS + m] : floor[m];
        warped[t * MEL_BINS + m] = a + (b - a) * frac;
      }
    }
    const power = this.#power;
    for (let i = 0; i < FEATURE_SIZE; i++) power[i] = 10 ** (warped[i] / 10);

    // Speech level: mean frame energy over the speech frames.
    let speech = 0;
    let speechFrames = 0;
    for (let t = 0; t < FRAMES; t++) {
      let e = 0;
      for (let m = 0; m < MEL_BINS; m++) e += power[t * MEL_BINS + m];
      if (10 * Math.log10(e + 1e-12) >= maxEnergy - 25) {
        speech += e;
        speechFrames++;
      }
    }
    speech /= Math.max(1, speechFrames);

    // 2. Room reverb: each band's energy keeps ringing and decays by 60 dB over RT60 seconds
    //    (high bands a little faster, as in real rooms).
    const reverb = rng.chance(cfg.probabilityReverb * strength);
    if (reverb) {
      const rt60 = rng.uniform(cfg.rt60Seconds[0], cfg.rt60Seconds[1]);
      const wet = rng.uniform(cfg.reverbWet[0], cfg.reverbWet[1]) * strength;
      for (let m = 0; m < MEL_BINS; m++) {
        const decay = 10 ** ((-6 * HOP_SECONDS * (1 + (0.5 * m) / MEL_BINS)) / rt60);
        const gain = wet * (1 - decay); // normalised so a steady sound gains ≈ `wet` of its energy as reverb
        let tail = 0;
        for (let t = 0; t < FRAMES; t++) {
          const i = t * MEL_BINS + m;
          const dry = power[i];
          power[i] = dry + gain * tail;
          tail = decay * (tail + dry);
        }
      }
    }

    // 3. Background noise at a random signal-to-noise ratio.
    let noiseName: NoiseSource | null = null;
    let snrDb: number | null = null;
    if (rng.chance(cfg.probabilityNoise * strength)) {
      noiseName = rng.weighted(cfg.noiseMix);
      snrDb = rng.uniform(cfg.snrDb[1] - (cfg.snrDb[1] - cfg.snrDb[0]) * strength, cfg.snrDb[1]); // low SNRs unlock gradually
      this.#fillNoise(noiseName, rng);
      let noiseEnergy = 0;
      for (let i = 0; i < FEATURE_SIZE; i++) noiseEnergy += this.#noise[i];
      noiseEnergy /= FRAMES;
      const g = speech / (Math.max(noiseEnergy, 1e-20) * 10 ** (snrDb / 10));
      for (let i = 0; i < FEATURE_SIZE; i++) power[i] += g * this.#noise[i];
    }

    // 4. Microphone / channel colour: a spectral tilt, a resonance bump, high-pass and low-pass roll-off.
    const eq = rng.chance(cfg.probabilityEq * strength);
    if (eq) {
      const gainDb = this.#gainDb;
      const tilt = rng.uniform(cfg.eqTiltDb[0], cfg.eqTiltDb[1]) * strength;
      const bump = rng.uniform(cfg.eqBumpDb[0], cfg.eqBumpDb[1]) * strength;
      const bumpAt = rng.uniform(0, MEL_BINS - 1);
      const bumpWidth = rng.uniform(2, 6);
      const hp = rng.uniform(cfg.highpassHz[0], cfg.highpassHz[1]);
      const lp = rng.uniform(cfg.lowpassHz[0], cfg.lowpassHz[1]);
      for (let m = 0; m < MEL_BINS; m++) {
        const f = BAND_HZ[m];
        let g = tilt * (m / (MEL_BINS - 1) - 0.5) + bump * Math.exp(-0.5 * ((m - bumpAt) / bumpWidth) ** 2);
        if (f < hp) g -= Math.min(40, 12 * Math.log2(hp / f));
        if (f > lp) g -= Math.min(40, 12 * Math.log2(f / lp));
        gainDb[m] = 10 ** (g / 10);
      }
      for (let i = 0; i < FEATURE_SIZE; i++) power[i] *= gainDb[i % MEL_BINS];
    }

    // 5. Electronic noise floor of the microphone and ADC, relative to the speech level.
    const floorTrack = this.#bank.procedural.get("white")!;
    const floorDb = rng.uniform(cfg.noiseFloorDb[0], cfg.noiseFloorDb[1]);
    const floorStart = rng.int(0, floorTrack.frames - FRAMES);
    let floorEnergy = 0;
    for (let i = 0; i < FEATURE_SIZE; i++) floorEnergy += floorTrack.power[floorStart * MEL_BINS + i];
    const floorGain = (speech * 10 ** (floorDb / 10)) / (floorEnergy / FRAMES);
    for (let i = 0; i < FEATURE_SIZE; i++) power[i] += floorGain * floorTrack.power[floorStart * MEL_BINS + i];

    // 6. Back to dB, then SpecAugment: blank a few short time spans and frequency bands
    //    so the model can't depend on any single detail.
    let minDb = Infinity;
    for (let i = 0; i < FEATURE_SIZE; i++) {
      db[i] = 10 * Math.log10(power[i] + 1e-20);
      minDb = Math.min(minDb, db[i]);
    }
    const sa = cfg.specAugment;
    for (let k = 0; k < sa.timeMasks; k++) {
      const width = rng.int(0, Math.round(sa.maxTimeMask * strength));
      const start = rng.int(0, FRAMES - width);
      for (let t = start; t < start + width; t++) for (let m = 0; m < MEL_BINS; m++) db[t * MEL_BINS + m] = minDb;
    }
    for (let k = 0; k < sa.freqMasks; k++) {
      const width = rng.int(0, Math.round(sa.maxFreqMask * strength));
      const start = rng.int(0, MEL_BINS - width);
      for (let t = 0; t < FRAMES; t++) for (let m = start; m < start + width; m++) db[t * MEL_BINS + m] = minDb;
    }

    normalizeForModel(db, out, offset);
    return { tempo, shift, reverb, noise: noiseName, snrDb, eq };
  }

  /** Fill #noise with FRAMES frames of the chosen noise (Mel power). */
  #fillNoise(name: NoiseSource, rng: Rng): void {
    const noise = this.#noise;
    if (name === "babble") {
      noise.fill(0);
      const talkers = rng.int(this.#cfg.babbleTalkers[0], this.#cfg.babbleTalkers[1]);
      for (let k = 0; k < talkers; k++) {
        const clip = this.#bank.babbleClip(rng);
        const shift = rng.int(-FRAMES + 10, FRAMES - 10);
        const gain = 10 ** (rng.uniform(-6, 6) / 10);
        for (let t = 0; t < FRAMES; t++) {
          const s = t - shift;
          if (s < 0 || s >= FRAMES) continue;
          for (let m = 0; m < MEL_BINS; m++) noise[t * MEL_BINS + m] += gain * 10 ** (dequantizeDb(clip[s * MEL_BINS + m]) / 10);
        }
      }
      return;
    }
    const track = name === "speechCommandsNoise" ? rng.pick(this.#bank.speechCommandsNoise) : this.#bank.procedural.get(name as ProceduralNoise)!;
    const start = rng.int(0, Math.max(0, track.frames - FRAMES));
    for (let t = 0; t < FRAMES; t++) {
      const src = ((start + t) % track.frames) * MEL_BINS;
      for (let m = 0; m < MEL_BINS; m++) noise[t * MEL_BINS + m] = track.power[src + m];
    }
  }
}
