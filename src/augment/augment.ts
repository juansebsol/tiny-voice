/**
 * Data augmentation: turning one clean TTS recording into something that
 * sounds like it came from a real microphone in a real room.
 *
 * The code has two halves:
 *  1. `sample*Params()` draws random settings from a seeded RNG. They are
 *     plain data and get written to the manifest, so every sample can be
 *     explained afterwards.
 *  2. `render*Window()` applies those settings to audio.
 *
 * Signal chain for a speech sample:
 *
 *   speech ─► room reverb ─► set loudness ─► place in 2 s window ─► + background noise
 *          ─► microphone (band-limit, optional clipping) ─► + electronic noise floor ─► peak safety
 */
import type { AugmentationConfig, NoiseType, Split } from "../config.ts";
import { biquad, convolve, dbToGain, mixInto, peak, rms, scaleInPlace } from "../audio/dsp.ts";
import { Rng } from "../random.ts";
import { generateNoise, type NoisePool, type ProceduralNoise } from "./noise.ts";

export interface ReverbParams {
  rt60Seconds: number;
  wet: number;
}
export interface MicParams {
  highpassHz: number;
  lowpassHz: number;
  clipDrive: number | null;
}
export interface NoiseParams {
  type: NoiseType;
  /** Speech samples: noise level relative to the speech. */
  snrDb: number | null;
  /** Silence samples: absolute level. */
  levelDbfs: number | null;
  file?: string;
  fileOffsetSeconds?: number;
}
export interface AugmentParams {
  speechLevelDbfs: number | null;
  /** 0 = speech starts as early as allowed, 1 = ends as late as allowed. */
  position: number;
  reverb: ReverbParams | null;
  mic: MicParams | null;
  noise: NoiseParams | null;
  noiseFloorDbfs: number;
  /** Extra attenuation applied at the end to avoid clipping (0 = none). */
  safetyGainDb: number;
}

export interface WindowContext {
  sampleRate: number;
  windowSamples: number;
  marginSamples: number;
  split: Split;
  noisePool: NoisePool;
}

export interface RenderedWindow {
  audio: Float32Array;
  /** The dry speech placed at the same spot, with no effects. Used by demo mode only. */
  clean: Float32Array | null;
  /** Where the speech sits inside the window, in seconds (null for silence). */
  speech: { start: number; end: number } | null;
  params: AugmentParams;
}

function pickNoiseType(rng: Rng, aug: AugmentationConfig, pool: NoisePool): NoiseType {
  const weights = { ...aug.noise.types };
  if (pool.size === 0) delete weights.file; // no recordings in noise/: procedural noise only
  return rng.weighted(weights);
}

function sampleMic(rng: Rng, aug: AugmentationConfig): MicParams | null {
  if (!rng.chance(aug.microphone.probability)) return null;
  return {
    highpassHz: rng.range(aug.microphone.highpassHz),
    lowpassHz: rng.range(aug.microphone.lowpassHz),
    clipDrive: rng.chance(aug.microphone.clipProbability) ? rng.range(aug.microphone.clipDrive) : null,
  };
}

export function sampleSpeechParams(rng: Rng, aug: AugmentationConfig, pool: NoisePool): AugmentParams {
  return {
    speechLevelDbfs: rng.range(aug.speechLevelDbfs),
    position: rng.next(),
    reverb: rng.chance(aug.reverb.probability)
      ? { rt60Seconds: rng.range(aug.reverb.rt60Seconds), wet: rng.range(aug.reverb.wet) }
      : null,
    mic: sampleMic(rng, aug),
    noise: rng.chance(aug.noise.probability)
      ? { type: pickNoiseType(rng, aug, pool), snrDb: rng.range(aug.noise.snrDb), levelDbfs: null }
      : null,
    noiseFloorDbfs: rng.range(aug.noiseFloorDbfs),
    safetyGainDb: 0,
  };
}

export function sampleSilenceParams(rng: Rng, aug: AugmentationConfig, pool: NoisePool): AugmentParams {
  return {
    speechLevelDbfs: null,
    position: 0,
    reverb: null,
    mic: sampleMic(rng, aug),
    noise: { type: pickNoiseType(rng, aug, pool), snrDb: null, levelDbfs: rng.range(aug.silenceLevelDbfs) },
    noiseFloorDbfs: rng.range(aug.noiseFloorDbfs),
    safetyGainDb: 0,
  };
}

/**
 * Builds a synthetic room impulse response: the "echo fingerprint" of a room.
 * It is a direct-path click followed by exponentially decaying noise. RT60 is
 * the time the reverb takes to fade by 60 dB: about 0.2 s in a furnished
 * bedroom and 0.6 s or more in a tiled kitchen.
 */
function roomImpulse(rng: Rng, reverb: ReverbParams, sampleRate: number): Float32Array {
  const length = Math.max(2, Math.round(0.7 * reverb.rt60Seconds * sampleRate)); // ~-42 dB is quiet enough
  const preDelay = Math.round(rng.uniform(0.002, 0.01) * sampleRate);
  const tail = new Float32Array(length);
  let energy = 0;
  for (let i = preDelay; i < length; i++) {
    const t = i / sampleRate;
    tail[i] = rng.gaussian() * Math.exp((-6.908 * t) / reverb.rt60Seconds); // ln(1000) = 6.908 → -60 dB at RT60
    energy += tail[i]! * tail[i]!;
  }
  const ir = scaleInPlace(tail, reverb.wet / Math.sqrt(energy || 1));
  ir[0]! += 1 - reverb.wet; // the direct sound
  return ir;
}

function applyMicrophone(x: Float32Array, mic: MicParams, sampleRate: number): Float32Array {
  let y = biquad(x, sampleRate, "highpass", mic.highpassHz);
  y = biquad(y, sampleRate, "lowpass", mic.lowpassHz);
  if (mic.clipDrive !== null) {
    // Soft clipping (tanh), like an overdriven pre-amp. Gain is chosen so the
    // loudest peak is pushed `clipDrive` times into saturation.
    const p = peak(y) || 1;
    const g = mic.clipDrive / p;
    const restore = p / Math.tanh(mic.clipDrive);
    for (let i = 0; i < y.length; i++) y[i] = Math.tanh(y[i]! * g) * restore;
  }
  return y;
}

function backgroundNoise(noise: NoiseParams, ctx: WindowContext, rng: Rng): Float32Array {
  if (noise.type === "file") {
    const seg = ctx.noisePool.segment(ctx.split, ctx.windowSamples, rng);
    noise.file = seg.file;
    noise.fileOffsetSeconds = Number(seg.offsetSeconds.toFixed(3));
    return seg.samples;
  }
  return generateNoise(noise.type as ProceduralNoise, ctx.windowSamples, ctx.sampleRate, rng);
}

/** Final stages shared by speech and silence: microphone, electronic noise floor, peak safety. */
function finish(window: Float32Array, params: AugmentParams, ctx: WindowContext, rng: Rng): Float32Array {
  let out = params.mic ? applyMicrophone(window, params.mic, ctx.sampleRate) : window;
  const floor = dbToGain(params.noiseFloorDbfs);
  for (let i = 0; i < out.length; i++) out[i]! += rng.gaussian() * floor;
  const p = peak(out);
  if (p > 0.98) {
    params.safetyGainDb = Number((20 * Math.log10(0.98 / p)).toFixed(2));
    out = scaleInPlace(out, 0.98 / p);
  }
  return out;
}

/**
 * Places speech inside the window. `speech` must already fit:
 * length <= windowSamples - 2 × marginSamples. The command is never truncated.
 */
export function renderSpeechWindow(
  speech: Float32Array,
  params: AugmentParams,
  ctx: WindowContext,
  rng: Rng,
  withClean = false,
): RenderedWindow {
  const free = ctx.windowSamples - 2 * ctx.marginSamples - speech.length;
  if (free < 0) throw new Error("Speech is longer than the window allows; it must be shortened before rendering");
  const offset = ctx.marginSamples + Math.round(params.position * free);
  const target = dbToGain(params.speechLevelDbfs ?? -20);

  let wet = speech;
  if (params.reverb) wet = convolve(speech, roomImpulse(rng, params.reverb, ctx.sampleRate));
  // Measure loudness on the speech portion only, so a long reverb tail does not distort it.
  wet = scaleInPlace(wet.slice(), target / (rms(wet, 0, speech.length) || 1));

  const window = new Float32Array(ctx.windowSamples);
  mixInto(window, wet, 1, offset); // a reverb tail past the window end is simply cut off

  let clean: Float32Array | null = null;
  if (withClean) {
    clean = new Float32Array(ctx.windowSamples);
    mixInto(clean, speech, target / (rms(speech) || 1), offset);
  }

  if (params.noise) {
    const noise = backgroundNoise(params.noise, ctx, rng);
    mixInto(window, noise, target / dbToGain(params.noise.snrDb ?? 20)); // SNR: speech level ÷ noise level
  }

  return {
    audio: finish(window, params, ctx, rng),
    clean,
    speech: { start: offset / ctx.sampleRate, end: (offset + speech.length) / ctx.sampleRate },
    params,
  };
}

export function renderSilenceWindow(params: AugmentParams, ctx: WindowContext, rng: Rng): RenderedWindow {
  const window = new Float32Array(ctx.windowSamples);
  if (params.noise) {
    const noise = backgroundNoise(params.noise, ctx, rng);
    mixInto(window, noise, dbToGain(params.noise.levelDbfs ?? -60));
  }
  return { audio: finish(window, params, ctx, rng), clean: null, speech: null, params };
}
