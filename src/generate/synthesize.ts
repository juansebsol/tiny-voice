/**
 * Turns one planned sample into audio plus its manifest metadata.
 *
 *   text ──Kokoro──► 24 kHz speech ──trim silence──► resample to 16 kHz (+ pitch shift)
 *        ──augment──► 2 s, 16 kHz mono window
 */
import { describeVoice, type Config } from "../config.ts";
import { trimSilence } from "../audio/dsp.ts";
import { resample } from "../audio/resample.ts";
import {
  renderSilenceWindow,
  renderSpeechWindow,
  sampleSilenceParams,
  sampleSpeechParams,
  type RenderedWindow,
  type WindowContext,
} from "../augment/augment.ts";
import type { NoisePool } from "../augment/noise.ts";
import type { ManifestEntry } from "../dataset/manifest.ts";
import { Rng, seedFrom } from "../random.ts";
import type { PlannedSample } from "./plan.ts";
import type { Tts } from "./tts.ts";

const MAX_ATTEMPTS = 4;

export interface Recording {
  text: string;
  speech: Float32Array;
  kokoroSpeed: number;
  pitchSemitones: number;
  tempo: number;
  attempts: number;
}

export interface SynthesisContext {
  config: Config;
  tts: Tts | null;
  noisePool: NoisePool;
  /** Variants of one recording are generated back to back, so we keep the last one. */
  lastRecording?: { id: string; recording: Recording };
}

export interface SynthesisResult {
  window: RenderedWindow;
  entry: Omit<ManifestEntry, "sha256">;
}

const round = (n: number, digits = 3) => Number(n.toFixed(digits));

/**
 * Speaks one phrase. Kokoro controls tempo (`speed`) but not pitch, so we
 * shift pitch while resampling. Raising pitch that way also speeds speech up,
 * so we ask Kokoro for `tempo / pitchFactor` to land on the tempo we want.
 * If the result does not fit the window, we speak faster and retry; the
 * command is never cut off.
 */
export async function renderRecording(sample: PlannedSample, ctx: SynthesisContext): Promise<Recording> {
  const { config, tts } = ctx;
  if (!tts || !sample.voice) throw new Error(`${sample.id}: TTS sample without a TTS engine or voice`);
  const cls = config.classes.find((c) => c.label === sample.label)!;
  const rng = new Rng(seedFrom(config.seed, sample.recordingId));
  const text = rng.pick(cls.phrases!);
  const tempo = rng.range(config.augmentation.tempo);
  const pitchSemitones = rng.range(config.augmentation.pitchSemitones);
  const pitchFactor = 2 ** (pitchSemitones / 12);

  const { sampleRate, windowSeconds, edgeMarginSeconds } = config.audio;
  const maxSamples = Math.floor((windowSeconds - 2 * edgeMarginSeconds) * sampleRate);
  let kokoroSpeed = tempo / pitchFactor;

  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    const raw = await tts.render(text, sample.voice, kokoroSpeed);
    const trimmed = trimSilence(raw.samples, raw.sampleRate);
    if (trimmed.length === 0) throw new Error(`${sample.id}: Kokoro returned silence for "${text}"`);
    // Treating the audio as if it were recorded at a higher rate raises its pitch.
    const speech = resample(trimmed, raw.sampleRate * pitchFactor, sampleRate);
    if (speech.length <= maxSamples) {
      return { text, speech, kokoroSpeed: round(kokoroSpeed), pitchSemitones: round(pitchSemitones, 2), tempo: round(kokoroSpeed * pitchFactor), attempts: attempt };
    }
    kokoroSpeed *= (speech.length / maxSamples) * 1.05;
  }
  throw new Error(
    `${sample.id}: "${text}" does not fit in ${windowSeconds - 2 * edgeMarginSeconds}s of speech even when spoken faster. Use a shorter phrase.`,
  );
}

export async function synthesize(sample: PlannedSample, ctx: SynthesisContext, withClean = false): Promise<SynthesisResult> {
  const { config, noisePool } = ctx;
  const { sampleRate, windowSeconds, edgeMarginSeconds } = config.audio;
  const windowCtx: WindowContext = {
    sampleRate,
    windowSamples: Math.round(windowSeconds * sampleRate),
    marginSamples: Math.round(edgeMarginSeconds * sampleRate),
    split: sample.split,
    noisePool,
  };
  // The augmentation seed depends on the sample id, so each variant of a recording sounds different.
  const rng = new Rng(seedFrom(config.seed, sample.id, "augment"));

  let window: RenderedWindow;
  let recording: Recording | null = null;
  if (sample.source === "tts") {
    if (ctx.lastRecording?.id === sample.recordingId) {
      recording = ctx.lastRecording.recording;
    } else {
      recording = await renderRecording(sample, ctx);
      ctx.lastRecording = { id: sample.recordingId, recording };
    }
    const params = sampleSpeechParams(rng, config.augmentation, noisePool);
    window = renderSpeechWindow(recording.speech, params, windowCtx, rng, withClean);
  } else {
    window = renderSilenceWindow(sampleSilenceParams(rng, config.augmentation, noisePool), windowCtx, rng);
  }

  const voiceInfo = sample.voice ? describeVoice(sample.voice) : null;
  return {
    window,
    entry: {
      id: sample.id,
      file: sample.file,
      label: sample.label,
      split: sample.split,
      source: sample.source,
      recordingId: sample.recordingId,
      variant: sample.variant,
      voice: sample.voice,
      accent: voiceInfo?.accent ?? null,
      gender: voiceInfo?.gender ?? null,
      text: recording?.text ?? null,
      speech: window.speech ? { start: round(window.speech.start), end: round(window.speech.end) } : null,
      tts: recording
        ? { kokoroSpeed: recording.kokoroSpeed, pitchSemitones: recording.pitchSemitones, tempo: recording.tempo, attempts: recording.attempts }
        : null,
      augmentation: roundParams(window.params),
      durationSeconds: window.audio.length / sampleRate,
    },
  };
}

/** Rounds numbers so the manifest stays readable. */
function roundParams<T>(value: T): T {
  return JSON.parse(JSON.stringify(value, (_k, v) => (typeof v === "number" ? round(v) : v))) as T;
}
