import assert from "node:assert/strict";
import { test } from "node:test";
import { biquad, gainToDb, rms, trimSilence } from "../src/audio/dsp.ts";
import { resample } from "../src/audio/resample.ts";
import { decodeWav, encodeWav } from "../src/audio/wav.ts";

const sine = (freq: number, rate: number, seconds: number, amp = 0.5) =>
  Float32Array.from({ length: Math.round(rate * seconds) }, (_, i) => amp * Math.sin((2 * Math.PI * freq * i) / rate));

/** Counts upward zero crossings to estimate a sine's frequency. */
const frequencyOf = (x: Float32Array, rate: number) => {
  let crossings = 0;
  for (let i = 1; i < x.length; i++) if (x[i - 1]! < 0 && x[i]! >= 0) crossings++;
  return crossings / (x.length / rate);
};

test("WAV round trip keeps format and samples (16 kHz, mono, 16-bit)", () => {
  const input = sine(440, 16000, 0.5);
  const wav = encodeWav(input, 16000);
  assert.equal(wav.length, 44 + input.length * 2);
  const { info, samples } = decodeWav(wav);
  assert.deepEqual(info, { audioFormat: 1, channels: 1, sampleRate: 16000, bitsPerSample: 16, frames: input.length });
  for (let i = 0; i < input.length; i++) assert.ok(Math.abs(samples[i]! - input[i]!) < 1e-4);
});

test("resampling 24 kHz → 16 kHz keeps a 1 kHz tone intact", () => {
  const out = resample(sine(1000, 24000, 1), 24000, 16000);
  assert.equal(out.length, 16000);
  assert.ok(Math.abs(frequencyOf(out, 16000) - 1000) < 2);
  // RMS of a 0.5-amplitude sine is 0.354; ignore the filter's ramp at both ends.
  assert.ok(Math.abs(rms(out, 500, 15500) - 0.5 / Math.SQRT2) < 0.01);
});

test("resampling removes content above the new Nyquist frequency (anti-aliasing)", () => {
  // 10 kHz cannot exist at 16 kHz (Nyquist = 8 kHz). Naive decimation would fold it to 6 kHz.
  const out = resample(sine(10000, 24000, 1), 24000, 16000);
  assert.ok(gainToDb(rms(out, 500, 15500) / (0.5 / Math.SQRT2)) < -40);
});

test("resampling from a faster rate shifts pitch up", () => {
  const factor = 2 ** (2 / 12); // two semitones
  const out = resample(sine(500, 24000, 1), 24000 * factor, 16000);
  assert.ok(Math.abs(frequencyOf(out, 16000) - 500 * factor) < 3);
});

test("trimSilence removes leading and trailing silence but keeps the sound", () => {
  const x = new Float32Array(24000);
  x.set(sine(300, 24000, 0.5), 6000);
  const trimmed = trimSilence(x, 24000, { padSeconds: 0 });
  assert.ok(Math.abs(trimmed.length - 12000) <= 240, `got ${trimmed.length}`);
});

test("biquad low-pass attenuates high frequencies and passes low ones", () => {
  const low = biquad(sine(200, 16000, 1), 16000, "lowpass", 2000);
  const high = biquad(sine(6000, 16000, 1), 16000, "lowpass", 2000);
  assert.ok(gainToDb(rms(low, 1000) / rms(sine(200, 16000, 1))) > -0.5);
  assert.ok(gainToDb(rms(high, 1000) / rms(sine(6000, 16000, 1))) < -15);
});
