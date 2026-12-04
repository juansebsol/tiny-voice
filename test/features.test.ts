import { test } from "node:test";
import assert from "node:assert/strict";
import { Readable } from "node:stream";
import {
  FEATURE_SIZE,
  FEATURE_SPEC,
  FRAMES,
  MEL_BINS,
  MEL_FILTERS,
  dequantizeDb,
  framesIn,
  hzToMel,
  logMelFramesU8,
  logMelU8,
  melPower,
  melToHz,
  mfccFromDb,
  normalizeForModel,
  powerToDb,
  quantizeDb,
  u8ToDb,
} from "../src/features/logmel.ts";
import { readTar } from "../src/corpus/tar.ts";

const sine = (hz: number, amp = 1, length: number = FEATURE_SPEC.clipSamples) =>
  Float32Array.from({ length }, (_, i) => amp * Math.sin((2 * Math.PI * hz * i) / FEATURE_SPEC.sampleRate));

test("shape: 1 s → 49 frames × 40 Mel bins", () => {
  assert.equal(FRAMES, 49);
  assert.equal(MEL_BINS, 40);
  assert.equal(FEATURE_SIZE, 1960);
  assert.equal(logMelU8(new Float32Array(16000)).length, 1960);
  assert.throws(() => melPower(new Float32Array(16001)), /expected at most/);
});

test("a full-scale sine reads about 0 dB in the Mel band that contains it", () => {
  const p = melPower(sine(1000));
  const frame = p.subarray(20 * MEL_BINS, 21 * MEL_BINS);
  const loudest = frame.indexOf(Math.max(...frame));
  // The band whose triangle peaks nearest to 1 kHz.
  const centres = MEL_FILTERS.map((_, m) => melToHz(hzToMel(FEATURE_SPEC.fMin) + ((hzToMel(FEATURE_SPEC.fMax) - hzToMel(FEATURE_SPEC.fMin)) * (m + 1)) / (MEL_BINS + 1)));
  const expected = centres.reduce((best, c, m) => (Math.abs(c - 1000) < Math.abs(centres[best] - 1000) ? m : best), 0);
  assert.ok(Math.abs(loudest - expected) <= 1, `loudest band ${loudest}, expected ≈${expected}`);
  const db = powerToDb(frame[loudest]);
  assert.ok(db > -3 && db < 1.5, `peak band ${db.toFixed(2)} dB`);
  // −20 dB amplitude → −20 dB power.
  const quiet = melPower(sine(1000, 0.1)).subarray(20 * MEL_BINS, 21 * MEL_BINS);
  assert.ok(Math.abs(powerToDb(quiet[loudest]) - (db - 20)) < 0.01);
});

test("digital silence sits at the floor; quantisation is 0.5 dB", () => {
  const q = logMelU8(new Float32Array(16000));
  assert.ok(q.every((v) => v === 0));
  for (const db of [-110, -63.2, -20, 0, 17.5]) assert.ok(Math.abs(dequantizeDb(quantizeDb(db)) - db) <= 0.25);
  assert.equal(quantizeDb(99), 255);
});

test("long recordings: framesIn and logMelFramesU8 agree with the 1 s case", () => {
  assert.equal(framesIn(16000), 49);
  assert.equal(framesIn(479), 0);
  const long = sine(440, 0.5, 48000);
  const frames = logMelFramesU8(long);
  assert.equal(frames.length, framesIn(48000) * MEL_BINS);
  assert.deepEqual(frames.subarray(0, FEATURE_SIZE), logMelU8(long.subarray(0, 16000)));
});

test("model normalisation ignores volume", () => {
  const a = new Float32Array(FEATURE_SIZE);
  const b = new Float32Array(FEATURE_SIZE);
  // Real recordings always have a noise floor; a pure sine would push far-away
  // bands below the −110 dB clamp, which does not scale with volume.
  let seed = 1;
  const hiss = Float32Array.from({ length: 16000 }, () => ((seed = (seed * 16807) % 2147483647) / 2147483647 - 0.5) * 0.01);
  const voice = (gain: number) => sine(700, 0.5).map((v, i) => gain * (v + hiss[i]));
  normalizeForModel(u8ToDb(logMelU8(voice(1))), a);
  normalizeForModel(u8ToDb(logMelU8(voice(0.1))), b);
  let maxDiff = 0;
  for (let i = 0; i < FEATURE_SIZE; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
  assert.ok(maxDiff <= 0.03, `max difference ${maxDiff}`); // only 0.5 dB rounding left
  // Bands are relative to the loudest frame's *mean*, so a strong band can exceed 0.
  assert.ok(a.every(Number.isFinite) && Math.min(...a) >= FEATURE_SPEC.modelFloor);
});

test("MFCCs are mean-normalised per coefficient", () => {
  const m = mfccFromDb(u8ToDb(logMelU8(sine(300, 0.3))));
  assert.equal(m.length, FRAMES * 13);
  for (let c = 0; c < 13; c++) {
    let sum = 0;
    for (let t = 0; t < FRAMES; t++) sum += m[t * 13 + c];
    assert.ok(Math.abs(sum / FRAMES) < 1e-4);
  }
});

test("tar reader: ustar entries, long names, end marker", async () => {
  const block = (name: string, body: Buffer, type = "0") => {
    const h = Buffer.alloc(512);
    h.write(name.slice(0, 100), 0);
    h.write(body.length.toString(8).padStart(11, "0") + "\0", 124);
    h.write(type, 156);
    h.write("ustar\0", 257);
    return Buffer.concat([h, body, Buffer.alloc((512 - (body.length % 512)) % 512)]);
  };
  const longName = `./words/${"x".repeat(150)}.wav`;
  const archive = Buffer.concat([
    block("./a/one.wav", Buffer.from("hello")),
    block("././@LongLink", Buffer.from(longName + "\0"), "L"),
    block("truncated-name", Buffer.alloc(1000, 7)),
    block("dir/", Buffer.alloc(0), "5"),
    Buffer.alloc(1024),
  ]);
  // Feed it in awkward 100-byte chunks to exercise buffering.
  const chunks = Array.from({ length: Math.ceil(archive.length / 100) }, (_, i) => archive.subarray(i * 100, (i + 1) * 100));
  const entries = [];
  for await (const e of readTar(Readable.from(chunks))) entries.push(e);
  assert.deepEqual(entries.map((e) => e.name), ["a/one.wav", longName.replace(/^\.\//, "")]);
  assert.equal(entries[0].data.toString(), "hello");
  assert.equal(entries[1].data.length, 1000);
});
