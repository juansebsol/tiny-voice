/**
 * Invented-name evaluation set, synthesised with Kokoro.
 *
 *   npm run corpus:kokoro-names
 *
 * Real corpora contain real words. The product promise is about names nobody
 * has ever said to the model ("Jabba-dabba"), so we also test invented words,
 * including deliberately confusable pairs (Jabba-dabba / Jibba-jabba) that a
 * good system should keep apart or reject as ambiguous.
 *
 * SYNTHETIC, EVALUATION ONLY. Kokoro voices are much more consistent than
 * people: every take of a name by one voice differs only by the tempo, pitch
 * and timing we vary. Same-voice results on this set are therefore optimistic
 * and are reported separately from real-speech results. These names are in
 * config/encoder.json's held-out list, so they never reach training.
 *
 * Each name is rendered in its own child process and saved as a shard: the
 * eSpeak phonemizer inside kokoro-js crashes after several hundred calls in one
 * process (observed at ~420), and this makes the job resumable too.
 */
import { spawnSync } from "node:child_process";
import { existsSync, rmSync } from "node:fs";
import path from "node:path";
import { loadConfig } from "../config.ts";
import { trimSilence } from "../audio/dsp.ts";
import { resample } from "../audio/resample.ts";
import { FEATURE_SPEC, logMelU8 } from "../features/logmel.ts";
import { loadTts } from "../generate/tts.ts";
import { Rng, seedFrom } from "../random.ts";
import { ClipWriter, FEATURES_DIR, loadClips, SOURCE_SPLITS } from "./store.ts";

export const INVENTED_NAMES = [
  "Jabba-dabba", "Jibba-jabba", "Zorblax", "Zorblix", "Quibblet", "Mozzarino", "Brontil", "Fizzwick",
  "Gorptron", "Lumiflo", "Wobblet", "Kazoodle", "Tindra", "Tandra", "Vexillo", "Pandoro",
  "Ruxpin", "Snorkelbot", "Blixtor", "Nimbalo",
];
const VOICES = ["af_heart", "af_bella", "af_nicole", "am_michael", "am_fenrir", "am_puck", "bf_emma", "bf_isabella", "bf_alice", "bm_george", "bm_fable", "bm_daniel"];
const TAKES = 7;
const SOURCE = "Synthetic: Kokoro-82M v1.0 (Apache-2.0) via kokoro-js; invented names for evaluation only";
const LICENSE = "Apache-2.0 (model); generated audio";
const shardName = (name: string) => `kokoro-names.part-${name.toLowerCase()}`;

const only = process.argv.indexOf("--name");
if (only >= 0) {
  await renderName(process.argv[only + 1]);
} else {
  const started = Date.now();
  const skipped: string[] = [];
  for (const name of INVENTED_NAMES) {
    if (existsSync(path.join(FEATURES_DIR, `${shardName(name)}.json`))) continue;
    // eSpeak NG (inside kokoro-js) crashes on some inputs, e.g. "Mozzarino" with certain voices.
    // Retry once, then skip the name rather than abort the whole set.
    let ok = false;
    for (let attempt = 1; attempt <= 2 && !ok; attempt++) {
      const child = spawnSync(process.execPath, [process.argv[1], "--name", name], { stdio: ["ignore", "inherit", "ignore"] });
      ok = child.status === 0;
    }
    if (!ok) {
      skipped.push(name);
      rmSync(path.join(FEATURES_DIR, `${shardName(name)}.u8.tmp`), { force: true });
      console.log(`  ${name}: SKIPPED (the phonemizer crashed twice)`);
      continue;
    }
    console.log(`  ${name}: ${VOICES.length * TAKES} takes (${((Date.now() - started) / 1000).toFixed(0)} s)`);
  }
  const done = INVENTED_NAMES.filter((n) => !skipped.includes(n));
  const merged = new ClipWriter("kokoro-names", SOURCE, LICENSE);
  if (skipped.length) merged.index.notes.push(`Skipped (eSpeak NG crash): ${skipped.join(", ")}`);
  for (const name of done) {
    const part = loadClips(shardName(name));
    for (let i = 0; i < part.count; i++) {
      merged.add(part.features(i), {
        word: part.index.words[part.index.word[i]],
        speaker: part.index.speakers[part.index.speaker[i]],
        rep: part.index.rep[i],
        split: SOURCE_SPLITS[part.index.split[i]],
        file: part.index.file[i],
      });
    }
  }
  merged.finish();
  for (const name of done) for (const ext of ["u8", "json"]) rmSync(path.join(FEATURES_DIR, `${shardName(name)}.${ext}`));
  console.log(`Done: ${merged.count} clips, ${done.length} names × ${VOICES.length} voices × ${TAKES} takes${skipped.length ? `; skipped ${skipped.join(", ")}` : ""}`);
}

async function renderName(name: string): Promise<void> {
  const tts = await loadTts(loadConfig());
  const writer = new ClipWriter(shardName(name), SOURCE, LICENSE);
  const maxSpeech = Math.floor(0.9 * FEATURE_SPEC.clipSamples);
  for (const voice of VOICES) {
    for (let take = 0; take < TAKES; take++) {
      const rng = new Rng(seedFrom(1337, "kokoro-names", name, voice, take));
      const tempo = rng.uniform(0.85, 1.15);
      const pitch = 2 ** (rng.uniform(-1.5, 1.5) / 12);
      let speed = tempo / pitch;
      let speech: Float32Array | null = null;
      for (let attempt = 0; attempt < 4 && !speech; attempt++) {
        const raw = await tts.render(`${name}.`, voice, speed);
        const s = resample(trimSilence(raw.samples, raw.sampleRate), raw.sampleRate * pitch, FEATURE_SPEC.sampleRate);
        if (s.length <= maxSpeech) speech = s;
        else speed *= (s.length / maxSpeech) * 1.05;
      }
      if (!speech) throw new Error(`"${name}" (${voice}) does not fit in 0.9 s`);
      const clip = new Float32Array(FEATURE_SPEC.clipSamples);
      const offset = rng.int(0, FEATURE_SPEC.clipSamples - speech.length);
      let peak = 1e-6;
      for (const v of speech) peak = Math.max(peak, Math.abs(v));
      const gain = 10 ** (rng.uniform(-30, -12) / 20) / peak;
      for (let i = 0; i < speech.length; i++) clip[offset + i] = speech[i] * gain;
      // A faint noise floor, as any real recording has (digital silence never occurs on a microphone).
      for (let i = 0; i < clip.length; i++) clip[i] += 1e-4 * rng.gaussian();
      writer.add(logMelU8(clip), { word: name.toLowerCase(), speaker: voice, rep: take, split: "test", file: `${name}|${voice}|${take}|speed=${speed.toFixed(3)}|pitch=${pitch.toFixed(3)}` });
    }
  }
  writer.finish();
}
