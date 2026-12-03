/**
 * npm run generate          generate (or resume) the full dataset
 * npm run generate:demo     a few samples per class into dataset-demo/ to listen to first
 *
 * Options (pass after `--`, e.g. `npm run generate -- --limit 30`):
 *   --limit N        generate at most N new samples, then stop (resume later)
 *   --only a,b       only these class labels
 *   --dry-run        show the plan without generating anything
 *   --clean          delete the existing dataset first
 *   --play           (demo) play each clean/augmented pair with macOS `afplay`
 *   --config FILE    use another config file (default config/commands.json)
 */
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { configHash, DEFAULT_CONFIG_PATH, loadConfig, splitFractions, SPLITS, type Config } from "../config.ts";
import { encodeWav } from "../audio/wav.ts";
import { NoisePool } from "../augment/noise.ts";
import type { AugmentParams } from "../augment/augment.ts";
import {
  appendManifest,
  GENERATION_FILE,
  MANIFEST_FILE,
  readGenerationInfo,
  readManifest,
  writeGenerationInfo,
} from "../dataset/manifest.ts";
import { buildPlan, type PlannedSample } from "./plan.ts";
import { synthesize, type SynthesisContext } from "./synthesize.ts";
import { loadTts, type Tts } from "./tts.ts";

const { values: args } = parseArgs({
  options: {
    demo: { type: "boolean", default: false },
    play: { type: "boolean", default: false },
    limit: { type: "string" },
    only: { type: "string" },
    "dry-run": { type: "boolean", default: false },
    clean: { type: "boolean", default: false },
    config: { type: "string", default: DEFAULT_CONFIG_PATH },
  },
});

async function main(): Promise<void> {
  const config = loadConfig(args.config);
  if (args.demo) await generateDemo(config);
  else await generateDataset(config);
}

// ───────────────────────────── full dataset ─────────────────────────────

async function generateDataset(config: Config): Promise<void> {
  const dir = path.resolve(config.outputDir);
  if (args.clean) cleanDataset(dir);
  mkdirSync(dir, { recursive: true });

  const hash = configHash(config);
  const previous = readGenerationInfo(dir);
  if (previous && previous.configHash !== hash) {
    throw new Error(
      `${args.config} changed since ${config.outputDir}/ was generated (config hash ${previous.configHash} → ${hash}).\n` +
        `  Mixing samples made with different settings would make the dataset inconsistent.\n` +
        `  Either restore the previous settings, or start over with: npm run generate -- --clean\n` +
        `  (Changing only "samples" counts is allowed and does not trigger this.)`,
    );
  }

  let plan = buildPlan(config);
  if (args.only) {
    const wanted = args.only.split(",").map((s) => s.trim());
    const unknown = wanted.filter((l) => !config.classes.some((c) => c.label === l));
    if (unknown.length) throw new Error(`--only: unknown label(s) ${unknown.join(", ")}`);
    plan = plan.filter((s) => wanted.includes(s.label));
  }

  const manifest = new Map(readManifest(dir).map((e) => [e.id, e]));
  const isDone = (s: PlannedSample) => manifest.has(s.id) && existsSync(path.join(dir, s.file));
  let pending = plan.filter((s) => !isDone(s));
  const alreadyDone = plan.length - pending.length;
  if (args.limit) pending = pending.slice(0, Number(args.limit));

  printPlan(config, plan);
  console.log(`\nAlready generated: ${alreadyDone}   To generate now: ${pending.length}${args.limit ? ` (--limit ${args.limit})` : ""}`);
  if (args["dry-run"] || pending.length === 0) {
    if (pending.length === 0) console.log("Nothing to do: the dataset is complete. Next: npm run dataset:validate");
    return;
  }

  const ctx = await createContext(config, pending.some((s) => s.source === "tts"), plan);
  const now = new Date().toISOString();
  writeGenerationInfo(dir, {
    configHash: hash,
    seed: config.seed,
    modelId: config.tts.modelId,
    dtype: config.tts.dtype,
    kokoroJsVersion: packageVersion("kokoro-js"),
    createdAt: previous?.createdAt ?? now,
    updatedAt: now,
  });

  console.log(`\nGenerating into ${config.outputDir}/ (Ctrl+C is safe; run the same command again to resume)\n`);
  const started = performance.now();
  const failures: string[] = [];
  for (let i = 0; i < pending.length; i++) {
    const sample = pending[i]!;
    try {
      const { window, entry } = await synthesize(sample, ctx);
      const wav = encodeWav(window.audio, config.audio.sampleRate);
      const target = path.join(dir, sample.file);
      mkdirSync(path.dirname(target), { recursive: true });
      // Write to a temp file, then rename: a crash can never leave a half-written WAV behind.
      writeFileSync(`${target}.tmp`, wav);
      renameSync(`${target}.tmp`, target);
      appendManifest(dir, { ...entry, sha256: createHash("sha256").update(wav).digest("hex") });

      const elapsed = (performance.now() - started) / 1000;
      const eta = (elapsed / (i + 1)) * (pending.length - i - 1);
      const what = entry.text ? `"${entry.text}"` : "(noise)";
      console.log(
        `[${String(i + 1).padStart(String(pending.length).length)}/${pending.length}] ${sample.file.padEnd(52)} ${what.padEnd(22)} ${describeEffects(entry.augmentation)}  ETA ${formatDuration(eta)}`,
      );
    } catch (error) {
      failures.push(`${sample.id}: ${(error as Error).message}`);
      console.error(`  ✗ ${sample.id}: ${(error as Error).message}`);
    }
  }

  const total = (performance.now() - started) / 1000;
  console.log(`\nDone: ${pending.length - failures.length} samples in ${formatDuration(total)}.`);
  if (failures.length) {
    console.error(`${failures.length} sample(s) failed; fix the cause and run the same command again to retry them.`);
    process.exitCode = 1;
  } else {
    console.log("Next: npm run dataset:validate && npm run dataset:stats");
  }
}

function printPlan(config: Config, plan: PlannedSample[]): void {
  const rows: Record<string, Record<string, number>> = {};
  for (const cls of config.classes) rows[cls.label] = { training: 0, validation: 0, testing: 0 };
  for (const s of plan) rows[s.label]![s.split]!++;
  console.log("Planned samples (class × split):");
  console.table(rows);
  for (const split of SPLITS) console.log(`  ${split.padEnd(10)} voices: ${config.voices[split].join(", ")}`);
}

/** Deletes only what the generator created; never an arbitrary folder. */
function cleanDataset(dir: string): void {
  if (!dir.startsWith(process.cwd() + path.sep)) throw new Error(`Refusing to clean ${dir}: it is outside this project`);
  for (const split of SPLITS) rmSync(path.join(dir, split), { recursive: true, force: true });
  for (const file of [MANIFEST_FILE, GENERATION_FILE, ".upload-state.json"]) rmSync(path.join(dir, file), { force: true });
  console.log(`Cleaned ${path.relative(process.cwd(), dir)}/ (samples already uploaded to Edge Impulse are not touched).`);
}

// ───────────────────────────── demo mode ─────────────────────────────

/**
 * Writes a clean and an augmented version of a few samples per class, so you
 * can hear what augmentation does before committing to the full run.
 */
async function generateDemo(config: Config): Promise<void> {
  const dir = path.resolve(config.demo.outputDir);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });

  const samples: PlannedSample[] = [];
  config.classes.forEach((cls, classIndex) => {
    for (let i = 0; i < config.demo.samplesPerClass; i++) {
      const voice = cls.source === "tts" ? config.demo.voices[(i + classIndex) % config.demo.voices.length]! : null;
      const id = `demo.${cls.label}.${voice ?? "noise"}.${i}`;
      samples.push({ id, label: cls.label, source: cls.source, split: "training", voice, index: i, recordingIndex: i, recordingId: id, variant: 0, file: "" });
    }
  });

  const ctx = await createContext(config, samples.some((s) => s.source === "tts"), samples);
  const rows: Array<Record<string, string>> = [];
  const toPlay: Array<{ title: string; files: string[] }> = [];
  for (const [n, sample] of samples.entries()) {
    const { window, entry } = await synthesize(sample, ctx, true);
    const base = `${String(n + 1).padStart(2, "0")}_${sample.label}_${sample.voice ?? "noise"}`;
    const files: string[] = [];
    if (window.clean) {
      writeFileSync(path.join(dir, `${base}.clean.wav`), encodeWav(window.clean, config.audio.sampleRate));
      files.push(path.join(dir, `${base}.clean.wav`));
    }
    writeFileSync(path.join(dir, `${base}.augmented.wav`), encodeWav(window.audio, config.audio.sampleRate));
    files.push(path.join(dir, `${base}.augmented.wav`));
    rows.push({
      file: base,
      text: entry.text ?? "(noise)",
      speech: entry.speech ? `${entry.speech.start}–${entry.speech.end}s` : "-",
      tempo: entry.tts ? String(entry.tts.tempo) : "-",
      pitch: entry.tts ? `${entry.tts.pitchSemitones} st` : "-",
      effects: describeEffects(entry.augmentation),
    });
    toPlay.push({ title: `${sample.label} ${entry.text ? `"${entry.text}"` : ""} ${sample.voice ?? ""}`, files });
    writeFileSync(path.join(dir, `${base}.json`), JSON.stringify(entry, null, 2) + "\n");
  }

  console.log(`\nDemo samples written to ${config.demo.outputDir}/ (*.clean.wav = before augmentation, *.augmented.wav = after):`);
  console.table(rows);
  if (args.play) {
    for (const item of toPlay) {
      console.log(`▶ ${item.title}`);
      for (const file of item.files) {
        console.log(`   ${path.basename(file)}`);
        spawnSync("afplay", [file], { stdio: "inherit" });
      }
    }
  } else {
    console.log(`Listen with:  afplay ${config.demo.outputDir}/01_*.augmented.wav   or   npm run generate:demo -- --play`);
  }
}

// ───────────────────────────── shared helpers ─────────────────────────────

async function createContext(config: Config, needsTts: boolean, samples: PlannedSample[]): Promise<SynthesisContext> {
  const windowSamples = Math.round(config.audio.windowSeconds * config.audio.sampleRate);
  const noisePool = NoisePool.load(config.augmentation.noise.directory, config.audio.sampleRate, windowSamples, splitFractions(config));
  console.log(
    noisePool.size > 0
      ? `Background noise: ${noisePool.size} recording(s) from ${config.augmentation.noise.directory}/ plus procedural noise`
      : `Background noise: procedural only (add .wav files to ${config.augmentation.noise.directory}/ for real recordings)`,
  );
  let tts: Tts | null = null;
  if (needsTts) {
    console.log(`Loading Kokoro (${config.tts.modelId}, ${config.tts.dtype}); the first run downloads the model…`);
    const t0 = performance.now();
    tts = await loadTts(config);
    console.log(`Kokoro ready in ${formatDuration((performance.now() - t0) / 1000)}.`);
    const missing = [...new Set(samples.map((s) => s.voice).filter((v): v is string => v !== null))].filter((v) => !tts!.voices.includes(v));
    if (missing.length) throw new Error(`Unknown Kokoro voice(s): ${missing.join(", ")}. Available: ${tts.voices.join(", ")}`);
  }
  return { config, tts, noisePool };
}

function describeEffects(a: AugmentParams): string {
  const parts: string[] = [];
  if (a.speechLevelDbfs !== null) parts.push(`${a.speechLevelDbfs.toFixed(0)}dBFS`);
  if (a.reverb) parts.push(`reverb ${a.reverb.rt60Seconds.toFixed(2)}s`);
  if (a.mic) parts.push(`mic ${a.mic.highpassHz.toFixed(0)}–${a.mic.lowpassHz.toFixed(0)}Hz${a.mic.clipDrive ? " clipped" : ""}`);
  if (a.noise) {
    const level = a.noise.snrDb !== null ? `SNR ${a.noise.snrDb.toFixed(0)}dB` : `${a.noise.levelDbfs?.toFixed(0)}dBFS`;
    parts.push(`${a.noise.type} ${level}`);
  }
  return parts.join(", ");
}

function formatDuration(seconds: number): string {
  if (seconds < 60) return `${seconds.toFixed(0)}s`;
  const m = Math.floor(seconds / 60);
  return m < 60 ? `${m}m${String(Math.round(seconds % 60)).padStart(2, "0")}s` : `${Math.floor(m / 60)}h${String(m % 60).padStart(2, "0")}m`;
}

function packageVersion(name: string): string {
  try {
    return (JSON.parse(readFileSync(path.join("node_modules", name, "package.json"), "utf8")) as { version: string }).version;
  } catch {
    return "unknown";
  }
}

main().catch((error: Error) => {
  console.error(`\n✗ ${error.message}`);
  process.exit(1);
});
