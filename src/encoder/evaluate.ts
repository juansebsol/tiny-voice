/**
 * Measure a trained encoder on words it has never seen, and compare it with
 * baselines.
 *
 *   npm run encoder:evaluate -- --run ge2e-64
 *   npm run encoder:evaluate -- --run ge2e-64 --baselines
 *
 * Every number here comes from real inference on real recordings, except the
 * clearly labelled synthetic invented-name tasks. Enrolment is simulated
 * exactly as on the device (average k embeddings, then cosine match with an
 * explicit unknown). Writes models/encoder/<run>/report.{json,md}.
 *
 * Sections:
 *   clean        all protocols, all shot counts, vocabulary up to 100 names
 *   noisy        queries (known and unknown) mixed with babble or household
 *                noise at a fixed SNR; enrolment stays clean (a quiet room)
 *   confusable   invented-name pairs designed to sound alike
 *   baselines    (--baselines) untrained encoder, raw log-Mel, MFCC + DTW
 * A conventional fixed-vocabulary classifier can't be listed: it has no way to
 * accept a word it wasn't trained on. That is the whole point.
 */
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { loadClips, loadNoise, type Clips } from "../corpus/store.ts";
import { buildPrototype, dot } from "../fewshot/matcher.ts";
import { applyRule, calibrateThreshold, crossConditionScorer, embeddingScorer, formatSummary, runEpisodes, summarize, type FixedRuleResult, type Scorer, type Summary } from "../fewshot/metrics.ts";
import type { Episode } from "../fewshot/protocols.ts";
import { clipsUsed, devTasks, testTasks, type EvalTask, type StoreName } from "../fewshot/suite.ts";
import { dtwScorer } from "../fewshot/dtw.ts";
import { Rng, seedFrom } from "../random.ts";
import { Augmenter, proceduralNoiseTracks, u8FramesToPower } from "./augment.ts";
import { loadCheckpoint } from "./checkpoint.ts";
import { parseEncoderArgs } from "./cli.ts";
import type { AugmentationConfig, EncoderConfig, NoiseSource } from "./config.ts";
import { embedAltered, embedClips, embedClipsWith, rawFeatureEmbeddings } from "./embed-clips.ts";
import { calibrate, foldBatchNorm, forwardFolded, quantizeWeights, weightBytes } from "./quantize.ts";
import { FEATURE_SIZE, normalizeForModel, u8ToDb } from "../features/logmel.ts";
import { initTf, tf } from "./gpu.ts";
import { createEncoder, describeModel, type EncoderParams } from "./model.ts";

const { values, config: baseConfig } = parseEncoderArgs({
  checkpoint: { type: "string" },
  baselines: { type: "boolean" },
  episodes: { type: "string" },
  shots: { type: "string" },
  "dtw-episodes": { type: "string" },
  clips: { type: "string" },
  "clean-only": { type: "boolean" },
});
const cleanOnly = Boolean(values["clean-only"]);
const runName = (values.run as string | undefined) ?? "ge2e-64d";
const runDir = path.join("models", "encoder", runName);
const runConfigPath = path.join(runDir, "config.json");
const config: EncoderConfig = existsSync(runConfigPath) ? { ...JSON.parse(readFileSync(runConfigPath, "utf8")), evaluation: baseConfig.evaluation } : baseConfig;
const checkpointName = (values.checkpoint as string | undefined) ?? "best";

await initTf();
const { params, manifest } = loadCheckpoint(path.join(runDir, "checkpoints", checkpointName));
const namesPath = path.join("corpora", "features", "kokoro-names.json");
const data = { sc: loadClips("speech-commands") as Clips | null, mswc: loadClips((values.clips as string | undefined) ?? "mswc-en"), names: existsSync(namesPath) ? loadClips("kokoro-names") : null };
const stores: Record<StoreName, Clips | null> = data;
const tasks = testTasks(data, config, {
  episodes: values.episodes ? Number(values.episodes) : undefined,
  shots: values.shots ? String(values.shots).split(",").map(Number) : undefined,
});
const rows: Record<StoreName, number[]> = { sc: clipsUsed(tasks, "sc"), mswc: clipsUsed(tasks, "mswc"), names: clipsUsed(tasks, "names") };
const fars = config.evaluation.targetFalseAcceptRates;
type Embeddings = Record<StoreName, Float32Array>;

interface SystemResult {
  system: string;
  section: string;
  results: { task: string; summary: Summary }[];
}

function evaluate(
  system: string,
  section: string,
  scorerFor: (task: EvalTask) => (episode: Episode) => Scorer,
  taskList: EvalTask[] = tasks,
  episodeLimit?: number,
): SystemResult {
  const results: SystemResult["results"] = [];
  console.log(`\n${system}${section === "clean" ? "" : ` [${section}]`}`);
  for (const task of taskList) {
    const episodes = episodeLimit ? task.episodes.slice(0, episodeLimit) : task.episodes;
    const started = Date.now();
    const { known, unknown } = runEpisodes(episodes, scorerFor(task));
    const summary = summarize(episodes.length, known, unknown, fars);
    results.push({ task: task.name, summary });
    console.log(`  ${formatSummary(task.name, summary)}${Date.now() - started > 5000 ? ` [${((Date.now() - started) / 1000).toFixed(0)} s]` : ""}`);
  }
  return { system, section, results };
}

async function embedAll(p: EncoderParams): Promise<Embeddings> {
  const out = {} as Embeddings;
  for (const s of ["sc", "mswc", "names"] as StoreName[]) out[s] = stores[s] ? await embedClips(p, stores[s]!, rows[s]) : new Float32Array(0);
  return out;
}

const description = describeModel(manifest.model);
const dim = manifest.model.embeddingDim;
console.log(`Run ${runName}, checkpoint "${checkpointName}" (step ${manifest.step}): ${description.params.toLocaleString()} weights, ${(description.macs / 1e6).toFixed(2)}M MACs, ${dim}-d embedding`);
const clean = await embedAll(params);
const systems: SystemResult[] = [evaluate(`Trained encoder (${runName})`, "clean", (task) => embeddingScorer(clean[task.store], dim))];

// Deployable operating point: threshold (and margin) fixed on DEV data -------------------
// The "@5% FAR" columns choose each task's threshold from its own test queries
// (the standard comparison). A device needs ONE threshold decided in advance, so
// here it is calibrated on the dev tasks only and then applied unchanged to test.
const devTaskList = devTasks(data, config);
const devRows: Record<StoreName, number[]> = { sc: clipsUsed(devTaskList, "sc"), mswc: clipsUsed(devTaskList, "mswc"), names: [] };
const devEmb: Embeddings = { sc: await embedClips(params, data.sc!, devRows.sc), mswc: await embedClips(params, data.mswc, devRows.mswc), names: new Float32Array(0) };
const devTrials = devTaskList.map((t) => runEpisodes(t.episodes, embeddingScorer(devEmb[t.store], dim)));
const devUnknown = devTrials.flatMap((t) => t.unknown);
const fixedRules = [0, 0.03, 0.06, 0.1].map((margin) => ({ margin, threshold: calibrateThreshold(devUnknown, 0.05, margin) }));
const fixedResults: { task: string; rules: FixedRuleResult[] }[] = [];
console.log("\nDeployable operating point (threshold calibrated on DEV unknowns for 5% FAR, applied unchanged to TEST):");
for (const r of fixedRules) console.log(`  margin ${r.margin.toFixed(2)} → threshold ${r.threshold.toFixed(3)}`);
for (const task of tasks.filter((t) => t.store !== "names")) {
  const { known, unknown } = runEpisodes(task.episodes, embeddingScorer(clean[task.store], dim));
  const rules = fixedRules.map((r) => applyRule(known, unknown, r.threshold, r.margin));
  fixedResults.push({ task: task.name, rules });
  console.log(`  ${task.name.padEnd(34)} ${rules.map((x) => `m${x.margin.toFixed(2)}: FAR ${(100 * x.far).toFixed(1)}% acc ${(100 * x.correctAccept).toFixed(1)}% sub ${(100 * x.substitution).toFixed(1)}%`).join(" | ")}`);
}

// Simulated int8 (the device's arithmetic) ------------------------------------------
// Calibrated on MSWC *dev* clips only, never on the test sets.
// (--clean-only skips this, the noisy queries and the confusable names: used for quick comparisons.)
let int8Agreement: { meanCosine: number; minCosine: number; clips: number; bytes: ReturnType<typeof weightBytes> } | null = null;
if (!cleanOnly) {
  const quantLayers = quantizeWeights(await foldBatchNorm(params));
  const calibrationRows: number[] = [];
  for (let i = 0; i < data.mswc.count && calibrationRows.length < 2048; i++) if (data.mswc.index.split[i] === 1) calibrationRows.push(i);
  const calibrationBatches: Float32Array[] = [];
  for (let start = 0; start < calibrationRows.length; start += 256) {
    const chunk = calibrationRows.slice(start, start + 256);
    const batch = new Float32Array(chunk.length * FEATURE_SIZE);
    chunk.forEach((r, i) => normalizeForModel(u8ToDb(data.mswc.features(r)), batch, i * FEATURE_SIZE));
    calibrationBatches.push(batch);
  }
  const ranges = await calibrate(quantLayers, calibrationBatches);
  const int8 = {} as Embeddings;
  for (const s of ["sc", "mswc", "names"] as StoreName[]) {
    int8[s] = stores[s] ? await embedClipsWith((x) => forwardFolded(quantLayers, x, ranges), dim, stores[s]!, rows[s]) : new Float32Array(0);
  }
  let cosSum = 0;
  let cosCount = 0;
  let cosMin = 1;
  for (const s of ["sc", "mswc"] as StoreName[]) {
    for (const r of rows[s]) {
      let c = 0;
      for (let d = 0; d < dim; d++) c += clean[s][r * dim + d] * int8[s][r * dim + d];
      cosSum += c;
      cosCount++;
      cosMin = Math.min(cosMin, c);
    }
  }
  int8Agreement = { meanCosine: cosSum / cosCount, minCosine: cosMin, clips: cosCount, bytes: weightBytes(quantLayers) };
  console.log(`\nint8 simulation: embedding cosine vs float32 mean ${int8Agreement.meanCosine.toFixed(4)}, min ${int8Agreement.minCosine.toFixed(4)} over ${cosCount} clips`);
  systems.push(evaluate(`Trained encoder (${runName})`, "int8 weights + activations (simulated)", (task) => embeddingScorer(int8[task.store], dim)));
}

// Noisy queries --------------------------------------------------------------------
if (!cleanOnly) {
  const scNoise = loadNoise("speech-commands-noise");
  const babbleSource = data.mswc;
  const babbleRows: number[] = [];
  for (let i = 0; i < babbleSource.count; i++) if (babbleSource.index.split[i] === 0) babbleRows.push(i); // training words only: not evaluation words
  const noiseBank = {
    speechCommandsNoise: scNoise.index.recordings.map((r, i) => ({ name: r.name, power: u8FramesToPower(scNoise.frames(i)), frames: r.frames })),
    procedural: proceduralNoiseTracks(config.seed),
    babbleClip: (rng: Rng) => babbleSource.features(babbleRows[rng.int(0, babbleRows.length - 1)]),
  };
  const noOtherEffects: Partial<AugmentationConfig> = {
    probabilityReverb: 0,
    probabilityEq: 0,
    tempo: [1, 1],
    shiftFrames: 0,
    specAugment: { timeMasks: 0, maxTimeMask: 0, freqMasks: 0, maxFreqMask: 0 },
  };
  const zeroMix: Record<NoiseSource, number> = { speechCommandsNoise: 0, babble: 0, white: 0, pink: 0, brown: 0, hum: 0, fan: 0 };
  const conditions: { name: string; snr: number; mix: Partial<Record<NoiseSource, number>> }[] = [
    { name: "babble (other people talking) 10 dB SNR", snr: 10, mix: { babble: 1 } },
    { name: "babble 5 dB SNR", snr: 5, mix: { babble: 1 } },
    { name: "babble 0 dB SNR", snr: 0, mix: { babble: 1 } },
    { name: "household noise (taps, dishes, fan, hum) 5 dB SNR", snr: 5, mix: { speechCommandsNoise: 2, fan: 1, hum: 0.5, pink: 0.5 } },
  ];
  const noisyTaskNames = new Set(["SC · same-speaker 3-shot", "SC · cross-speaker 10-way 5-shot", "MSWC test · multi-spk 10-way 5-shot"]);
  const noisyTasks = tasks.filter((t) => noisyTaskNames.has(t.name));
  for (const c of conditions) {
    const augmenter = new Augmenter({ ...config.augmentation, ...noOtherEffects, probabilityNoise: 1, snrDb: [c.snr, c.snr], noiseMix: { ...zeroMix, ...c.mix } }, noiseBank);
    const noisy = {} as Embeddings;
    for (const s of ["sc", "mswc"] as StoreName[]) {
      noisy[s] = await embedAltered(params, stores[s]!, rows[s], (clip, row, out, offset) => {
        augmenter.apply(clip, new Rng(seedFrom(config.seed, "noisy", c.name, s, row)), out, offset, 1);
      });
    }
    systems.push(evaluate(`Trained encoder (${runName})`, `noisy queries: ${c.name}`, (task) => crossConditionScorer(clean[task.store], noisy[task.store], dim), noisyTasks));
  }
}

// Confusable invented names ---------------------------------------------------------
let confusable: { pair: string; aToB: number; bToA: number; queries: number }[] = [];
let topConfusions: { from: string; to: string; rate: number }[] = [];
if (data.names && !cleanOnly) {
  const names = data.names;
  const words = names.index.words;
  const byVoiceWord = new Map<string, number[]>();
  for (let i = 0; i < names.count; i++) {
    const key = `${names.index.speaker[i]}|${names.index.word[i]}`;
    byVoiceWord.set(key, [...(byVoiceWord.get(key) ?? []), i]);
  }
  const nameEmb = await embedClips(params, names, Array.from({ length: names.count }, (_, i) => i));
  const confusion = words.map(() => words.map(() => 0));
  const totals = words.map(() => 0);
  // Every voice enrols ALL 20 names (5 takes each) and speaks the remaining takes.
  for (let v = 0; v < names.index.speakers.length; v++) {
    const prototypes = words.map((_, w) => buildPrototype(nameEmb, dim, (byVoiceWord.get(`${v}|${w}`) ?? []).slice(0, 5)));
    words.forEach((_, w) => {
      for (const q of (byVoiceWord.get(`${v}|${w}`) ?? []).slice(5)) {
        let best = 0;
        let bestScore = -Infinity;
        prototypes.forEach((p, k) => {
          const s = dot(nameEmb, q * dim, p, dim);
          if (s > bestScore) [best, bestScore] = [k, s];
        });
        confusion[w][best]++;
        totals[w]++;
      }
    });
  }
  const id = (n: string) => words.indexOf(n);
  confusable = [["jabba-dabba", "jibba-jabba"], ["zorblax", "zorblix"], ["tindra", "tandra"]].map(([a, b]) => ({
    pair: `${a} / ${b}`,
    aToB: confusion[id(a)][id(b)] / totals[id(a)],
    bToA: confusion[id(b)][id(a)] / totals[id(b)],
    queries: totals[id(a)] + totals[id(b)],
  }));
  topConfusions = words
    .flatMap((from, w) => words.map((to, k) => ({ from, to, rate: w === k ? 0 : confusion[w][k] / Math.max(1, totals[w]) })))
    .filter((c) => c.rate > 0)
    .sort((a, b) => b.rate - a.rate)
    .slice(0, 6);
  console.log("\nConfusable invented names (synthetic; each voice enrols all 20 names, closed-set top-1):");
  for (const c of confusable) console.log(`  ${c.pair.padEnd(28)} ${(100 * c.aToB).toFixed(1)}% → / ${(100 * c.bToA).toFixed(1)}% ← (${c.queries} queries)`);
  console.log(`  most confused: ${topConfusions.map((c) => `${c.from}→${c.to} ${(100 * c.rate).toFixed(0)}%`).join(", ") || "none"}`);
}

// Baselines ---------------------------------------------------------------------------
if (values.baselines) {
  const untrained = createEncoder(manifest.model, seedFrom(config.seed, "untrained") % 100000);
  const untrainedEmb = await embedAll(untrained);
  systems.push(evaluate("Untrained encoder (same network, random weights)", "clean", (task) => embeddingScorer(untrainedEmb[task.store], dim)));
  const raw = {} as Record<StoreName, { embeddings: Float32Array; dim: number }>;
  for (const s of ["sc", "mswc", "names"] as StoreName[]) raw[s] = stores[s] ? rawFeatureEmbeddings(stores[s]!, rows[s]) : { embeddings: new Float32Array(0), dim: 1 };
  systems.push(evaluate("Raw log-Mel cosine (no network)", "clean", (task) => embeddingScorer(raw[task.store].embeddings, raw[task.store].dim)));
  const dtwEpisodes = Number(values["dtw-episodes"] ?? 60);
  const dtw = { sc: dtwScorer(data.sc!), mswc: dtwScorer(data.mswc), names: data.names ? dtwScorer(data.names) : dtwScorer(data.mswc) };
  const dtwTasks = tasks.filter((t) => !/(20|50|100)-way/.test(t.name));
  systems.push(evaluate(`MFCC + DTW templates (first ${dtwEpisodes} episodes per task; slow)`, "clean", (task) => dtw[task.store], dtwTasks, dtwEpisodes));
  // Head-to-head: the trained encoder on exactly the episodes DTW saw.
  systems.push(evaluate(`Trained encoder (${runName}) on the same ${dtwEpisodes} episodes as DTW`, "clean", (task) => embeddingScorer(clean[task.store], dim), dtwTasks, dtwEpisodes));
}

// Report ------------------------------------------------------------------------------
const report = {
  run: runName,
  checkpoint: checkpointName,
  step: manifest.step,
  created: new Date().toISOString(),
  model: { ...manifest.model, weights: description.params, macs: description.macs, float32Bytes: description.params * 4, int8BytesApprox: description.params },
  featureSpec: manifest.featureSpec.version,
  backend: tf.getBackend(),
  note: "Accuracy at a target false-accept rate uses a threshold chosen from that task's own unknown queries (standard comparison metric). All words and speakers are unseen in training. Invented-name tasks are synthetic (Kokoro).",
  systems,
  int8: int8Agreement,
  fixedThreshold: { calibratedOn: "dev tasks (SC validation speakers, MSWC dev words), 5% FAR", rules: fixedRules, results: fixedResults },
  confusable,
  topConfusions,
};
writeFileSync(path.join(runDir, "report.json"), JSON.stringify(report, null, 1));

const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
const lines = [
  `# Few-shot evaluation: ${runName}`,
  "",
  `Checkpoint \`${checkpointName}\` (step ${manifest.step}), ${description.params.toLocaleString()} weights (~${Math.round(description.params / 1024)} KB as int8), ${(description.macs / 1e6).toFixed(2)}M multiply-adds per clip, ${dim}-d embedding, features ${manifest.featureSpec.version}. Generated ${report.created}.`,
  "",
  "All words and speakers below were **never seen in training**. *Accept* = recognised as the right word, *subst* = recognised as the wrong word, *reject* = returned unknown, at the threshold where 5% (or 1%) of unknown-word queries are wrongly accepted. Invented-name rows are **synthetic** (Kokoro voices).",
  "",
  int8Agreement
    ? `int8 simulation (BN folded, per-channel int8 weights, int8 activations calibrated on MSWC dev clips): embedding cosine vs float32 mean ${int8Agreement.meanCosine.toFixed(4)}, min ${int8Agreement.minCosine.toFixed(4)}; int8 weights ${int8Agreement.bytes.int8Weights.toLocaleString()} B + int32 biases ${int8Agreement.bytes.int32Biases.toLocaleString()} B + scales ${int8Agreement.bytes.scales.toLocaleString()} B.`
    : "Quick comparison run (--clean-only): no int8, noisy-query or confusable-name sections.",
  "",
];
for (const s of systems) {
  lines.push(`## ${s.system}${s.section === "clean" ? "" : ` — ${s.section}`}`, "", "| Task | Closed-set | EER | Accept @5% FAR | Subst @5% | Reject @5% | Accept @1% FAR | Queries |", "|---|---|---|---|---|---|---|---|");
  for (const r of s.results) {
    const [p5, p1] = r.summary.points;
    lines.push(`| ${r.task} | ${pct(r.summary.closedSetAccuracy)} | ${pct(r.summary.eer)} | ${pct(p5.correctAccept)} | ${pct(p5.substitution)} | ${pct(p5.falseReject)} | ${p1 ? pct(p1.correctAccept) : "–"} | ${r.summary.knownQueries} + ${r.summary.unknownQueries} unknown |`);
  }
  lines.push("");
}
lines.push("## Deployable operating point (threshold fixed on dev data)", "", "One threshold per margin setting, calibrated for 5% FAR on the **dev** tasks, then applied unchanged to every test task. This is what a device would actually experience; the FAR column shows how well the dev calibration transfers.", "");
lines.push(`| Task | ${fixedRules.map((r) => `margin ${r.margin} (τ=${r.threshold.toFixed(3)}): FAR / accept / subst`).join(" | ")} |`, `|---|${fixedRules.map(() => "---").join("|")}|`);
for (const f of fixedResults) lines.push(`| ${f.task} | ${f.rules.map((x) => `${pct(x.far)} / ${pct(x.correctAccept)} / ${pct(x.substitution)}`).join(" | ")} |`);
lines.push("");
if (confusable.length) {
  lines.push("## Confusable invented names (synthetic)", "", "Each voice enrols all 20 invented names (5 takes each); remaining takes are matched closed-set (no rejection).", "", "| Pair | A→B | B→A | Queries |", "|---|---|---|---|");
  for (const c of confusable) lines.push(`| ${c.pair} | ${pct(c.aToB)} | ${pct(c.bToA)} | ${c.queries} |`);
  lines.push("", `Most confused overall: ${topConfusions.map((c) => `${c.from} → ${c.to} (${pct(c.rate)})`).join(", ") || "none"}.`, "");
}
writeFileSync(path.join(runDir, "report.md"), lines.join("\n"));
console.log(`\nWrote ${path.join(runDir, "report.md")} and report.json`);
