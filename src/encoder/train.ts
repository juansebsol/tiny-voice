/**
 * Train the acoustic encoder.
 *
 *   npm run encoder:train -- --run ge2e-64
 *   npm run encoder:train -- --run ge2e-32 --set model.embeddingDim=32
 *   npm run encoder:train -- --run smoke --quick
 *
 * What happens on every step:
 *   1. Pick 64 training words × 4 recordings each, augment each one randomly.
 *   2. Forward pass: the encoder turns the 256 spectrograms into 256 embeddings.
 *   3. Loss: how badly same-word embeddings cluster and different words separate.
 *   4. Backward pass (gradient descent): nudge all ~60k weights slightly in the
 *      direction that lowers the loss. Adam scales each nudge sensibly.
 * Every `evalEverySteps` steps the encoder is tested on DEV words it has never
 * trained on, by enrolling 5 recordings and matching others, exactly as the
 * device will. The best checkpoint by that score is kept.
 *
 * Output: models/encoder/<run>/ with config.json, train-log.jsonl, and
 * checkpoints/{best,last}.{json,bin}.
 */
import { appendFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Tensor1D, Tensor2D, Variable } from "@tensorflow/tfjs";
import { loadClips, loadNoise, SOURCE_SPLITS, type Clips } from "../corpus/store.ts";
import { FRAMES, MEL_BINS } from "../features/logmel.ts";
import { Rng, seedFrom } from "../random.ts";
import { embeddingScorer, formatSummary, runEpisodes, summarize, type Summary } from "../fewshot/metrics.ts";
import { clipsUsed, devTasks, type EvalTask, type StoreName } from "../fewshot/suite.ts";
import { Augmenter, proceduralNoiseTracks, u8FramesToPower } from "./augment.ts";
import { loadCheckpoint, readCheckpoint, saveCheckpoint } from "./checkpoint.ts";
import { parseEncoderArgs } from "./cli.ts";
import { areRelated, isHeldOut, type EncoderConfig } from "./config.ts";
import { embedClips } from "./embed-clips.ts";
import { initTf, tf } from "./gpu.ts";
import { ge2eLoss, createLossState, lossVariables, softmaxLoss, tripletLoss } from "./losses.ts";
import { createEncoder, describeModel, forward, l2Normalize, namedVariables, trainableVariables, updateMovingStats, type BnStats, type EncoderParams } from "./model.ts";
import { WordSampler } from "./sampler.ts";

const { values, config } = parseEncoderArgs({
  resume: { type: "boolean" },
  quick: { type: "boolean" },
  clips: { type: "string" },
});
if (values.quick) {
  config.training.epochs = 2;
  config.training.stepsPerEpoch = 60;
  config.training.evalEverySteps = 60;
  config.training.warmupSteps = 20;
  config.training.curriculumSteps = 60;
}
const t = config.training;
const runName = (values.run as string | undefined) ?? `${t.loss}-${config.model.embeddingDim}d`;
const runDir = path.join("models", "encoder", runName);
const checkpointDir = path.join(runDir, "checkpoints");
mkdirSync(checkpointDir, { recursive: true });
writeFileSync(path.join(runDir, "config.json"), JSON.stringify(config, null, 2));
const log = (entry: Record<string, unknown>) => appendFileSync(path.join(runDir, "train-log.jsonl"), JSON.stringify({ time: new Date().toISOString(), ...entry }) + "\n");

await initTf();
console.log(`TensorFlow.js backend: ${tf.getBackend()}`);

// Data -------------------------------------------------------------------------
const mswc = loadClips((values.clips as string | undefined) ?? "mswc-en");
// Training must never see an evaluation word or a close variant of one ("garden" vs "gardens"):
// drop training words related to an MSWC dev/test word, then refuse to run if anything slipped through.
const evalWords = [...wordsWithSplit(mswc, "validation"), ...wordsWithSplit(mswc, "test")];
const allTrainWords = wordsWithSplit(mswc, "train");
const trainWords = allTrainWords.filter((w) => !evalWords.some((e) => areRelated(w, e)));
if (trainWords.length < allTrainWords.length) {
  console.log(`Dropped ${allTrainWords.length - trainWords.length} training words related to dev/test words: ${allTrainWords.filter((w) => !trainWords.includes(w)).join(", ")}`);
}
const leaked = trainWords.filter((w) => isHeldOut(w, config) || evalWords.includes(w));
if (leaked.length) throw new Error(`Refusing to train: evaluation words in the training set: ${leaked.slice(0, 20).join(", ")}`);
const sc = existsSync(path.join("corpora", "features", "speech-commands.json")) ? loadClips("speech-commands") : null;
const scNoise = loadNoise("speech-commands-noise");
const sampler = new WordSampler(mswc, trainWords);
const augmenter = new Augmenter(config.augmentation, {
  speechCommandsNoise: scNoise.index.recordings.map((r, i) => {
    const power = u8FramesToPower(scNoise.frames(i));
    return { name: r.name, power, frames: r.frames };
  }),
  procedural: proceduralNoiseTracks(config.seed),
  babbleClip: (rng) => sampler.randomClip(rng),
});
const wordsPerBatch = Math.min(t.wordsPerBatch, trainWords.length);
console.log(`Training words: ${trainWords.length} (${sampler.clipsByLabel.reduce((s, l) => s + l.length, 0)} clips); batch ${wordsPerBatch} words × ${t.clipsPerWord} clips`);

// Model ------------------------------------------------------------------------
const description = describeModel(config.model);
console.log(`Encoder: ${description.params.toLocaleString()} weights, ${(description.macs / 1e6).toFixed(2)}M multiply-adds per 1 s clip`);
for (const l of description.layers) console.log(`  ${l}`);

let params: EncoderParams;
let startStep = 0;
const lastPath = path.join(checkpointDir, "last");
if (values.resume && existsSync(`${lastPath}.json`)) {
  const loaded = loadCheckpoint(lastPath);
  params = loaded.params;
  startStep = loaded.manifest.step;
  console.log(`Resumed from step ${startStep} (optimizer moments restart from zero)`);
  log({ resumedFromStep: startStep, epochs: t.epochs, stepsPerEpoch: t.stepsPerEpoch });
} else {
  params = createEncoder(config.model, seedFrom(config.seed, "init") % 100000);
}
const lossState = createLossState(t.loss, config.model.embeddingDim, trainWords.length, config.seed);
const variables: Variable[] = [...trainableVariables(params), ...lossVariables(lossState)];
const kernels = namedVariables(params).filter(([n]) => n.endsWith("/kernel")).map(([, v]) => v);
const optimizer = tf.train.adam(t.learningRate);
const totalSteps = t.epochs * t.stepsPerEpoch;

function learningRate(step: number): number {
  if (step < t.warmupSteps) return (t.learningRate * (step + 1)) / t.warmupSteps;
  const progress = (step - t.warmupSteps) / Math.max(1, totalSteps - t.warmupSteps);
  return t.minLearningRate + 0.5 * (t.learningRate - t.minLearningRate) * (1 + Math.cos(Math.PI * Math.min(1, progress)));
}

// Dev evaluation ---------------------------------------------------------------
const tasks = devTasks({ sc, mswc }, config);
const rowsFor = (store: "sc" | "mswc") => clipsUsed(tasks, store);
const devRows = { sc: rowsFor("sc"), mswc: rowsFor("mswc") };

async function evaluateDev(): Promise<{ score: number; results: { name: string; summary: Summary }[] }> {
  const emb: Record<StoreName, Float32Array> = {
    mswc: await embedClips(params, mswc, devRows.mswc),
    sc: sc ? await embedClips(params, sc, devRows.sc) : new Float32Array(0),
    names: new Float32Array(0),
  };
  const dim = config.model.embeddingDim;
  const results = tasks.map((task: EvalTask) => {
    const { known, unknown } = runEpisodes(task.episodes, embeddingScorer(emb[task.store], dim));
    return { name: task.name, summary: summarize(task.episodes.length, known, unknown, config.evaluation.targetFalseAcceptRates) };
  });
  const score = results.reduce((s, r) => s + r.summary.points[0].correctAccept, 0) / results.length;
  return { score, results };
}

// Training loop ----------------------------------------------------------------
const rng = new Rng(seedFrom(config.seed, "train", startStep));
// On resume, keep the best dev score so far so a worse evaluation never overwrites `best`.
let best = values.resume && existsSync(path.join(checkpointDir, "best.json"))
  ? Number(readCheckpoint(path.join(checkpointDir, "best")).manifest.info.devScore ?? -Infinity)
  : -Infinity;
// Curriculum: augmentation strength ramps 0 → 1 over the first `curriculumSteps` steps.
const strengthAt = (step: number) => Math.min(1, step / Math.max(1, t.curriculumSteps));
let batch = sampler.batch(wordsPerBatch, t.clipsPerWord, rng, augmenter, strengthAt(startStep));
let lossSum = 0;
let lossCount = 0;
let windowStart = Date.now();
const trainStart = Date.now();
console.log(`Training ${totalSteps} steps (${t.epochs} epochs × ${t.stepsPerEpoch}), loss: ${t.loss}`);

for (let step = startStep; step < totalSteps; step++) {
  const lr = learningRate(step);
  (optimizer as unknown as { learningRate: number }).learningRate = lr;
  const n = batch.words * batch.clips;
  const x = tf.tensor4d(batch.inputs, [n, FRAMES, MEL_BINS, 1]);
  const labels = tf.tensor1d(batch.labels, "int32");
  const stats: BnStats = [];
  const [words, clips] = [batch.words, batch.clips];
  const cost = optimizer.minimize(
    () => {
      stats.length = 0;
      const raw = forward(params, x, stats);
      if (t.loss === "softmax") return softmaxLoss(raw, labels as Tensor1D, lossState, trainWords.length);
      const emb = l2Normalize(raw as Tensor2D);
      return t.loss === "ge2e" ? ge2eLoss(emb, words, clips, lossState) : tripletLoss(emb, words, clips, t.tripletMargin);
    },
    true,
    variables,
  )!;
  // While the GPU works on this step, prepare the next batch on the CPU.
  batch = sampler.batch(wordsPerBatch, t.clipsPerWord, rng, augmenter, strengthAt(step + 1));
  const loss = (await cost.data())[0];
  const done = step + 1;
  updateMovingStats(stats);
  tf.tidy(() => {
    for (const k of kernels) k.assign(k.mul(1 - lr * t.weightDecay)); // decoupled weight decay (AdamW)
  });
  tf.dispose([x, labels, cost]);
  // The WebGPU backend creates small GPU objects (bind groups, staging buffers) on every op;
  // their native memory is freed only when V8 garbage-collects them, and our JS heap is too
  // small to trigger that. Without this, memory grows to ~4 GB within a few thousand steps
  // and training slows down (measured: 1,380 → 700 clips/s). Needs `node --expose-gc`.
  if (done % 100 === 0) (globalThis as { gc?: () => void }).gc?.();
  if (!Number.isFinite(loss)) throw new Error(`Loss became ${loss} at step ${step}. Try a lower learning rate.`);
  lossSum += loss;
  lossCount++;

  if (done % 50 === 0 || done === totalSteps) {
    const elapsed = (Date.now() - windowStart) / 1000;
    const rate = (lossCount * n) / elapsed;
    const eta = ((totalSteps - done) * (Date.now() - trainStart)) / (done - startStep) / 60000;
    const avg = lossSum / lossCount;
    console.log(`step ${done}/${totalSteps}  epoch ${(done / t.stepsPerEpoch).toFixed(2)}  loss ${avg.toFixed(4)}  lr ${lr.toExponential(2)}  aug ${strengthAt(done).toFixed(2)}  ${rate.toFixed(0)} clips/s  ETA ${eta.toFixed(0)} min`);
    log({ step: done, loss: avg, lr, augmentation: strengthAt(done), clipsPerSecond: rate });
    lossSum = 0;
    lossCount = 0;
    windowStart = Date.now();
  }
  if (done % t.evalEverySteps === 0 || done === totalSteps) {
    const { score, results } = await evaluateDev();
    for (const r of results) console.log(`  ${formatSummary(r.name, r.summary)}`);
    const improved = score > best;
    console.log(`  dev score (mean correct-accept @ 5% FAR): ${(100 * score).toFixed(1)}%${improved ? "  ← best so far, saved" : ""}`);
    log({ step: done, devScore: score, dev: results });
    const info = { run: runName, devScore: score, loss: t.loss, trainWords: trainWords.length };
    await saveCheckpoint(lastPath, params, done, info);
    if (improved) {
      best = score;
      await saveCheckpoint(path.join(checkpointDir, "best"), params, done, info);
    }
  }
}
console.log(`Finished in ${((Date.now() - trainStart) / 60000).toFixed(1)} min. Best dev score ${(100 * best).toFixed(1)}%. Checkpoints: ${checkpointDir}`);
console.log(`Next: npm run encoder:evaluate -- --run ${runName}`);

function wordsWithSplit(store: Clips, split: (typeof SOURCE_SPLITS)[number]): string[] {
  const s = SOURCE_SPLITS.indexOf(split);
  const set = new Set<string>();
  for (let i = 0; i < store.count; i++) if (store.index.split[i] === s) set.add(store.index.words[store.index.word[i]]);
  return [...set].sort();
}

export type { EncoderConfig };
