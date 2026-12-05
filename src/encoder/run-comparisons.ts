/**
 * Train and evaluate the comparison runs, one after another, at an equal
 * training budget, then print the side-by-side table.
 *
 *   npm run encoder:comparisons
 *
 * Each run changes exactly one thing relative to `cmp-ge2e-64`. Runs that
 * already have a report are skipped, so this is resumable: Ctrl+C and rerun.
 * Budget: 6 epochs × 800 steps = 4,800 steps per run (the main ge2e-64 run used
 * 12,000), with warm-up and curriculum scaled by the same factor.
 * Time on an M4 MacBook Air: about 2.5 hours in total.
 */
import { spawnSync } from "node:child_process";
import { existsSync } from "node:fs";
import path from "node:path";

const BUDGET = [
  "training.epochs=6",
  "training.stepsPerEpoch=800",
  "training.warmupSteps=200",
  "training.curriculumSteps=1600",
  "training.evalEverySteps=800",
];

export const COMPARISONS: { run: string; change: string[] }[] = [
  { run: "cmp-ge2e-32", change: ["model.embeddingDim=32"] },
  { run: "cmp-ge2e-64", change: [] },
  { run: "cmp-ge2e-128", change: ["model.embeddingDim=128"] },
  { run: "cmp-triplet-64", change: ["training.loss=triplet"] },
  { run: "cmp-softmax-64", change: ["training.loss=softmax"] },
];

const node = (script: string, args: string[]) => {
  const r = spawnSync(process.execPath, ["--expose-gc", script, ...args], { stdio: "inherit" });
  if (r.status !== 0) throw new Error(`${script} ${args.join(" ")} failed (exit ${r.status})`);
};

const started = Date.now();
for (const { run, change } of COMPARISONS) {
  const dir = path.join("models", "encoder", run);
  if (existsSync(path.join(dir, "report.json"))) {
    console.log(`\n=== ${run}: already evaluated, skipping`);
    continue;
  }
  const sets = [...BUDGET, ...change].flatMap((s) => ["--set", s]);
  // An interrupted run resumes from its last checkpoint (a finished one just exits immediately).
  const resume = existsSync(path.join(dir, "checkpoints", "last.json")) ? ["--resume"] : [];
  console.log(`\n=== ${run}: training (${change.join(", ") || "reference"}) — ${((Date.now() - started) / 60000).toFixed(0)} min elapsed`);
  node("src/encoder/train.ts", ["--run", run, ...sets, ...resume]);
  console.log(`\n=== ${run}: evaluating`);
  node("src/encoder/evaluate.ts", ["--run", run, "--clean-only"]);
}
node("src/encoder/compare.ts", [...COMPARISONS.map((c) => c.run), "ge2e-64"]);
console.log(`\nAll comparisons done in ${((Date.now() - started) / 60000).toFixed(0)} min.`);
