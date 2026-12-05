/**
 * Side-by-side comparison of evaluated runs.
 *
 *   npm run encoder:compare                       every run that has a report
 *   npm run encoder:compare -- cmp-ge2e-32 cmp-ge2e-64
 *
 * Reads models/encoder/<run>/report.json (from encoder:evaluate) and
 * config.json, prints a Markdown table and writes models/encoder/COMPARISON.md.
 * Only the trained encoder's clean-audio results are compared.
 */
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { Summary } from "../fewshot/metrics.ts";

const ROOT = path.join("models", "encoder");
const requested = process.argv.slice(2);
const runs = (requested.length ? requested : readdirSync(ROOT).filter((d) => existsSync(path.join(ROOT, d, "report.json")))).sort();
if (!runs.length) throw new Error("No evaluated runs found. Run: npm run encoder:evaluate -- --run <name>");

interface Report {
  step: number;
  model: { embeddingDim: number; weights: number; macs: number };
  systems: { system: string; section: string; results: { task: string; summary: Summary }[] }[];
}

const columns: { title: string; task: string; metric: (s: Summary) => number }[] = [
  { title: "Same spk 1-shot accept", task: "SC · same-speaker 1-shot", metric: (s) => s.points[0].correctAccept },
  { title: "Same spk 5-shot closed-set", task: "SC · same-speaker 5-shot", metric: (s) => s.closedSetAccuracy },
  { title: "Same spk 5-shot accept", task: "SC · same-speaker 5-shot", metric: (s) => s.points[0].correctAccept },
  { title: "Cross spk 5-shot accept", task: "SC · cross-speaker 10-way 5-shot", metric: (s) => s.points[0].correctAccept },
  { title: "MSWC 10 names accept", task: "MSWC test · multi-spk 10-way 5-shot", metric: (s) => s.points[0].correctAccept },
  { title: "MSWC 100 names closed-set", task: "MSWC test · multi-spk 100-way 5-shot", metric: (s) => s.closedSetAccuracy },
  { title: "Invented, cross-voice accept", task: "Invented names (synthetic) · cross-voice 10-way 5-shot", metric: (s) => s.points[0].correctAccept },
];

const pct = (x: number | undefined) => (x === undefined ? "–" : `${(100 * x).toFixed(1)}%`);
const header = ["Run", "Loss", "Dim", "Weights", "Steps (best)", ...columns.map((c) => c.title), "Mean accept, all tasks"];
const rows: string[][] = [];
for (const run of runs) {
  const report = JSON.parse(readFileSync(path.join(ROOT, run, "report.json"), "utf8")) as Report;
  const config = JSON.parse(readFileSync(path.join(ROOT, run, "config.json"), "utf8"));
  const clean = report.systems.find((s) => s.section === "clean" && s.system.startsWith("Trained encoder") && !s.system.includes("same 60"))!;
  const byTask = new Map(clean.results.map((r) => [r.task, r.summary]));
  const values = columns.map((c) => {
    const s = byTask.get(c.task);
    return s ? c.metric(s) : undefined;
  });
  const mean = clean.results.reduce((sum, r) => sum + r.summary.points[0].correctAccept, 0) / clean.results.length;
  const totalSteps = config.training.epochs * config.training.stepsPerEpoch;
  rows.push([run, config.training.loss, String(report.model.embeddingDim), report.model.weights.toLocaleString(), `${totalSteps.toLocaleString()} (${report.step.toLocaleString()})`, ...values.map(pct), pct(mean)]);
}

const table = [`| ${header.join(" | ")} |`, `|${header.map(() => "---").join("|")}|`, ...rows.map((r) => `| ${r.join(" | ")} |`)].join("\n");
const doc = [
  "# Encoder comparison",
  "",
  `Generated ${new Date().toISOString()} by \`npm run encoder:compare\` from each run's report.json. Accept = recognised as the right word at a 5% false-accept rate; all words and speakers unseen in training. Same-budget runs share every setting except the one being compared.`,
  "",
  table,
  "",
].join("\n");
writeFileSync(path.join(ROOT, "COMPARISON.md"), doc);
console.log(table);
console.log(`\nWrote ${path.join(ROOT, "COMPARISON.md")}`);
