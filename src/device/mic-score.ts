/**
 * Results of the Core2 microphone test (collected by `npm run device:mic-test`; protocol in mic-bench.ts).
 *
 *   npm run device:mic-score -- --speaker sebastian [--run ge2e-64]
 *
 * Every fingerprint was computed on the Core2 from its own microphone. Decisions use the Core2's rule
 * (threshold and margin from model.json) against all taught words at once, as Listen does.
 * Counts are small, so each main figure comes with a 95% interval.
 */
import { readFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { deviceModelPath, loadDeviceModel } from "./model-file.ts";
import {
  PHASES, QUERY_PHASES, TEACH_TAKES, parseRecords, prototypes, score, tally, wilson,
  type QueryRecord, type TeachRecord,
} from "./mic-bench.ts";
import { CONFUSABLE_SIMILARITY } from "./pipeline.ts";

const { values } = parseArgs({
  options: {
    speaker: { type: "string" },
    run: { type: "string", default: "ge2e-64" },
    out: { type: "string", default: path.join("recordings", "core2") },
  },
});
if (!values.speaker) throw new Error("Pass --speaker <name>, as for device:mic-test");
const file = path.join(values.out, values.speaker.replace(/[^\w-]/g, "_"), "mic-test.jsonl");
const records = parseRecords(readFileSync(file, "utf8"));
const teach = records.filter((r): r is TeachRecord => r.type === "teach");
const queries = records.filter((r): r is QueryRecord => r.type === "query");
if (!teach.length || !queries.length) throw new Error(`${file} has ${teach.length} taught words and ${queries.length} test prompts: finish npm run device:mic-test first.`);
const { info } = loadDeviceModel(deviceModelPath(values.run!));
const { threshold, margin } = info;

const pct = (k: number, n: number) => (n ? `${((100 * k) / n).toFixed(1)}%` : "–");
const withCi = (k: number, n: number) => {
  const [lo, hi] = wilson(k, n);
  return `**${pct(k, n)}** (${k}/${n}; ${(100 * lo).toFixed(0)}–${(100 * hi).toFixed(0)}%)`;
};
const median = (xs: number[]) => {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[(s.length - 1) / 2] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
};
const dbfs = (peak: number) => (20 * Math.log10(peak + 1e-9)).toFixed(0);
const protos = prototypes(teach);
const phases = QUERY_PHASES.filter((p) => queries.some((q) => q.phase === p));
const outcomes = new Map(phases.map((p) => [p, score(protos, queries.filter((q) => q.phase === p), threshold, margin)]));

console.log(`# Core2 microphone test: ${values.speaker}\n`);
console.log(`${teach.length} words taught with ${TEACH_TAKES} takes each; ${queries.length} test prompts. Every fingerprint was computed on the Core2 from its own microphone.`);
console.log(`Rule: the Core2's default (threshold ${threshold.toFixed(3)}, margin ${margin.toFixed(2)}), all ${teach.length} taught words at once. Intervals are 95% (Wilson).\n`);

console.log("## Results\n");
console.log("| Condition | Right word recognised | Wrong word | Not sure | Picked correctly (closest word) | Untaught words accepted |");
console.log("|---|---|---|---|---|---|");
for (const p of phases) {
  const t = tally(outcomes.get(p)!);
  console.log(`| ${PHASES[p].title} | ${withCi(t.right, t.taught)} | ${pct(t.wrong, t.taught)} (${t.wrong}) | ${pct(t.notSure, t.taught)} (${t.notSure}) | ${pct(t.picked, t.taught)} | ${withCi(t.falseAccepts, t.untaught)} |`);
}

const main = outcomes.get(phases[0])!;
console.log(`\n## Each word (${PHASES[phases[0]].title})\n`);
console.log("| Word | Recognised | Wrong word | Not sure | Median score |");
console.log("|---|---|---|---|---|");
for (const word of protos.keys()) {
  const mine = main.filter((o) => o.query.word === word);
  const wrong = mine.filter((o) => o.answer && o.answer !== word).map((o) => o.answer);
  const notSure = mine.filter((o) => !o.answer).map((o) => `${o.decision.reason === "ambiguous" ? "close call" : "low score"} ${o.decision.score.toFixed(2)}`);
  console.log(`| ${word} | ${mine.filter((o) => o.answer === word).length}/${mine.length} | ${wrong.join(", ") || "–"} | ${notSure.join(", ") || "–"} | ${median(mine.map((o) => o.rightScore!)).toFixed(3)} |`);
}

const accepted = [...outcomes].flatMap(([p, os]) => os.filter((o) => !o.query.taught && o.answer).map((o) => `${o.query.word} → ${o.answer} (${o.decision.score.toFixed(2)}, ${p})`));
console.log(`\nUntaught words accepted: ${accepted.join("; ") || "none"}.`);

console.log(`\n## Other thresholds (${PHASES[phases[0]].title}, margin ${margin.toFixed(2)})\n`);
console.log("| Threshold | Right word recognised | Wrong word | Untaught words accepted |");
console.log("|---|---|---|---|");
for (const th of [0.7, 0.75, threshold, 0.8, 0.85, 0.9]) {
  const t = tally(score(protos, main.map((o) => o.query), th, margin));
  console.log(`| ${th.toFixed(3)}${th === threshold ? " (default)" : ""} | ${pct(t.right, t.taught)} | ${pct(t.wrong, t.taught)} | ${pct(t.falseAccepts, t.untaught)} |`);
}

console.log(`\n## Fewer teaching takes (${PHASES[phases[0]].title}: the first k of the ${TEACH_TAKES} takes)\n`);
console.log("| Takes | Right word recognised | Wrong word | Untaught words accepted |");
console.log("|---|---|---|---|");
for (const k of [3, 5, TEACH_TAKES]) {
  const t = tally(score(prototypes(teach, k), main.map((o) => o.query), threshold, margin));
  console.log(`| ${k} | ${pct(t.right, t.taught)} | ${pct(t.wrong, t.taught)} | ${pct(t.falseAccepts, t.untaught)} |`);
}

console.log("\n## Teaching\n");
const takes = teach.reduce((n, t) => n + TEACH_TAKES + t.redone, 0);
const redone = teach.reduce((n, t) => n + t.redone, 0);
console.log(`- Takes the Core2 would ask to redo (didn't match the others): ${redone} of ${takes} (${pct(redone, takes)}); too quiet: ${teach.reduce((n, t) => n + t.quietRetakes, 0)}.`);
console.log(`- Take consistency: median ${median(teach.flatMap((t) => t.consistency)).toFixed(2)}, lowest kept ${Math.min(...teach.flatMap((t) => t.consistency)).toFixed(2)}.`);
const pairs: { a: string; b: string; s: number }[] = [];
const words = [...protos.keys()];
for (let i = 0; i < words.length; i++)
  for (let j = i + 1; j < words.length; j++) {
    let s = 0;
    for (let d = 0; d < 64; d++) s += protos.get(words[i])![d] * protos.get(words[j])![d];
    pairs.push({ a: words[i], b: words[j], s });
  }
pairs.sort((x, y) => y.s - x.s);
console.log(`- Closest taught pairs: ${pairs.slice(0, 3).map((p) => `${p.a} / ${p.b} ${p.s.toFixed(2)}`).join(", ")} (the Core2 warns at ${CONFUSABLE_SIMILARITY}).`);

console.log("\n## Time per word on the Core2 (real speech)\n");
const fe = [...teach.flatMap((t) => t.ms.frontend), ...queries.map((q) => q.ms.frontend)];
const en = [...teach.flatMap((t) => t.ms.encoder), ...queries.map((q) => q.ms.encoder)];
const total = fe.map((f, i) => f + en[i]);
console.log(`${total.length} recordings: front end median ${median(fe).toFixed(1)} ms (max ${Math.max(...fe).toFixed(1)}), encoder median ${median(en).toFixed(1)} ms (max ${Math.max(...en).toFixed(1)}), total median **${median(total).toFixed(1)} ms** (max ${Math.max(...total).toFixed(1)}).`);

console.log("\n## Loudness at the microphone (peak of each recording)\n");
console.log(`- Teaching: median ${dbfs(median(teach.flatMap((t) => t.peaks)))} dBFS`);
for (const p of phases) console.log(`- ${PHASES[p].title}: median ${dbfs(median(queries.filter((q) => q.phase === p).map((q) => q.peak)))} dBFS`);

