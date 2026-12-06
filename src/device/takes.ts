/**
 * How many recordings should enrolment ask for? Measured on real people with
 * the exact device engine, not estimated.
 *
 * Data: Google Speech Commands (never used in training; its validation
 * speakers are skipped because they calibrated the threshold). Every speaker
 * who said some word 9+ times takes part. For each such word:
 *
 *   - teach it alone (a one-word vocabulary, the hardest case for rejection)
 *     from its first k recordings, for k = 3, 5, 8;
 *   - the word's remaining recordings are the queries, the same for every k;
 *   - every recording of that person's other words is an untaught word;
 *   - repeat with 10 random orders of the recordings, because 19 people is a
 *     small sample and one order can swing the result by a couple of points.
 *
 * Decisions use the default rule from model.json, the same one the Core2 uses.
 * It also counts how many takes enrolment would ask you to redo
 * (take consistency below MIN_TAKE_CONSISTENCY).
 *
 *   npm run device:takes [-- --run ge2e-64]
 */
import { parseArgs } from "node:util";
import { loadClips } from "../corpus/store.ts";
import { decide, normalize } from "../fewshot/matcher.ts";
import { Rng } from "../random.ts";
import { runDeviceModel } from "./engine.ts";
import { deviceModelPath, loadDeviceModel } from "./model-file.ts";
import { MIN_TAKE_CONSISTENCY, takeConsistency } from "./pipeline.ts";

const TAKES = [3, 5, 8];
const REPEATS = 10;
const SC_VALIDATION = 1;

const { values } = parseArgs({ options: { run: { type: "string", default: "ge2e-64" } } });
const { model, info } = loadDeviceModel(deviceModelPath(values.run!));
const sc = loadClips("speech-commands");
const { word, speaker, split } = sc.index;

// speaker → word → clips
const bySpeaker = new Map<number, Map<number, number[]>>();
for (let i = 0; i < sc.count; i++) {
  if (split[i] === SC_VALIDATION) continue;
  const words = bySpeaker.get(speaker[i]) ?? new Map<number, number[]>();
  words.set(word[i], [...(words.get(word[i]) ?? []), i]);
  bySpeaker.set(speaker[i], words);
}
const maxTakes = Math.max(...TAKES);
const people = [...bySpeaker.values()].filter((words) => words.size >= 2 && [...words.values()].some((c) => c.length > maxTakes));

const cache = new Map<number, Float32Array>();
const embed = (clip: number) => {
  let e = cache.get(clip);
  if (!e) cache.set(clip, (e = normalize(runDeviceModel(model, sc.features(clip)))));
  return e;
};
const dot = (a: Float32Array, b: Float32Array) => {
  let s = 0;
  for (let d = 0; d < a.length; d++) s += a[d] * b[d];
  return s;
};
const prototype = (takes: Float32Array[]) => {
  const sum = new Float32Array(takes[0].length);
  for (const t of takes) for (let d = 0; d < sum.length; d++) sum[d] += t[d];
  return normalize(sum);
};

const tally = TAKES.map(() => ({ queries: 0, accepted: 0, untaught: 0, falseAccepts: 0, takes: 0, redo: 0 }));
let words = 0;
const rng = new Rng(2026);
const t0 = performance.now();
for (const person of people) {
  for (const [target, clips] of person) {
    if (clips.length <= maxTakes) continue;
    words++;
    const untaught = [...person].filter(([w]) => w !== target).flatMap(([, c]) => c.map(embed));
    for (let r = 0; r < REPEATS; r++) {
      const order = rng.shuffle(clips);
      const queries = order.slice(maxTakes).map(embed);
      TAKES.forEach((k, j) => {
        const takes = order.slice(0, k).map(embed);
        const p = prototype(takes);
        const t = tally[j];
        for (const q of queries) {
          t.queries++;
          if (decide([dot(q, p)], info.threshold, info.margin).status === "recognized") t.accepted++;
        }
        for (const q of untaught) {
          t.untaught++;
          if (decide([dot(q, p)], info.threshold, info.margin).status === "recognized") t.falseAccepts++;
        }
        t.takes += k;
        t.redo += takeConsistency(takes).filter((c) => c < MIN_TAKE_CONSISTENCY).length;
      });
    }
  }
}

const pct = (a: number, b: number) => `${((100 * a) / b).toFixed(1)}%`;
console.log(`Speech Commands: ${people.length} people, ${words} words said ${maxTakes + 1}+ times; ${cache.size} recordings through the int8 engine in ${((performance.now() - t0) / 1000).toFixed(0)} s.`);
console.log(`One word taught at a time, ${REPEATS} random orders each; default rule (threshold ${info.threshold.toFixed(3)}, margin ${info.margin.toFixed(2)}).\n`);
console.log("| Takes | Right word accepted | Untaught words accepted | Takes enrolment would ask to redo |");
console.log("|---|---|---|---|");
TAKES.forEach((k, j) => {
  const t = tally[j];
  console.log(`| ${k} | ${pct(t.accepted, t.queries)} (${t.queries}) | ${pct(t.falseAccepts, t.untaught)} (${t.untaught}) | ${pct(t.redo, t.takes)} |`);
});
