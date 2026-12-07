/**
 * Measure accuracy through the Core2's own microphone: collect the test (see mic-bench.ts for the
 * protocol). The Core2 records each prompt and computes the fingerprint itself; only the 64 numbers,
 * the level and the timings come over USB. No audio is saved anywhere.
 *
 *   npm run device:mic-test -- --speaker sebastian                 teach 12 words, then the main test
 *   npm run device:mic-test -- --speaker sebastian --phase far     optional: across the room
 *   npm run device:mic-test -- --speaker sebastian --phase noise   optional: TV or music playing
 *   npm run device:mic-test -- --speaker sebastian --phase guest   optional: someone else speaks
 *   npm run device:mic-score -- --speaker sebastian                the results
 *
 * Stop any time with q: finished words and answered prompts are kept, and the next run carries on.
 * Results go to recordings/core2/<speaker>/mic-test.jsonl (git-ignored: fingerprints of your voice).
 */
import { appendFileSync, existsSync, mkdirSync, readFileSync } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline/promises";
import { parseArgs } from "node:util";
import {
  MIN_TEACH_PEAK, PHASES, QUERY_PHASES, TAUGHT, TEACH_TAKES, parseEmbLine, parseRecords, phasePlan, takeToRedo, wordLabel,
  type DeviceEmbedding, type MicRecord, type QueryPhase, type QueryRecord, type TeachRecord,
} from "./mic-bench.ts";
import { connectCore2, findCore2Port, untilReady } from "./serial.ts";

const { values } = parseArgs({
  options: {
    speaker: { type: "string" },
    phase: { type: "string" },
    port: { type: "string" },
    out: { type: "string", default: path.join("recordings", "core2") },
  },
});
if (!values.speaker) throw new Error('Pass --speaker <name> (only used as a folder name, e.g. "speaker1")');
const phase = values.phase as QueryPhase | undefined;
if (phase && !QUERY_PHASES.includes(phase)) throw new Error(`--phase must be one of ${QUERY_PHASES.join(", ")}`);

const dir = path.join(values.out, values.speaker.replace(/[^\w-]/g, "_"));
const file = path.join(dir, "mic-test.jsonl");
mkdirSync(dir, { recursive: true });
const records: MicRecord[] = existsSync(file) ? parseRecords(readFileSync(file, "utf8")) : [];
const save = (r: MicRecord) => {
  appendFileSync(file, `${JSON.stringify(r)}\n`);
  records.push(r);
};
const taughtWords = new Set(records.filter((r): r is TeachRecord => r.type === "teach").map((r) => r.word));
const missing = TAUGHT.filter((w) => !taughtWords.has(w));
if (phase && missing.length) throw new Error(`Teach the words first (${missing.length} left): run without --phase.`);

const port = values.port ?? findCore2Port();
if (!port) throw new Error("No Core2 serial port found. Plug it in via USB (and check the cable carries data), or pass --port.");
const serial = connectCore2(port);
if (!(await untilReady(serial))) throw new Error(`No answer from the Core2 on ${port}. Is the tiny-voice firmware running, and no serial monitor open?`);
serial.send("help");
const help = await serial.waitFor((l) => l.startsWith("commands:"), 2000);
if (!help.includes("emb")) throw new Error("The Core2 runs older firmware without the emb command. Flash it first: cd firmware && pio run -e core2 -t upload");

const rl = createInterface({ input: process.stdin, output: process.stdout });
const stop = () => {
  rl.close();
  serial.close();
  process.exit(0);
};

/** Records one prompt on the Core2. Returns null if the Core2 didn't answer (try again). */
async function record(word: string, note: string): Promise<DeviceEmbedding | null> {
  serial.send(`emb ${wordLabel(word)} ${note}`);
  try {
    // 1.5 s of recording, about 0.25 s of computing, then 64 numbers over USB.
    return parseEmbLine(await serial.waitFor((l) => l.startsWith("EMB "), 10000));
  } catch (e) {
    console.log(`  no fingerprint came back (${(e as Error).message}); try that one again`);
    return null;
  }
}

const dbfs = (peak: number) => `${(20 * Math.log10(peak + 1e-9)).toFixed(0)} dBFS`;

async function teach() {
  console.log(`\nTEACH: ${missing.length} words, ${TEACH_TAKES} takes each, like teaching on the Core2.`);
  console.log(`${PHASES.use.setup}`);
  console.log("Press Enter, then say the word once, normally. Vary it a little between takes, as you would on the Core2.");
  console.log("q + Enter stops (finished words are kept).\n");
  for (const word of missing) {
    const takes: DeviceEmbedding[] = [];
    let redone = 0;
    let quietRetakes = 0;
    let consistency: number[] = [];
    while (takes.length < TEACH_TAKES) {
      const n = takes.length + 1;
      const answer = (await rl.question(`  "${word}"  take ${n} of ${TEACH_TAKES}  [Enter] `)).trim().toLowerCase();
      if (answer === "q") return stop();
      const e = await record(word, `Teach: take ${n} of ${TEACH_TAKES}`);
      if (!e) continue;
      if (e.peak < MIN_TEACH_PEAK) {
        quietRetakes++;
        console.log(`    too quiet (${dbfs(e.peak)}): the Core2 would ask again. Speak a little closer.`);
        continue;
      }
      takes.push(e);
      if (takes.length === TEACH_TAKES) {
        const check = takeToRedo(takes.map((t) => t.embedding));
        consistency = check.consistency;
        if (check.index >= 0) {
          redone++;
          console.log(`    take ${check.index + 1} doesn't match the others (${consistency[check.index].toFixed(2)}): the Core2 would ask for it again.`);
          takes.splice(check.index, 1);
        }
      }
    }
    save({
      type: "teach", word, takes: takes.map((t) => Array.from(t.embedding)), consistency, redone, quietRetakes,
      peaks: takes.map((t) => t.peak), ms: { frontend: takes.map((t) => t.frontendMs), encoder: takes.map((t) => t.encoderMs) },
      at: new Date().toISOString(),
    });
    console.log(`  saved "${word}" (take consistency ${Math.min(...consistency).toFixed(2)} to ${Math.max(...consistency).toFixed(2)})\n`);
  }
}

async function query(p: QueryPhase) {
  const done = new Set(records.filter((r): r is QueryRecord => r.type === "query" && r.phase === p).map((r) => r.index));
  const plan = phasePlan(p).filter((q) => !done.has(q.index));
  if (!plan.length) return console.log(`\n${p.toUpperCase()}: already finished.`);
  console.log(`\n${p.toUpperCase()} (${PHASES[p].title}): ${plan.length} prompts, some taught words and some never taught, in random order.`);
  console.log(PHASES[p].setup);
  console.log("Press Enter, then say the word shown, once, normally. Nothing is recognised on screen: the test is blind.");
  console.log("r + Enter redoes the previous prompt (if you said the wrong word or something interrupted). q + Enter stops.\n");
  const total = phasePlan(p).length;
  let pending: QueryRecord | null = null;
  for (let i = 0; i < plan.length; ) {
    const q = plan[i];
    const answer = (await rl.question(`  ${q.index + 1}/${total}  say "${q.word}"  [Enter] `)).trim().toLowerCase();
    if (answer === "q") {
      if (pending) save(pending);
      return stop();
    }
    if (answer === "r") {
      if (!pending) {
        console.log("    nothing to redo yet");
        continue;
      }
      console.log(`    dropped the last one; again: "${pending.word}"`);
      pending = null;
      i--;
      continue;
    }
    const e = await record(q.word, `${PHASES[p].title}: ${q.index + 1} of ${total}`);
    if (!e) continue;
    if (pending) save(pending);
    pending = {
      type: "query", phase: p, index: q.index, word: q.word, taught: q.taught, embedding: Array.from(e.embedding), peak: e.peak,
      ms: { frontend: e.frontendMs, encoder: e.encoderMs }, at: new Date().toISOString(),
    };
    if (e.peak < MIN_TEACH_PEAK) console.log(`    very quiet (${dbfs(e.peak)})`);
    i++;
  }
  if (pending) save(pending);
  console.log(`\n${p.toUpperCase()}: finished.`);
}

console.log(`Core2 microphone test on ${port}, saving to ${file}`);
if (phase) await query(phase);
else {
  if (missing.length) await teach();
  await query("use");
}
console.log(`\nResults: npm run device:mic-score -- --speaker ${values.speaker}`);
stop();
