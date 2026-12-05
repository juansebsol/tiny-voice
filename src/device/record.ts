/**
 * Record a test set through the Core2's own microphone.
 *
 *   npm run device:record -- --speaker sebastian
 *   npm run device:record -- --speaker sebastian --words "jabba-dabba,tower fan" --reps 8 --port /dev/cu.usbserial-0001
 *
 * Phase 1 measured everything on other people's laptop and phone microphones.
 * This collects the real thing: the Core2 (running firmware/src/main.cpp) records
 * each prompt and sends the audio over USB, and this script saves it as
 * recordings/core2/<speaker>/<word>/<n>.wav (16 kHz mono 16-bit).
 *
 * Your voice is personal data: recordings/ is git-ignored. Don't commit or
 * publish it without everyone's consent.
 */
import { spawnSync } from "node:child_process";
import { closeSync, createReadStream, existsSync, mkdirSync, openSync, readdirSync, writeFileSync, writeSync } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline/promises";
import { parseArgs } from "node:util";
import { encodeWav } from "../audio/wav.ts";

const DEFAULT_WORDS = [
  "jabba-dabba", "zorblax", "bedroom lights", "tower fan", "coffee machine", "kitchen", "desk lamp", "heater",
  "television", "turn on", "turn off", "stop", "cancel", "banana", "window", "music",
];

const { values } = parseArgs({
  options: {
    speaker: { type: "string" },
    words: { type: "string" },
    reps: { type: "string", default: "6" },
    port: { type: "string" },
    out: { type: "string", default: path.join("recordings", "core2") },
  },
});
if (!values.speaker) throw new Error('Pass --speaker <name> (used only as a folder name, e.g. "speaker1")');
const words = values.words ? values.words.split(",").map((w) => w.trim()).filter(Boolean) : DEFAULT_WORDS;
const reps = Number(values.reps);
const port =
  values.port ??
  readdirSync("/dev")
    .filter((d) => /^cu\.(usbserial|wchusbserial|SLAB_USBtoUART|usbmodem)/.test(d))
    .map((d) => `/dev/${d}`)[0];
if (!port) throw new Error("No Core2 serial port found. Plug it in via USB (and check the cable carries data), or pass --port.");

// Raw 115200-baud serial without native npm modules: configure with stty, then use the device file.
const stty = spawnSync("stty", ["-f", port, "115200", "raw", "-echo", "-hupcl"]);
if (stty.status !== 0) throw new Error(`stty failed for ${port}: ${stty.stderr}`);
const fd = openSync(port, "r+");
const lines: string[] = [];
let partial = "";
let waiting: ((line: string) => void) | null = null;
createReadStream("", { fd, autoClose: false }).on("data", (chunk) => {
  partial += chunk.toString("latin1");
  let nl: number;
  while ((nl = partial.indexOf("\n")) >= 0) {
    const line = partial.slice(0, nl).replace(/\r$/, "");
    partial = partial.slice(nl + 1);
    if (line.startsWith("AUDIO ") && waiting) {
      const done = waiting;
      waiting = null;
      done(line);
    } else if (line.trim()) lines.push(line);
  }
});
const nextAudio = () => new Promise<string>((resolve) => (waiting = resolve));

const rl = createInterface({ input: process.stdin, output: process.stdout });
const speakerDir = path.join(values.out, values.speaker.replace(/[^\w-]/g, "_"));
console.log(`Recording ${words.length} words × ${reps} takes from ${port} into ${speakerDir}`);
console.log("For each prompt: press Enter, then say the word once, normally, within 1.5 s. Type s + Enter to skip, q + Enter to stop.\n");
let saved = 0;
outer: for (const word of words) {
  const dir = path.join(speakerDir, word.replace(/[^\w-]/g, "_"));
  mkdirSync(dir, { recursive: true });
  for (let r = 1; r <= reps; r++) {
    const file = path.join(dir, `${String(r).padStart(2, "0")}.wav`);
    if (existsSync(file)) continue;
    const answer = (await rl.question(`"${word}"  take ${r}/${reps}  [Enter] `)).trim().toLowerCase();
    if (answer === "q") break outer;
    if (answer === "s") break;
    writeSync(fd, `rec ${word.replace(/\s+/g, "_")}\n`);
    const line = await nextAudio();
    const [, , rate, data] = line.split(" ");
    const pcm = Buffer.from(data, "base64");
    const samples = new Float32Array(pcm.length / 2);
    for (let i = 0; i < samples.length; i++) samples[i] = pcm.readInt16LE(i * 2) / 32768;
    let peak = 0;
    for (const s of samples) peak = Math.max(peak, Math.abs(s));
    writeFileSync(file, encodeWav(samples, Number(rate)));
    saved++;
    console.log(`  saved ${file} (peak ${(20 * Math.log10(peak + 1e-9)).toFixed(0)} dBFS${peak < 0.01 ? ", very quiet: speak closer?" : ""})`);
  }
}
rl.close();
closeSync(fd);
console.log(`\nDone: ${saved} new clips in ${speakerDir}.`);
process.exit(0);
