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
import { existsSync, mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { createInterface } from "node:readline/promises";
import { parseArgs } from "node:util";
import { encodeWav } from "../audio/wav.ts";
import { connectCore2, findCore2Port, untilReady } from "./serial.ts";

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
const port = values.port ?? findCore2Port();
if (!port) throw new Error("No Core2 serial port found. Plug it in via USB (and check the cable carries data), or pass --port.");
const serial = connectCore2(port); // raw 115200-baud serial without native npm modules (see serial.ts)
if (!(await untilReady(serial))) throw new Error(`No answer from the Core2 on ${port}. Is the tiny-voice firmware running, and no serial monitor open?`);
// 1.5 s of recording plus about 3 s to send the clip at 115200 baud.
const nextAudio = () => serial.waitFor((l) => l.startsWith("AUDIO "), 15000);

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
    serial.send(`rec ${word.replace(/\s+/g, "_")}`);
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
serial.close();
console.log(`\nDone: ${saved} new clips in ${speakerDir}.`);
process.exit(0);
