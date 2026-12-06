/**
 * Screenshots of the Core2's screen over USB, to check the UI without a camera.
 *
 *   npm run device:screenshot                          → screenshots/core2.png: what is on screen now
 *   npm run device:screenshot -- --screen recognized   → that screen, drawn with sample data first
 *   npm run device:screenshot -- --all                 → every screen, screenshots/<screen>.png
 *   … --port /dev/cu.usbserial-0001 --out somewhere/
 *
 * Needs the tiny-voice firmware running (firmware/src/ui.cpp has the `shot` and
 * `ui <screen>` serial commands). Close any serial monitor first: only one program
 * can use the port. screenshots/ is git-ignored.
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { decodeShot, encodePng } from "./screenshot-format.ts";
import { connectCore2, findCore2Port, untilReady } from "./serial.ts";

/** `home` is the real home screen (your words); the rest are drawn with sample data. */
const SCREENS = ["home", "sample-home", "empty", "nowords", "listening", "thinking", "recognized", "notsure", "ambiguous", "keyboard", "keyboard-new", "symbols", "taken", "takes", "quiet", "redo", "similar", "full", "saved", "saved-many", "words", "actions", "delete"];

const { values } = parseArgs({
  options: {
    screen: { type: "string" },
    all: { type: "boolean", default: false },
    out: { type: "string", default: "screenshots" },
    port: { type: "string" },
  },
});

const port = values.port ?? findCore2Port();
if (!port) fail("No Core2 serial port found. Plug it in via USB (and check the cable carries data), or pass --port.");
const serial = connectCore2(port);
if (!(await untilReady(serial))) fail(`No answer from the Core2 on ${port}. Is the tiny-voice firmware running, and no serial monitor open?`);

const screens = values.all ? SCREENS : values.screen ? [values.screen] : [null];
mkdirSync(values.out, { recursive: true });
for (const screen of screens) {
  if (screen) {
    serial.send(`ui ${screen}`);
    const answer = await serial.waitFor((l) => l.startsWith("showing ") || l.startsWith("screens:"), 3000).catch(() => fail(`The Core2 didn't answer \`ui ${screen}\`. Flash the current firmware?`));
    if (answer.startsWith("screens:")) fail(`No screen "${screen}". ${answer}`);
  }
  const file = path.join(values.out, `${screen ?? "core2"}.png`);
  writeFileSync(file, encodePng(await grab()));
  console.log(`saved ${file}`);
}
if (screens.some((s) => s && s !== "home")) serial.send("ui home"); // back to the real home screen
serial.close();
process.exit(0);

/** One screenshot. The serial line has no flow control and now and then drops a byte: try again then. */
async function grab() {
  let problem = "";
  for (let attempt = 0; attempt < 3; attempt++) {
    serial.send("shot");
    try {
      return decodeShot(await serial.waitFor((l) => l.startsWith("SHOT "), 10000));
    } catch (e) {
      problem = (e as Error).message;
    }
  }
  fail(`No usable screenshot after 3 tries (${problem}). Flash the current firmware?`);
}

function fail(message: string): never {
  console.error(message);
  process.exit(1);
}
