/**
 * The Core2's USB serial port, without native npm modules: the device file, stty
 * and Node's tty stream. Used by device:record and device:screenshot.
 *
 * Two macOS details, both measured on the Core2:
 * - stty must configure the port while this process has it open: macOS puts a
 *   port back to its defaults (9600 baud) when the last program using it closes
 *   it, so `stty -f <port> 115200` as a separate step has no effect.
 * - Reading goes through tty.ReadStream (event loop), not fs streams: an fs read
 *   on a serial port blocks a libuv worker thread, and process.exit() then waits
 *   for that thread forever.
 */
import { spawnSync } from "node:child_process";
import { closeSync, openSync, readdirSync, writeSync } from "node:fs";
import { ReadStream } from "node:tty";

export function findCore2Port(): string | undefined {
  return readdirSync("/dev")
    .filter((d) => /^cu\.(usbserial|wchusbserial|SLAB_USBtoUART|usbmodem)/.test(d))
    .map((d) => `/dev/${d}`)[0];
}

export interface Core2Serial {
  /** Sends one command line. */
  send(line: string): void;
  /** The next line that passes `test`, or a rejection after `ms`. */
  waitFor(test: (line: string) => boolean, ms: number): Promise<string>;
  close(): void;
}

/** Opens the port at 115200 baud, raw, and splits what arrives into lines. */
export function connectCore2(port: string): Core2Serial {
  const fd = openSync(port, "r+");
  // -hupcl: don't drop DTR on close, which would reset the ESP32.
  const stty = spawnSync("stty", ["115200", "raw", "-echo", "-hupcl"], { stdio: [fd, "pipe", "pipe"] });
  if (stty.status !== 0) {
    closeSync(fd);
    throw new Error(`stty failed for ${port}: ${stty.stderr}`);
  }
  const waiters: { test: (line: string) => boolean; resolve: (line: string) => void }[] = [];
  let partial = "";
  const input = new ReadStream(fd);
  input.on("data", (chunk: Buffer) => {
    partial += chunk.toString("latin1");
    let nl: number;
    while ((nl = partial.indexOf("\n")) >= 0) {
      const line = partial.slice(0, nl).replace(/\r$/, "");
      partial = partial.slice(nl + 1);
      const i = waiters.findIndex((w) => w.test(line));
      if (i >= 0) waiters.splice(i, 1)[0].resolve(line);
    }
  });
  return {
    send: (line) => void writeSync(fd, `${line}\n`),
    waitFor: (test, ms) =>
      new Promise((resolve, reject) => {
        const w = { test, resolve: (line: string) => (clearTimeout(timer), resolve(line)) };
        const timer = setTimeout(() => (waiters.splice(waiters.indexOf(w), 1), reject(new Error(`no answer within ${ms} ms`))), ms);
        waiters.push(w);
      }),
    close: () => input.destroy(),
  };
}

/** Asks `help` until the firmware answers: opening the port can restart the Core2. */
export async function untilReady(serial: Core2Serial, tries = 8): Promise<boolean> {
  for (let i = 0; i < tries; i++) {
    serial.send("help");
    if (await serial.waitFor((l) => l.startsWith("commands:"), 1000).then(() => true, () => false)) return true;
  }
  return false;
}
