/**
 * The Core2's screenshot format, and a PNG writer with nothing but node:zlib.
 *
 * The firmware's `shot` command (firmware/src/ui.cpp) prints one line:
 *   SHOT <width> <height> <base64>
 * where the base64 holds the screen row by row as runs of 4 bytes: count (1..255), r, g, b.
 * A flat UI compresses to a few thousand runs, so a screenshot takes seconds at 115200 baud.
 */
import { crc32, deflateSync } from "node:zlib";

export interface Screenshot {
  width: number;
  height: number;
  /** width × height × 3 bytes, RGB, row by row. */
  rgb: Uint8Array;
}

export function decodeShot(line: string): Screenshot {
  const [tag, w, h, data = ""] = line.trim().split(" ");
  const width = Number(w);
  const height = Number(h);
  if (tag !== "SHOT" || !(width > 0) || !(height > 0)) throw new Error(`not a screenshot line: ${line.slice(0, 40)}`);
  const runs = Buffer.from(data, "base64");
  if (runs.length % 4) throw new Error(`screenshot data is ${runs.length} bytes, not whole runs of 4 (cut off?)`);
  const rgb = new Uint8Array(width * height * 3);
  let at = 0;
  for (let i = 0; i < runs.length; i += 4) {
    const n = runs[i];
    if (n === 0 || at + n * 3 > rgb.length) throw new Error("screenshot runs don't add up to the screen size");
    for (let k = 0; k < n; k++, at += 3) rgb.set(runs.subarray(i + 1, i + 4), at);
  }
  if (at !== rgb.length) throw new Error(`screenshot covers ${at / 3} of ${width * height} pixels (cut off?)`);
  return { width, height, rgb };
}

export function encodePng({ width, height, rgb }: Screenshot): Buffer {
  const stride = width * 3;
  const raw = Buffer.alloc((stride + 1) * height); // each row: filter byte 0, then the pixels
  for (let y = 0; y < height; y++) raw.set(rgb.subarray(y * stride, (y + 1) * stride), y * (stride + 1) + 1);
  const chunk = (type: string, data: Buffer) => {
    const body = Buffer.concat([Buffer.from(type, "latin1"), data]);
    const out = Buffer.alloc(body.length + 8);
    out.writeUInt32BE(data.length, 0);
    body.copy(out, 4);
    out.writeUInt32BE(crc32(body), body.length + 4);
    return out;
  };
  const header = Buffer.alloc(13);
  header.writeUInt32BE(width, 0);
  header.writeUInt32BE(height, 4);
  header[8] = 8; // bits per channel
  header[9] = 2; // RGB
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), chunk("IHDR", header), chunk("IDAT", deflateSync(raw)), chunk("IEND", Buffer.alloc(0))]);
}
