import { test } from "node:test";
import assert from "node:assert/strict";
import { inflateSync } from "node:zlib";
import { decodeShot, encodePng } from "../src/device/screenshot-format.ts";

// What firmware/src/ui.cpp sends: runs of (count, r, g, b), row by row, base64.
const line = (w: number, h: number, runs: number[][]) => `SHOT ${w} ${h} ${Buffer.from(runs.flat()).toString("base64")}`;

test("a Core2 screenshot line decodes to RGB and becomes a valid PNG", () => {
  // 3×2: a red row; then one green pixel and two blue.
  const shot = decodeShot(line(3, 2, [[3, 255, 0, 0], [1, 0, 255, 0], [2, 0, 0, 255]]));
  assert.deepEqual([...shot.rgb], [255, 0, 0, 255, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 255]);

  const png = encodePng(shot);
  assert.deepEqual([...png.subarray(0, 8)], [137, 80, 78, 71, 13, 10, 26, 10]);
  assert.equal(png.toString("latin1", 12, 16), "IHDR");
  assert.equal(png.readUInt32BE(16), 3);
  assert.equal(png.readUInt32BE(20), 2);
  const idat = png.indexOf("IDAT", 0, "latin1");
  const pixels = inflateSync(png.subarray(idat + 4, idat + 4 + png.readUInt32BE(idat - 4)));
  assert.deepEqual([...pixels], [0, ...shot.rgb.subarray(0, 9), 0, ...shot.rgb.subarray(9)], "rows with filter byte 0");
});

test("a cut-off screenshot is an error, not a broken picture", () => {
  assert.throws(() => decodeShot(line(3, 2, [[3, 255, 0, 0]])), /covers 3 of 6 pixels/);
  assert.throws(() => decodeShot(line(3, 2, [[7, 255, 0, 0]])), /don't add up/);
  assert.throws(() => decodeShot("AUDIO x 16000 AAAA"), /not a screenshot/);
});
