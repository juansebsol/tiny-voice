/**
 * The int8 device model as one JSON file: models/encoder/<run>/device/model.json.
 *
 * `npm run device:export` writes it next to the C++ sources it generates, from
 * the same numbers. Tools that run on the Mac (the playground, evaluating
 * Core2 recordings) load it to compute exactly what the ESP32 computes,
 * without TensorFlow, the training corpora or the float checkpoint. Decoding
 * lives in model-json.ts, which the browser uses too.
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { DeviceModel } from "./engine.ts";
import { MODEL_FILE_FORMAT, parseDeviceModel, type DeviceModelFile, type DeviceModelInfo } from "./model-json.ts";

export { MODEL_FILE_FORMAT, type DeviceModelFile, type DeviceModelInfo } from "./model-json.ts";

export const deviceModelPath = (run: string) => path.join("models", "encoder", run, "device", "model.json");

type Typed = Int8Array | Int32Array | Float32Array;
const toB64 = (a: Typed) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");

export function saveDeviceModel(file: string, model: DeviceModel, info: DeviceModelInfo): void {
  const layers = model.layers.map((l) => ({ ...l, weights: toB64(l.weights), biasQ: toB64(l.biasQ), multiplier: toB64(l.multiplier) }));
  const head = { ...model.head, weights: toB64(model.head.weights), scales: toB64(model.head.scales), bias: toB64(model.head.bias) };
  writeFileSync(file, JSON.stringify({ format: MODEL_FILE_FORMAT, info, model: { ...model, layers, head } }));
}

export function loadDeviceModel(file: string): DeviceModelFile {
  return parseDeviceModel(JSON.parse(readFileSync(file, "utf8")), file);
}
