/**
 * The int8 device model as one JSON file: models/encoder/<run>/device/model.json.
 *
 * `npm run device:export` writes it next to the C++ sources it generates, from
 * the same numbers. Tools that run on the Mac (the playground, evaluating
 * Core2 recordings) load it to compute exactly what the ESP32 computes,
 * without TensorFlow, the training corpora or the float checkpoint.
 *
 * Typed arrays are stored as base64 of their raw little-endian bytes, so every
 * int8 weight and every float32 multiplier round-trips bit for bit.
 */
import { readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import type { ActivationQuant, DeviceConvLayer, DeviceModel } from "./engine.ts";

export const MODEL_FILE_FORMAT = "tiny-voice-device-model-v1";

export interface DeviceModelInfo {
  run: string;
  checkpoint: string;
  step: number;
  /** The default decision rule built into the firmware (kDefaultThreshold, kDefaultMargin). */
  threshold: number;
  margin: number;
}

export interface DeviceModelFile {
  model: DeviceModel;
  info: DeviceModelInfo;
}

export const deviceModelPath = (run: string) => path.join("models", "encoder", run, "device", "model.json");

type Typed = Int8Array | Int32Array | Float32Array;
const toB64 = (a: Typed) => Buffer.from(a.buffer, a.byteOffset, a.byteLength).toString("base64");
function fromB64<T extends Typed>(text: string, Kind: { new (buffer: ArrayBuffer): T; BYTES_PER_ELEMENT: number }): T {
  const bytes = Buffer.from(text, "base64");
  const copy = new ArrayBuffer(bytes.length); // aligned, owned copy
  new Uint8Array(copy).set(bytes);
  return new Kind(copy);
}

export function saveDeviceModel(file: string, model: DeviceModel, info: DeviceModelInfo): void {
  const layers = model.layers.map((l) => ({ ...l, weights: toB64(l.weights), biasQ: toB64(l.biasQ), multiplier: toB64(l.multiplier) }));
  const head = { ...model.head, weights: toB64(model.head.weights), scales: toB64(model.head.scales), bias: toB64(model.head.bias) };
  writeFileSync(file, JSON.stringify({ format: MODEL_FILE_FORMAT, info, model: { ...model, layers, head } }));
}

export function loadDeviceModel(file: string): DeviceModelFile {
  const json = JSON.parse(readFileSync(file, "utf8"));
  if (json.format !== MODEL_FILE_FORMAT) throw new Error(`${file}: unknown format ${json.format}`);
  const m = json.model;
  const layers: DeviceConvLayer[] = m.layers.map((l: Record<string, unknown>) => ({
    ...l,
    weights: fromB64(l.weights as string, Int8Array),
    biasQ: fromB64(l.biasQ as string, Int32Array),
    multiplier: fromB64(l.multiplier as string, Float32Array),
  }));
  const model: DeviceModel = {
    featureVersion: m.featureVersion,
    input: m.input as ActivationQuant,
    layers,
    poolScale: m.poolScale,
    head: {
      inC: m.head.inC,
      outC: m.head.outC,
      weights: fromB64(m.head.weights, Int8Array),
      scales: fromB64(m.head.scales, Float32Array),
      bias: fromB64(m.head.bias, Float32Array),
    },
  };
  return { model, info: json.info as DeviceModelInfo };
}
