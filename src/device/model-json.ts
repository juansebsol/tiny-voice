/**
 * Reading the device model file (models/encoder/<run>/device/model.json) from
 * its parsed JSON, with nothing Node-specific: the Mac tools (model-file.ts)
 * and the web page of the Hugging Face Space (src/playground/browser.ts) both
 * use it, so they decode exactly the same numbers.
 *
 * Typed arrays are stored as base64 of their raw little-endian bytes, so every
 * int8 weight and every float32 multiplier round-trips bit for bit.
 */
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

type Typed = Int8Array | Int32Array | Float32Array;

function fromB64<T extends Typed>(text: string, Kind: { new (buffer: ArrayBuffer): T }): T {
  const binary = atob(text);
  const copy = new ArrayBuffer(binary.length); // aligned, owned copy
  const bytes = new Uint8Array(copy);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return new Kind(copy);
}

/** `json` is the parsed content of model.json; `source` names it in error messages. */
export function parseDeviceModel(json: any, source = "model.json"): DeviceModelFile {
  if (json?.format !== MODEL_FILE_FORMAT) throw new Error(`${source}: unknown format ${json?.format}`);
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
