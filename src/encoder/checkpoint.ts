/**
 * Save and load encoder weights: a JSON manifest (feature spec, model shape,
 * training step, metrics, tensor names/shapes) plus one float32 binary.
 * Plain enough to read from any language, which matters for the C++ export.
 */
import { mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import path from "node:path";
import { FEATURE_SPEC } from "../features/logmel.ts";
import type { ModelConfig } from "./config.ts";
import { tf } from "./gpu.ts";
import { createEncoder, namedVariables, type EncoderParams } from "./model.ts";

export const CHECKPOINT_FORMAT = "tiny-voice-encoder-v1";

export interface CheckpointManifest {
  format: string;
  featureSpec: typeof FEATURE_SPEC;
  model: ModelConfig;
  step: number;
  created: string;
  info: Record<string, unknown>;
  tensors: { name: string; shape: number[]; offset: number; length: number }[];
}

export async function saveCheckpoint(file: string, params: EncoderParams, step: number, info: Record<string, unknown> = {}): Promise<void> {
  mkdirSync(path.dirname(file), { recursive: true });
  const tensors: CheckpointManifest["tensors"] = [];
  const parts: Float32Array[] = [];
  let offset = 0;
  for (const [name, v] of namedVariables(params)) {
    const data = (await v.data()) as Float32Array;
    tensors.push({ name, shape: v.shape, offset, length: data.length });
    parts.push(data);
    offset += data.length;
  }
  const all = new Float32Array(offset);
  let at = 0;
  for (const p of parts) {
    all.set(p, at);
    at += p.length;
  }
  const manifest: CheckpointManifest = { format: CHECKPOINT_FORMAT, featureSpec: FEATURE_SPEC, model: params.config, step, created: new Date().toISOString(), info, tensors };
  writeFileSync(`${file}.bin.tmp`, Buffer.from(all.buffer));
  writeFileSync(`${file}.json.tmp`, JSON.stringify(manifest, null, 1));
  renameSync(`${file}.bin.tmp`, `${file}.bin`);
  renameSync(`${file}.json.tmp`, `${file}.json`);
}

export function readCheckpoint(file: string): { manifest: CheckpointManifest; weights: Float32Array } {
  const manifest = JSON.parse(readFileSync(`${file}.json`, "utf8")) as CheckpointManifest;
  if (manifest.format !== CHECKPOINT_FORMAT) throw new Error(`${file}.json: unknown format ${manifest.format}`);
  if (JSON.stringify(manifest.featureSpec) !== JSON.stringify(FEATURE_SPEC)) {
    throw new Error(`${file} was trained with feature spec ${manifest.featureSpec.version}; this code computes ${FEATURE_SPEC.version}. Retrain.`);
  }
  const bin = readFileSync(`${file}.bin`);
  return { manifest, weights: new Float32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4) };
}

export function loadCheckpoint(file: string): { params: EncoderParams; manifest: CheckpointManifest } {
  const { manifest, weights } = readCheckpoint(file);
  const params = createEncoder(manifest.model, 0);
  const byName = new Map(manifest.tensors.map((t) => [t.name, t]));
  for (const [name, v] of namedVariables(params)) {
    const t = byName.get(name);
    if (!t) throw new Error(`${file}: missing tensor ${name}`);
    if (t.shape.join() !== v.shape.join()) throw new Error(`${file}: ${name} has shape ${t.shape}, model expects ${v.shape}`);
    v.assign(tf.tensor(weights.slice(t.offset, t.offset + t.length), t.shape, "float32"));
  }
  return { params, manifest };
}

