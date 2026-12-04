/**
 * Run the encoder over stored clips (inference mode, no augmentation).
 *
 * Every batch has exactly the same shape (BATCH clips; the last one is padded
 * with zeros), because the WebGPU backend keeps a pool of GPU buffers per tensor
 * size: one fixed size means the buffers are reused instead of piling up. The
 * padding can't change results: inference uses batch-norm's fixed statistics,
 * so each clip's embedding is independent of the others in the batch.
 */
import type { Tensor2D, Tensor4D } from "@tensorflow/tfjs";
import { FEATURE_SIZE, FRAMES, MEL_BINS, normalizeForModel, u8ToDb } from "../features/logmel.ts";
import { tf } from "./gpu.ts";
import type { Clips } from "../corpus/store.ts";
import { forward, l2Normalize, type EncoderParams } from "./model.ts";

/** Same as the training batch size, so training and evaluation share GPU buffers. */
export const BATCH = 256;

type Fill = (clip: Uint8Array, row: number, out: Float32Array, offset: number) => void;

const plainInput: Fill = (clip, _row, out, offset) => normalizeForModel(u8ToDb(clip), out, offset);

async function embedRows(run: (input: Tensor4D) => Tensor2D, dim: number, store: Clips, rows: number[], fill: Fill): Promise<Float32Array> {
  const out = new Float32Array(store.count * dim);
  const inputs = new Float32Array(BATCH * FEATURE_SIZE);
  for (let start = 0; start < rows.length; start += BATCH) {
    const chunk = rows.slice(start, start + BATCH);
    inputs.fill(0);
    chunk.forEach((r, i) => fill(store.features(r), r, inputs, i * FEATURE_SIZE));
    const result = tf.tidy(() => run(tf.tensor4d(inputs, [BATCH, FRAMES, MEL_BINS, 1])));
    const values = (await result.data()) as Float32Array;
    result.dispose();
    chunk.forEach((r, i) => out.set(values.subarray(i * dim, (i + 1) * dim), r * dim));
    if ((start / BATCH) % 40 === 39) collectGarbage();
  }
  return out;
}

const encoderRun = (params: EncoderParams) => (x: Tensor4D) => l2Normalize(forward(params, x, null));

/** Returns a [store.count × dim] matrix; only the requested rows are filled. */
export function embedClips(params: EncoderParams, store: Clips, rows: number[]): Promise<Float32Array> {
  return embedRows(encoderRun(params), params.config.embeddingDim, store, rows, plainInput);
}

/**
 * Embeddings of altered copies of stored clips (e.g. with background noise
 * mixed in): `alter` writes the model input for clip `row` into `out` at `offset`.
 */
export function embedAltered(params: EncoderParams, store: Clips, rows: number[], alter: Fill): Promise<Float32Array> {
  return embedRows(encoderRun(params), params.config.embeddingDim, store, rows, alter);
}

/** Like embedClips, but with any forward function (e.g. the simulated int8 network). */
export function embedClipsWith(run: (input: Tensor4D) => Tensor2D, dim: number, store: Clips, rows: number[]): Promise<Float32Array> {
  return embedRows(run, dim, store, rows, plainInput);
}

/** Baseline "embedding" with no network: the normalised log-Mel spectrogram itself, flattened. */
export function rawFeatureEmbeddings(store: Clips, rows: number[]): { embeddings: Float32Array; dim: number } {
  const out = new Float32Array(store.count * FEATURE_SIZE);
  const tmp = new Float32Array(FEATURE_SIZE);
  for (const r of rows) {
    normalizeForModel(u8ToDb(store.features(r)), tmp, 0);
    let mean = 0;
    for (const v of tmp) mean += v;
    mean /= FEATURE_SIZE;
    let norm = 0;
    for (let i = 0; i < FEATURE_SIZE; i++) {
      tmp[i] -= mean;
      norm += tmp[i] * tmp[i];
    }
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < FEATURE_SIZE; i++) out[r * FEATURE_SIZE + i] = tmp[i] / norm;
  }
  return { embeddings: out, dim: FEATURE_SIZE };
}

/** Free the WebGPU backend's native objects (see train.ts); a no-op unless Node runs with --expose-gc. */
export function collectGarbage(): void {
  (globalThis as { gc?: () => void }).gc?.();
}
