/**
 * Training objectives. Every batch holds W words × M clips each, word-major:
 * rows [w·M, w·M + M) are M different recordings of word w.
 *
 * The loss is the single number training tries to make smaller. Each one
 * says "same word → embeddings close, different words → far apart" in a
 * different way:
 *
 *   ge2e     Generalised end-to-end loss (Wan et al. 2018), the "angular
 *            prototypical" family. For every clip, average the other clips of
 *            its word into a prototype, exactly as on-device enrolment does,
 *            and train the clip to be classified correctly against all
 *            prototypes in the batch by cosine similarity. Training mirrors
 *            how the device will use the model.
 *   triplet  Batch-all triplet loss: every (clip, same-word clip, other-word clip)
 *            triple in the batch must keep the same-word pair closer by a
 *            margin. Triplet loss was best in Rusci & Tuytelaars 2023 (DS-CNN, MSWC).
 *   softmax  A conventional classifier over the training words, whose
 *            pre-softmax vector is then used as the embedding. Baseline only:
 *            published results show it generalises worse to unseen words.
 */
import type { Scalar, Tensor1D, Tensor2D, Variable } from "@tensorflow/tfjs";
import { tf } from "./gpu.ts";
import { l2Normalize } from "./model.ts";

export interface LossState {
  /** GE2E's learnable similarity scale and offset (logits = w·cos + b). */
  scale?: Variable;
  offset?: Variable;
  /** Softmax classifier weights (training words × embedding). */
  classifier?: Variable;
}

export function createLossState(loss: string, embeddingDim: number, trainWords: number, seed: number): LossState {
  if (loss === "ge2e") return { scale: tf.variable(tf.scalar(10), true, "loss/scale"), offset: tf.variable(tf.scalar(-5), true, "loss/offset") };
  if (loss === "softmax") {
    return { classifier: tf.variable(tf.randomNormal([embeddingDim, trainWords], 0, Math.sqrt(1 / embeddingDim), "float32", seed), true, "loss/classifier") };
  }
  return {};
}

export function lossVariables(state: LossState): Variable[] {
  return [state.scale, state.offset, state.classifier].filter((v): v is Variable => v !== undefined);
}

/** GE2E softmax loss on L2-normalised embeddings [W·M, D]. */
export function ge2eLoss(emb: Tensor2D, words: number, clips: number, state: LossState): Scalar {
  const dim = emb.shape[1];
  const e3 = emb.reshape([words, clips, dim]);
  const sums = e3.sum(1); // [W, D]
  const centroids = l2Normalize(sums.div(clips) as Tensor2D);
  const cosAll = tf.matMul(emb, centroids, false, true); // [N, W]: every clip vs every word's prototype
  // A clip's own prototype leaves that clip out, so it cannot simply match itself.
  const exclusive = sums.expandDims(1).sub(e3).div(clips - 1); // [W, M, D]
  const exclusiveNorm = exclusive.div(exclusive.square().sum(-1, true).add(1e-12).sqrt());
  const cosOwn = e3.mul(exclusiveNorm).sum(-1).reshape([words * clips, 1]); // [N, 1]
  const labels = tf.oneHot(tf.range(0, words, 1, "int32").reshape([words, 1]).tile([1, clips]).reshape([words * clips]) as Tensor1D, words);
  const cos = cosAll.mul(tf.scalar(1).sub(labels)).add(cosOwn.mul(labels));
  const scale = tf.relu(state.scale!).add(1e-6); // keep the scale positive
  const logits = cos.mul(scale).add(state.offset!);
  return tf.losses.softmaxCrossEntropy(labels, logits) as Scalar;
}

/**
 * Batch-all triplet loss with cosine distance (1 − cos) on normalised embeddings.
 *
 * Every (anchor, positive, negative) triple in the batch is used: anchor and
 * positive are different clips of the same word, the negative is any other
 * word. Each triple costs relu(d(a,p) − d(a,n) + margin), averaged over the
 * triples that still violate the margin.
 *
 * Why batch-ALL and not batch-HARD (only the single hardest pair per anchor)?
 * We tried batch-hard first: from random weights, with heavy augmentation, it
 * collapsed (every clip mapped to one point, loss stuck at exactly the margin,
 * a known failure mode, Hermans et al. 2017). Batch-all gives far more signal
 * early in training.
 *
 * Memory: the obvious version builds an N×N×N tensor of every triple (256³
 * floats = 67 MB, a dozen of them with gradients), which pushed the GPU into
 * paging and slowed training ~30×. Each anchor has only M − 1 positives (the
 * other clips of its word), so we loop over those M − 1 "offsets" instead and
 * never hold more than N×N values. Same maths, ~250× less memory.
 */
export function tripletLoss(emb: Tensor2D, words: number, clips: number, margin: number): Scalar {
  const n = words * clips;
  const distance = tf.scalar(1).sub(tf.matMul(emb, emb, false, true)); // [N, N]
  const wordOf = tf.range(0, words, 1, "int32").reshape([words, 1]).tile([1, clips]).reshape([n]);
  const negativeMask = tf.notEqual(wordOf.expandDims(1), wordOf.expandDims(0)).cast("float32"); // [N, N]: different word
  const flat = distance.reshape([n * n]);
  let total: Scalar = tf.scalar(0);
  let violating: Scalar = tf.scalar(0);
  for (let k = 1; k < clips; k++) {
    // For anchor i (clip c of word w), its k-th positive is clip (c + k) mod M of the same word.
    const positiveIndex = Int32Array.from({ length: n }, (_, i) => {
      const w = Math.floor(i / clips);
      return i * n + w * clips + (((i % clips) + k) % clips);
    });
    const dPositive = tf.gather(flat, tf.tensor1d(positiveIndex, "int32")); // [N]: d(anchor, its k-th positive)
    // cost[a, q] = d(a, p_k) − d(a, q) + margin, for every other-word clip q.
    const cost = dPositive.expandDims(1).sub(distance).add(margin).relu().mul(negativeMask);
    total = total.add(cost.sum());
    // Costs are ≥ 0, so sign() counts the violating triples (and, unlike greater(), it has a gradient).
    violating = violating.add(cost.sign().sum());
  }
  return total.div(violating.add(1e-9)) as Scalar;
}

/** Conventional softmax classifier on the raw (unnormalised) output. */
export function softmaxLoss(raw: Tensor2D, labels: Tensor1D, state: LossState, classes: number): Scalar {
  const logits = tf.matMul(raw, state.classifier! as Tensor2D);
  return tf.losses.softmaxCrossEntropy(tf.oneHot(labels, classes), logits) as Scalar;
}
