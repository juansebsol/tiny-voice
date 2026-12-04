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
 *   triplet  Batch-hard triplet loss: for every clip, take its least similar
 *            same-word clip and its most similar other-word clip, and require
 *            a margin between them. Best in Rusci & Tuytelaars 2023 (DS-CNN, MSWC).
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

/** Batch-hard triplet loss with cosine distance (1 − cos) on normalised embeddings. */
export function tripletLoss(emb: Tensor2D, words: number, clips: number, margin: number): Scalar {
  const n = words * clips;
  const distance = tf.scalar(1).sub(tf.matMul(emb, emb, false, true)); // [N, N]
  const wordOf = tf.range(0, words, 1, "int32").reshape([words, 1]).tile([1, clips]).reshape([n]);
  const same = tf.equal(wordOf.expandDims(1), wordOf.expandDims(0)).cast("float32");
  const self = tf.eye(n);
  const positiveMask = same.sub(self);
  const hardestPositive = distance.mul(positiveMask).max(1);
  // Push same-word entries out of the way (+4 exceeds any cosine distance) before taking the minimum.
  const hardestNegative = distance.add(same.mul(4)).min(1);
  return tf.relu(hardestPositive.sub(hardestNegative).add(margin)).mean() as Scalar;
}

/** Conventional softmax classifier on the raw (unnormalised) output. */
export function softmaxLoss(raw: Tensor2D, labels: Tensor1D, state: LossState, classes: number): Scalar {
  const logits = tf.matMul(raw, state.classifier! as Tensor2D);
  return tf.losses.softmaxCrossEntropy(tf.oneHot(labels, classes), logits) as Scalar;
}
