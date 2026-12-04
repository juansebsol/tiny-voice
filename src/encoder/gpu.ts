/**
 * TensorFlow.js on the Mac's GPU, from plain Node.js.
 *
 * Node has no WebGPU of its own, so the `webgpu` package (Google's Dawn
 * implementation, the same code Chrome uses) provides `navigator.gpu`, and
 * TensorFlow.js's WebGPU backend runs on top of it, on Metal.
 * Measured on an M4: ~1,200 training samples/s for this encoder, versus a few
 * per second on the pure-JavaScript CPU backend.
 *
 * Rule for code that uses this backend: read tensors with `await t.data()`,
 * never `dataSync()`. The synchronous path needs a browser canvas and crashes in Node.
 */
import * as tf from "@tensorflow/tfjs";

export type Backend = "webgpu" | "cpu";

export async function initTf(backend: Backend = process.env.TINY_VOICE_BACKEND === "cpu" ? "cpu" : "webgpu"): Promise<typeof tf> {
  if (backend === "webgpu") {
    const { create, globals } = await import("webgpu");
    Object.assign(globalThis, globals);
    Object.defineProperty(globalThis.navigator, "gpu", { value: create([]), configurable: true });
    // The backend checks for navigator.gpu when it is first imported, so import it only now.
    await import("@tensorflow/tfjs-backend-webgpu");
  }
  if (!(await tf.setBackend(backend))) throw new Error(`Could not start the TensorFlow.js "${backend}" backend`);
  await tf.ready();
  return tf;
}

export { tf };
