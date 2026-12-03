/**
 * A thin wrapper around kokoro-js.
 *
 * Kokoro-82M is a text-to-speech (TTS) neural network with 82 million
 * parameters. kokoro-js runs its ONNX export locally through
 * Transformers.js and onnxruntime-node. We use it only as a data factory: it
 * is not part of the model we train, and it never runs on the ESP32.
 */
import path from "node:path";
import { env } from "@huggingface/transformers";
import { KokoroTTS, type GenerateOptions } from "kokoro-js";
import type { Config } from "../config.ts";

export interface Speech {
  samples: Float32Array;
  sampleRate: number;
}

export interface Tts {
  voices: string[];
  render(text: string, voice: string, speed: number): Promise<Speech>;
}

/** Downloaded model files are cached here, so they are fetched only once. */
export const MODEL_CACHE_DIR = path.resolve(".cache/huggingface");

export async function loadTts(config: Config): Promise<Tts> {
  env.cacheDir = MODEL_CACHE_DIR;
  const reported = new Map<string, number>();
  const tts = await KokoroTTS.from_pretrained(config.tts.modelId, {
    dtype: config.tts.dtype,
    device: config.tts.device,
    progress_callback: (info) => {
      // First run only: report download progress in 10% steps.
      if (info.status === "progress" && info.total > 1_000_000) {
        const step = Math.floor(info.progress / 10) * 10;
        if ((reported.get(info.file) ?? -1) < step) {
          reported.set(info.file, step);
          console.log(`  downloading ${info.file}: ${step}% of ${(info.total / 1e6).toFixed(0)} MB`);
        }
      }
    },
  });
  const voices = Object.keys(tts.voices);
  return {
    voices,
    async render(text, voice, speed) {
      const audio = await tts.generate(text, { voice: voice as GenerateOptions["voice"], speed });
      return { samples: audio.audio, sampleRate: audio.sampling_rate };
    },
  };
}
