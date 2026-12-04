/** Shared between the MSWC planner (mswc-plan.ts) and importer (mswc.ts). */
import path from "node:path";
import type { EncoderConfig } from "../encoder/config.ts";
import { CORPORA_DIR } from "./store.ts";

export const HF_BASE = "https://huggingface.co/datasets/MLCommons/ml_spoken_words/resolve/main/data";
export const PLAN_PATH = path.join(CORPORA_DIR, "mswc-en.plan.json");

export interface MswcPlan {
  source: string;
  license: string;
  created: string;
  config: EncoderConfig["mswc"];
  archives: { index: number; url: string; bytes: number }[];
  words: { train: string[]; dev: string[]; test: string[] };
  speakers: string[];
  /** archive index → [file name, word, speaker index] */
  clips: Record<string, [string, string, number][]>;
}
