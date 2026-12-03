/**
 * npm run dataset:upload
 *
 * Uploads the dataset to your Edge Impulse project through the official
 * ingestion API (https://docs.edgeimpulse.com/apis/ingestion). It needs no
 * extra CLI install and keeps our splits exactly as generated:
 *
 *   our split      →  Edge Impulse category
 *   training       →  training
 *   validation     →  validation   (needs "Explicit validation set" enabled in Studio; see docs/TRAINING.md §7)
 *   testing        →  testing      (never used for training)
 *
 * Every sample carries metadata (voice, accent, gender, split, recording),
 * which you can filter on in Studio.
 *
 * Options (after `--`):
 *   --dry-run                    show what would be uploaded, send nothing
 *   --split a,b                  only these splits (default: all three)
 *   --validation-mode MODE       "explicit" (default) or "training" (see docs/TRAINING.md §7)
 *   --concurrency N              parallel uploads (default 4)
 *
 * The API key comes from the EI_API_KEY environment variable (put it in .env).
 * Progress is saved in dataset/.upload-state.json, so re-running skips files
 * that were already uploaded.
 */
import { createHash } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { DEFAULT_CONFIG_PATH, loadConfig, SPLITS, type Split } from "../config.ts";
import { readManifest, type ManifestEntry } from "../dataset/manifest.ts";

const INGESTION_URL = process.env.EI_INGESTION_URL ?? "https://ingestion.edgeimpulse.com";
const STATE_FILE = ".upload-state.json";
const MAX_ATTEMPTS = 4;

type Category = "training" | "validation" | "testing";
type UploadState = Record<string, Record<string, { category: Category; at: string; duplicate?: boolean }>>;

const { values: args } = parseArgs({
  options: {
    "dry-run": { type: "boolean", default: false },
    split: { type: "string", default: SPLITS.join(",") },
    "validation-mode": { type: "string", default: "explicit" },
    concurrency: { type: "string", default: "4" },
    config: { type: "string", default: DEFAULT_CONFIG_PATH },
  },
});

class FatalError extends Error {}

async function main(): Promise<void> {
  const config = loadConfig(args.config);
  const dir = path.resolve(config.outputDir);
  const manifest = readManifest(dir);
  if (manifest.length === 0) throw new Error(`No samples in ${config.outputDir}/. Run: npm run generate`);

  const mode = args["validation-mode"];
  if (mode !== "explicit" && mode !== "training") throw new Error(`--validation-mode must be "explicit" or "training"`);
  const splits = args.split.split(",").map((s) => s.trim()) as Split[];
  for (const s of splits) if (!SPLITS.includes(s)) throw new Error(`--split: unknown split "${s}"`);

  assertNoLeakage(manifest);

  const categoryOf = (split: Split): Category => (split === "validation" && mode === "training" ? "training" : split);
  const apiKey = process.env.EI_API_KEY?.trim() ?? "";
  const dryRun = args["dry-run"];
  if (!dryRun && !/^ei_[0-9a-f]+$/i.test(apiKey)) {
    throw new Error(
      "EI_API_KEY is missing or malformed.\n  1. Studio → Dashboard → Keys → Add new API key (role: Ingestion)\n  2. cp .env.example .env and paste the key into EI_API_KEY",
    );
  }

  // Progress is tracked per API key (= per project), never storing the key itself.
  const statePath = path.join(dir, STATE_FILE);
  const state: UploadState = existsSync(statePath) ? JSON.parse(readFileSync(statePath, "utf8")) : {};
  const project = dryRun ? "dry-run" : createHash("sha256").update(apiKey).digest("hex").slice(0, 12);
  const done = (state[project] ??= {});

  // Order: validation first, because it fails fast if explicit validation is not enabled; then testing, then training.
  const order: Split[] = ["validation", "testing", "training"];
  const todo = manifest
    .filter((e) => splits.includes(e.split) && !done[e.id])
    .sort((a, b) => order.indexOf(a.split) - order.indexOf(b.split) || a.id.localeCompare(b.id));

  const summary: Record<string, Record<string, number>> = {};
  for (const e of todo) {
    const key = `${e.split} → ${categoryOf(e.split)}`;
    summary[key] ??= {};
    summary[key]![e.label] = (summary[key]![e.label] ?? 0) + 1;
  }
  console.log(`Edge Impulse ingestion: ${INGESTION_URL}`);
  console.log(`Already uploaded for this project: ${Object.keys(done).length}   To upload now: ${todo.length}`);
  if (todo.length) console.table(summary);
  if (mode === "training" && todo.some((e) => e.split === "validation")) {
    console.log('Validation samples go to the training category. In Studio, set "Split train/validation set on metadata key" to "voice".');
  }
  if (todo.length) console.log("Example metadata:", metadataFor(todo[0]!));
  if (dryRun || todo.length === 0) {
    if (todo.length === 0) console.log("Nothing to upload.");
    else console.log("\nDry run: nothing was sent.");
    return;
  }

  const save = () => writeFileSync(statePath, JSON.stringify(state, null, 2) + "\n");
  let uploaded = 0;
  let duplicates = 0;
  const failures: string[] = [];
  let next = 0;
  let fatal: Error | null = null;

  const worker = async () => {
    while (next < todo.length && !fatal) {
      const entry = todo[next++]!;
      const category = categoryOf(entry.split);
      try {
        const result = await uploadOne(entry, category, apiKey, dir);
        done[entry.id] = { category, at: new Date().toISOString(), ...(result === "duplicate" ? { duplicate: true } : {}) };
        save();
        if (result === "duplicate") duplicates++;
        else uploaded++;
        const n = uploaded + duplicates;
        if (n % 25 === 0 || n === todo.length) console.log(`  ${n}/${todo.length} uploaded`);
      } catch (error) {
        if (error instanceof FatalError) fatal = error;
        else failures.push(`${entry.id}: ${(error as Error).message}`);
      }
    }
  };
  const concurrency = Math.max(1, Math.min(16, Number(args.concurrency) || 4));
  await Promise.all(Array.from({ length: concurrency }, worker));

  console.log(`\nUploaded ${uploaded}, already present ${duplicates}, failed ${failures.length}.`);
  for (const f of failures.slice(0, 10)) console.log(`  ✗ ${f}`);
  if (fatal) throw fatal;
  if (failures.length) {
    console.log("Run the same command again to retry the failures.");
    process.exitCode = 1;
  } else {
    console.log("Next: open Studio → Data acquisition and check the Training / Validation / Test tabs (docs/TRAINING.md §7).");
  }
}

function metadataFor(entry: ManifestEntry): Record<string, string> {
  const meta: Record<string, string> = { split: entry.split, source: entry.source, recording: entry.recordingId };
  if (entry.voice) meta.voice = entry.voice;
  if (entry.accent) meta.accent = entry.accent;
  if (entry.gender) meta.gender = entry.gender;
  if (entry.text) meta.text = entry.text;
  return meta;
}

/** Returns "uploaded" or "duplicate"; throws on failure (FatalError stops all workers). */
async function uploadOne(entry: ManifestEntry, category: Category, apiKey: string, dir: string): Promise<"uploaded" | "duplicate"> {
  const bytes = readFileSync(path.join(dir, entry.file));
  for (let attempt = 1; ; attempt++) {
    const form = new FormData();
    form.append("data", new Blob([bytes], { type: "audio/wav" }), path.basename(entry.file));
    let response: Response;
    try {
      response = await fetch(`${INGESTION_URL}/api/${category}/files`, {
        method: "POST",
        // Don't set Content-Type: fetch adds multipart/form-data with the correct boundary itself.
        headers: {
          "x-api-key": apiKey,
          "x-label": entry.label,
          "x-metadata": asciiJson(metadataFor(entry)),
          "x-disallow-duplicates": "1",
        },
        body: form,
      });
    } catch (error) {
      if (attempt < MAX_ATTEMPTS) {
        await sleep(1000 * 2 ** (attempt - 1));
        continue;
      }
      throw new Error(`network error: ${(error as Error).message}`);
    }

    const text = await response.text();
    let body: { success?: boolean; error?: string; files?: Array<{ success: boolean; error?: string }> } = {};
    try {
      body = JSON.parse(text);
    } catch {
      /* non-JSON error page */
    }
    const fileResult = body.files?.[0];
    const message = fileResult?.error ?? body.error ?? text.slice(0, 200);

    if (response.ok && body.success !== false && fileResult?.success) return "uploaded";
    if (/duplicate|already exists/i.test(message)) return "duplicate";
    if (response.status === 401 || response.status === 403) {
      throw new FatalError(`Edge Impulse rejected the API key (HTTP ${response.status}). Check EI_API_KEY in .env.`);
    }
    if (category === "validation" && response.status >= 400 && response.status < 500) {
      throw new FatalError(
        `Upload to the validation category failed (HTTP ${response.status}: ${message}).\n` +
          `  Enable it first: Studio → Data acquisition → Dataset → ⋮ → Advanced settings → "Explicit validation set".\n` +
          `  Or upload validation samples into training with: npm run dataset:upload -- --validation-mode training`,
      );
    }
    if ((response.status === 429 || response.status >= 500) && attempt < MAX_ATTEMPTS) {
      await sleep(1000 * 2 ** (attempt - 1));
      continue;
    }
    throw new Error(`HTTP ${response.status}: ${message}`);
  }
}

/** Refuses to upload if any speaker or recording appears in more than one split. */
function assertNoLeakage(manifest: ManifestEntry[]): void {
  const seen = new Map<string, Split>();
  for (const e of manifest) {
    for (const key of [e.voice && `voice ${e.voice}`, `recording ${e.recordingId}`]) {
      if (!key) continue;
      const other = seen.get(key);
      if (other && other !== e.split) {
        throw new Error(`Refusing to upload: ${key} appears in both ${other} and ${e.split}. Run npm run dataset:validate.`);
      }
      seen.set(key, e.split);
    }
  }
}

/** HTTP headers must be ASCII, so escape anything else as a JSON \u sequence. */
function asciiJson(value: unknown): string {
  return JSON.stringify(value).replace(/[\u0080-￿]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));

main().catch((error: Error) => {
  console.error(`\n✗ ${error.message}`);
  process.exit(1);
});
