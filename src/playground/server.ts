/**
 * tiny-voice playground: try the device engine on the Mac, with your own voice.
 *
 *   npm run playground                 then open http://localhost:5180
 *   npm run playground -- --port 8080 --run ge2e-64 --store other-vocabulary.json
 *
 * The browser only records audio and draws pictures. Everything that decides
 * what you said runs here, in the same TypeScript the Core2 is checked
 * against: the int8 model from models/encoder/<run>/device/model.json, the
 * Core2 app's recording pipeline (src/device/pipeline.ts) and the matcher's
 * threshold + margin rule (src/fewshot/matcher.ts).
 *
 * Privacy: audio is processed in memory and never written to disk. Only the
 * enrolled words' prototypes (64 numbers each) and the decision settings are
 * saved, in .playground/vocabulary.json (git-ignored). The server listens on
 * 127.0.0.1 only.
 */
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { resample } from "../audio/resample.ts";
import { decide, normalize } from "../fewshot/matcher.ts";
import { deviceFootprint } from "../device/engine.ts";
import { deviceModelPath, loadDeviceModel } from "../device/model-file.ts";
import {
  analyzeRecording,
  CONFUSABLE_SIMILARITY,
  DEVICE_SAMPLE_RATE,
  ENROL_TAKES,
  MIN_TAKE_CONSISTENCY,
  RECORD_SAMPLES,
  takeConsistency,
  toInt16,
} from "../device/pipeline.ts";

const { values } = parseArgs({
  options: { port: { type: "string", default: "5180" }, run: { type: "string", default: "ge2e-64" }, store: { type: "string", default: path.join(".playground", "vocabulary.json") } },
});
const port = Number(values.port);
const run = values.run as string;

const modelFile = deviceModelPath(run);
if (!existsSync(modelFile)) {
  console.error(`No device model at ${modelFile}. Create it with: npm run device:export -- --run ${run}`);
  process.exit(1);
}
const { model, info } = loadDeviceModel(modelFile);
const modelId = `${info.run}@${info.step}`;
const dim = model.head.outC;

// Vocabulary ------------------------------------------------------------------------------------
interface Word {
  id: string;
  name: string;
  takes: number;
  prototype: number[];
  created: string;
}
interface Vocabulary {
  format: "tiny-voice-playground-v1";
  modelId: string;
  threshold: number;
  margin: number;
  words: Word[];
}
const STORE_FILE = values.store as string;

function freshVocabulary(): Vocabulary {
  return { format: "tiny-voice-playground-v1", modelId, threshold: info.threshold, margin: info.margin, words: [] };
}
function loadVocabulary(): Vocabulary {
  if (!existsSync(STORE_FILE)) return freshVocabulary();
  const v = JSON.parse(readFileSync(STORE_FILE, "utf8")) as Vocabulary;
  // Prototypes only mean something to the model that made them (the device checks the same).
  if (v.modelId !== modelId) {
    console.warn(`  ${STORE_FILE} was enrolled with ${v.modelId}, not ${modelId}: starting with an empty vocabulary (the old file is kept as .old).`);
    writeFileSync(`${STORE_FILE}.old`, JSON.stringify(v, null, 1));
    return freshVocabulary();
  }
  return v;
}
let vocab = loadVocabulary();
function saveVocabulary(): void {
  mkdirSync(path.dirname(STORE_FILE), { recursive: true });
  writeFileSync(STORE_FILE, JSON.stringify(vocab, null, 1));
}
function nextId(): string {
  for (let n = 1; ; n++) {
    const id = `device_${String(n).padStart(3, "0")}`;
    if (!vocab.words.some((w) => w.id === id)) return id;
  }
}
const dotF = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let s = 0;
  for (let d = 0; d < dim; d++) s += a[d] * b[d];
  return s;
};

// Request helpers -------------------------------------------------------------------------------
async function body(req: IncomingMessage, limit = 4_000_000): Promise<Buffer> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new HttpError(413, "request too large");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
class HttpError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}
const json = async <T>(req: IncomingMessage) => JSON.parse((await body(req)).toString("utf8")) as T;
function send(res: ServerResponse, status: number, data: unknown): void {
  res.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" });
  res.end(JSON.stringify(data));
}

/** Browser audio (float32 at the browser's rate) → 1.5 s of 16 kHz int16, as the Core2 microphone delivers it. */
async function readRecording(req: IncomingMessage, url: URL): Promise<{ recording: Int16Array; resampleMs: number }> {
  const rate = Number(url.searchParams.get("rate"));
  if (!(rate >= 8000 && rate <= 192000)) throw new HttpError(400, "missing or invalid ?rate=");
  const raw = await body(req);
  if (raw.length % 4 !== 0 || raw.length === 0) throw new HttpError(400, "body must be float32 samples");
  const samples = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const t0 = performance.now();
  const at16k = resample(samples, rate, DEVICE_SAMPLE_RATE);
  const exact = new Float32Array(RECORD_SAMPLES);
  exact.set(at16k.subarray(0, RECORD_SAMPLES));
  return { recording: toInt16(exact), resampleMs: performance.now() - t0 };
}

function analysisJson(a: ReturnType<typeof analyzeRecording>) {
  return { windowStart: a.windowStart, features: Array.from(a.features), embedding: Array.from(a.embedding), peak: a.peak, ms: a.ms };
}

function match(embedding: ArrayLike<number>, threshold = vocab.threshold, margin = vocab.margin) {
  const t0 = performance.now();
  const scores = vocab.words.map((w) => dotF(embedding, w.prototype));
  const d = decide(scores, threshold, margin);
  const ms = performance.now() - t0;
  return {
    scores: vocab.words.map((w, i) => ({ id: w.id, name: w.name, score: scores[i] })),
    decision: { ...d, id: d.index >= 0 ? vocab.words[d.index].id : null, name: d.index >= 0 ? vocab.words[d.index].name : null },
    threshold,
    margin,
    ms,
  };
}

/** One line per Listen in the terminal (names and scores only, never audio), to see how it's doing over many tries. */
function logListen(a: ReturnType<typeof analyzeRecording>, m: ReturnType<typeof match>) {
  const d = m.decision;
  const verdict = d.status === "recognized" ? `✓ ${d.name}` : d.reason === "empty-vocabulary" ? "no words taught" : `Not sure (${d.reason === "low-similarity" ? "below threshold" : "too close to call"})`;
  const top = [...m.scores].sort((x, y) => y.score - x.score).slice(0, 3).map((s) => `${s.name} ${s.score.toFixed(2)}`).join(", ");
  const peakDb = 20 * Math.log10(a.peak + 1e-9);
  console.log(`  listen: ${verdict}${top ? ` · scores ${top}` : ""} · peak ${peakDb.toFixed(0)} dB · window at ${(a.windowStart / DEVICE_SAMPLE_RATE).toFixed(2)} s`);
}

function publicInfo() {
  const fp = deviceFootprint(model);
  return {
    model: { id: modelId, run: info.run, checkpoint: info.checkpoint, layers: model.layers.length, embeddingDim: dim, weightBytes: fp.weightBytes, activationBytes: fp.activationBytes },
    defaults: { threshold: info.threshold, margin: info.margin },
    rules: { minTakeConsistency: MIN_TAKE_CONSISTENCY, confusableSimilarity: CONFUSABLE_SIMILARITY, enrolTakes: ENROL_TAKES, recordSeconds: RECORD_SAMPLES / DEVICE_SAMPLE_RATE, sampleRate: DEVICE_SAMPLE_RATE },
    threshold: vocab.threshold,
    margin: vocab.margin,
    words: vocab.words.map((w) => ({ id: w.id, name: w.name, takes: w.takes, created: w.created })),
    storeFile: STORE_FILE,
  };
}

const toEmbeddings = (list: unknown): Float32Array[] => {
  if (!Array.isArray(list) || list.length === 0) throw new HttpError(400, "embeddings must be a non-empty array");
  return list.map((e) => {
    if (!Array.isArray(e) || e.length !== dim) throw new HttpError(400, `each embedding must have ${dim} numbers`);
    return Float32Array.from(e as number[]);
  });
};

// Routes ----------------------------------------------------------------------------------------
const PUBLIC_DIR = path.join(import.meta.dirname, "public");
const STATIC: Record<string, string> = { "/": "index.html", "/app.js": "app.js", "/style.css": "style.css", "/recorder-worklet.js": "recorder-worklet.js" };
const TYPES: Record<string, string> = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8" };

async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const url = new URL(req.url ?? "/", "http://localhost");
  const route = `${req.method} ${url.pathname}`;

  if (req.method === "GET" && STATIC[url.pathname]) {
    const file = path.join(PUBLIC_DIR, STATIC[url.pathname]);
    res.writeHead(200, { "content-type": TYPES[path.extname(file)], "cache-control": "no-store" });
    res.end(readFileSync(file));
    return;
  }
  if (route === "GET /api/info") return send(res, 200, publicInfo());

  // One enrolment take or any recording: audio → features → embedding (nothing is matched or saved).
  if (route === "POST /api/analyze") {
    const { recording, resampleMs } = await readRecording(req, url);
    const a = analyzeRecording(model, recording);
    return send(res, 200, { ...analysisJson(a), resampleMs });
  }
  // Push-to-talk: audio → embedding → compare with every enrolled word → decision.
  if (route === "POST /api/listen") {
    const { recording, resampleMs } = await readRecording(req, url);
    const a = analyzeRecording(model, recording);
    const m = match(a.embedding);
    logListen(a, m);
    return send(res, 200, { ...analysisJson(a), resampleMs, match: m });
  }
  // Re-decide earlier recordings with other settings (the sliders) or after the vocabulary changed.
  if (route === "POST /api/match") {
    const b = await json<{ embedding?: number[]; embeddings?: number[][]; threshold?: number; margin?: number }>(req);
    if (b.embeddings) return send(res, 200, { results: toEmbeddings(b.embeddings).map((e) => match(e, b.threshold, b.margin)) });
    return send(res, 200, match(toEmbeddings([b.embedding])[0], b.threshold, b.margin));
  }
  // Enrolment check: is each take consistent with the others, and does the new word sound like an existing one?
  if (route === "POST /api/enroll/check") {
    const b = await json<{ embeddings: number[][] }>(req);
    const takes = toEmbeddings(b.embeddings);
    const consistency = takes.length > 1 ? takeConsistency(takes) : takes.map(() => 1);
    const prototype = normalize(takes.reduce((acc, e) => acc.map((v, d) => v + e[d]), new Float32Array(dim)));
    const similar = vocab.words.map((w) => ({ id: w.id, name: w.name, similarity: dotF(prototype, w.prototype) })).sort((x, y) => y.similarity - x.similarity);
    return send(res, 200, {
      consistency,
      weakTakes: consistency.flatMap((c, i) => (c < MIN_TAKE_CONSISTENCY ? [i] : [])),
      closest: similar[0] ?? null,
      confusable: similar[0] ? similar[0].similarity >= CONFUSABLE_SIMILARITY : false,
    });
  }
  // Save: prototype = normalised mean of the takes. The network does not change.
  if (route === "POST /api/words") {
    const b = await json<{ name: string; embeddings: number[][] }>(req);
    const name = String(b.name ?? "").trim().slice(0, 32);
    if (!name) throw new HttpError(400, "name is required");
    const takes = toEmbeddings(b.embeddings);
    const prototype = normalize(takes.reduce((acc, e) => acc.map((v, d) => v + e[d]), new Float32Array(dim)));
    const word: Word = { id: nextId(), name, takes: takes.length, prototype: Array.from(prototype), created: new Date().toISOString() };
    vocab.words.push(word);
    saveVocabulary();
    console.log(`  learned "${name}" from ${takes.length} takes (${vocab.words.length} word(s) now)`);
    return send(res, 200, publicInfo());
  }
  if (req.method === "DELETE" && url.pathname.startsWith("/api/words/")) {
    const id = decodeURIComponent(url.pathname.slice("/api/words/".length));
    vocab.words = vocab.words.filter((w) => w.id !== id);
    saveVocabulary();
    return send(res, 200, publicInfo());
  }
  if (route === "POST /api/settings") {
    const b = await json<{ threshold?: number; margin?: number; reset?: boolean }>(req);
    if (b.reset) [vocab.threshold, vocab.margin] = [info.threshold, info.margin];
    if (typeof b.threshold === "number" && b.threshold >= -1 && b.threshold <= 1) vocab.threshold = b.threshold;
    if (typeof b.margin === "number" && b.margin >= 0 && b.margin <= 1) vocab.margin = b.margin;
    saveVocabulary();
    return send(res, 200, publicInfo());
  }
  throw new HttpError(404, `no route for ${route}`);
}

createServer((req, res) => {
  handle(req, res).catch((err: unknown) => {
    const status = err instanceof HttpError ? err.status : 500;
    if (status === 500) console.error(err);
    send(res, status, { error: err instanceof Error ? err.message : String(err) });
  });
}).listen(port, "127.0.0.1", () => {
  console.log(`tiny-voice playground: http://localhost:${port}`);
  console.log(`  model ${modelId} (int8, ${model.layers.length} layers, ${dim}-d embeddings), threshold ${info.threshold.toFixed(3)}, margin ${info.margin.toFixed(2)}`);
  console.log(`  ${vocab.words.length} word(s) enrolled; saved in ${STORE_FILE} (prototypes only, never audio)`);
});
