/**
 * The playground's engine, with no web server and nothing Node-specific.
 *
 * The same code answers the page in two places:
 *   - on the Mac, behind the local server (server.ts, on 127.0.0.1);
 *   - in the Hugging Face Space, inside the web page itself (browser.ts),
 *     because a static Space has no server.
 *
 * Requests look like the local server's routes (`POST /api/listen?rate=48000`
 * with float32 samples, `POST /api/words` with JSON …), so the page sends the
 * same requests either way.
 *
 * Everything that decides what you said is the code the Core2 is checked
 * against: the int8 model, the Core2 app's recording pipeline
 * (src/device/pipeline.ts) and the threshold + margin rule
 * (src/fewshot/matcher.ts).
 *
 * Audio is processed in memory and dropped. Only the taught words' prototypes
 * (64 numbers each) and the decision settings are handed to the store.
 */
import { resample } from "../audio/resample.ts";
import { deviceFootprint, type DeviceModel } from "../device/engine.ts";
import type { DeviceModelInfo } from "../device/model-json.ts";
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
import { decide, normalize } from "../fewshot/matcher.ts";

export interface Word {
  id: string;
  name: string;
  takes: number;
  prototype: number[];
  created: string;
}
export interface Vocabulary {
  format: "tiny-voice-playground-v1";
  modelId: string;
  threshold: number;
  margin: number;
  words: Word[];
}

/** Where taught words live: a file on the Mac, the browser's storage in the Space. */
export interface VocabularyStore {
  /** Shown on the page: "Taught words are saved in <label>". */
  readonly label: string;
  load(): Vocabulary | null;
  save(vocabulary: Vocabulary): void;
}

export type Analysis = ReturnType<typeof analyzeRecording>;
export interface MatchResult {
  scores: { id: string; name: string; score: number }[];
  decision: ReturnType<typeof decide> & { id: string | null; name: string | null };
  threshold: number;
  margin: number;
  ms: number;
}

export interface PlaygroundHooks {
  /** After every Listen (the local server prints one line per try). */
  onListen?(analysis: Analysis, match: MatchResult): void;
  onLearn?(name: string, takes: number, words: number): void;
  /** The stored words were taught with a different model: they are dropped. */
  onStaleVocabulary?(old: Vocabulary): void;
}

/** A refused request; `status` is the HTTP status the local server answers with. */
export class PlaygroundError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

export type Playground = ReturnType<typeof createPlayground>;

export function createPlayground(model: DeviceModel, info: DeviceModelInfo, store: VocabularyStore, hooks: PlaygroundHooks = {}) {
  const modelId = `${info.run}@${info.step}`;
  const dim = model.head.outC;

  const fresh = (): Vocabulary => ({ format: "tiny-voice-playground-v1", modelId, threshold: info.threshold, margin: info.margin, words: [] });
  let vocab = store.load() ?? fresh();
  // Prototypes only mean something to the model that made them (the device checks the same).
  if (vocab.modelId !== modelId) {
    hooks.onStaleVocabulary?.(vocab);
    vocab = fresh();
  }
  const save = () => store.save(vocab);

  const nextId = () => {
    for (let n = 1; ; n++) {
      const id = `device_${String(n).padStart(3, "0")}`;
      if (!vocab.words.some((w) => w.id === id)) return id;
    }
  };
  const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => {
    let s = 0;
    for (let d = 0; d < dim; d++) s += a[d] * b[d];
    return s;
  };
  const prototypeOf = (takes: Float32Array[]) => normalize(takes.reduce((acc, e) => acc.map((v, d) => v + e[d]), new Float32Array(dim)));

  function match(embedding: ArrayLike<number>, threshold = vocab.threshold, margin = vocab.margin): MatchResult {
    const t0 = performance.now();
    const scores = vocab.words.map((w) => dot(embedding, w.prototype));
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

  function publicInfo() {
    const fp = deviceFootprint(model);
    return {
      model: { id: modelId, run: info.run, checkpoint: info.checkpoint, layers: model.layers.length, embeddingDim: dim, weightBytes: fp.weightBytes, activationBytes: fp.activationBytes },
      defaults: { threshold: info.threshold, margin: info.margin },
      rules: { minTakeConsistency: MIN_TAKE_CONSISTENCY, confusableSimilarity: CONFUSABLE_SIMILARITY, enrolTakes: ENROL_TAKES, recordSeconds: RECORD_SAMPLES / DEVICE_SAMPLE_RATE, sampleRate: DEVICE_SAMPLE_RATE },
      threshold: vocab.threshold,
      margin: vocab.margin,
      words: vocab.words.map((w) => ({ id: w.id, name: w.name, takes: w.takes, created: w.created })),
      storeFile: store.label,
    };
  }

  /** Page audio (float32 at the page's rate) → 1.5 s of 16 kHz int16, as the Core2 microphone delivers it. */
  function recording(query: URLSearchParams, body: Uint8Array | string | undefined) {
    const rate = Number(query.get("rate"));
    if (!(rate >= 8000 && rate <= 192000)) throw new PlaygroundError(400, "missing or invalid ?rate=");
    if (!(body instanceof Uint8Array) || body.length === 0 || body.length % 4 !== 0) throw new PlaygroundError(400, "body must be float32 samples");
    const samples = new Float32Array(body.buffer.slice(body.byteOffset, body.byteOffset + body.length));
    const t0 = performance.now();
    const at16k = resample(samples, rate, DEVICE_SAMPLE_RATE);
    const exact = new Float32Array(RECORD_SAMPLES);
    exact.set(at16k.subarray(0, RECORD_SAMPLES));
    return { recording: toInt16(exact), resampleMs: performance.now() - t0 };
  }
  const analysisJson = (a: Analysis) => ({ windowStart: a.windowStart, features: Array.from(a.features), embedding: Array.from(a.embedding), peak: a.peak, ms: a.ms });
  const parse = <T>(body: Uint8Array | string | undefined): T => JSON.parse(typeof body === "string" ? body : new TextDecoder().decode(body ?? new Uint8Array()));
  const toEmbeddings = (list: unknown): Float32Array[] => {
    if (!Array.isArray(list) || list.length === 0) throw new PlaygroundError(400, "embeddings must be a non-empty array");
    return list.map((e) => {
      if (!Array.isArray(e) || e.length !== dim) throw new PlaygroundError(400, `each embedding must have ${dim} numbers`);
      return Float32Array.from(e as number[]);
    });
  };

  /** One request, as the page sends it to the local server. Returns the JSON answer. */
  function request(method: string, url: string, body?: Uint8Array | string): unknown {
    const { pathname, searchParams } = new URL(url, "http://playground.local");
    const route = `${method} ${pathname}`;

    if (route === "GET /api/info") return publicInfo();

    // One enrolment take or any recording: audio → features → embedding (nothing is matched or saved).
    if (route === "POST /api/analyze") {
      const { recording: r, resampleMs } = recording(searchParams, body);
      return { ...analysisJson(analyzeRecording(model, r)), resampleMs };
    }
    // Push-to-talk: audio → embedding → compare with every taught word → decision.
    if (route === "POST /api/listen") {
      const { recording: r, resampleMs } = recording(searchParams, body);
      const a = analyzeRecording(model, r);
      const m = match(a.embedding);
      hooks.onListen?.(a, m);
      return { ...analysisJson(a), resampleMs, match: m };
    }
    // Re-decide earlier recordings with other settings (the sliders) or after the vocabulary changed.
    if (route === "POST /api/match") {
      const b = parse<{ embedding?: number[]; embeddings?: number[][]; threshold?: number; margin?: number }>(body);
      if (b.embeddings) return { results: toEmbeddings(b.embeddings).map((e) => match(e, b.threshold, b.margin)) };
      return match(toEmbeddings([b.embedding])[0], b.threshold, b.margin);
    }
    // Enrolment check: is each take consistent with the others, and does the new word sound like an existing one?
    if (route === "POST /api/enroll/check") {
      const takes = toEmbeddings(parse<{ embeddings: number[][] }>(body).embeddings);
      const consistency = takes.length > 1 ? takeConsistency(takes) : takes.map(() => 1);
      const prototype = prototypeOf(takes);
      const similar = vocab.words.map((w) => ({ id: w.id, name: w.name, similarity: dot(prototype, w.prototype) })).sort((x, y) => y.similarity - x.similarity);
      return {
        consistency,
        weakTakes: consistency.flatMap((c, i) => (c < MIN_TAKE_CONSISTENCY ? [i] : [])),
        closest: similar[0] ?? null,
        confusable: similar[0] ? similar[0].similarity >= CONFUSABLE_SIMILARITY : false,
      };
    }
    // Save: prototype = normalised mean of the takes. The network does not change.
    if (route === "POST /api/words") {
      const b = parse<{ name: string; embeddings: number[][] }>(body);
      const name = String(b.name ?? "").trim().slice(0, 32);
      if (!name) throw new PlaygroundError(400, "name is required");
      const takes = toEmbeddings(b.embeddings);
      vocab.words.push({ id: nextId(), name, takes: takes.length, prototype: Array.from(prototypeOf(takes)), created: new Date().toISOString() });
      save();
      hooks.onLearn?.(name, takes.length, vocab.words.length);
      return publicInfo();
    }
    if (method === "DELETE" && pathname.startsWith("/api/words/")) {
      const id = decodeURIComponent(pathname.slice("/api/words/".length));
      vocab.words = vocab.words.filter((w) => w.id !== id);
      save();
      return publicInfo();
    }
    if (route === "POST /api/settings") {
      const b = parse<{ threshold?: number; margin?: number; reset?: boolean }>(body);
      if (b.reset) [vocab.threshold, vocab.margin] = [info.threshold, info.margin];
      if (typeof b.threshold === "number" && b.threshold >= -1 && b.threshold <= 1) vocab.threshold = b.threshold;
      if (typeof b.margin === "number" && b.margin >= 0 && b.margin <= 1) vocab.margin = b.margin;
      save();
      return publicInfo();
    }
    throw new PlaygroundError(404, `no route for ${route}`);
  }

  return { modelId, dim, request, match, info: publicInfo };
}
