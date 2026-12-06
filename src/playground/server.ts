/**
 * tiny-voice playground: try the device engine on the Mac, with your own voice.
 *
 *   npm run playground                 then open http://localhost:5180
 *   npm run playground -- --port 8080 --run ge2e-64 --store other-vocabulary.json
 *
 * The browser only records audio and draws pictures. Everything that decides
 * what you said runs here, in core.ts: the int8 model from
 * models/encoder/<run>/device/model.json, the Core2 app's recording pipeline
 * and the matcher's threshold + margin rule. The Hugging Face Space runs the
 * same core.ts inside the page instead (see browser.ts).
 *
 * Privacy: audio is processed in memory and never written to disk. Only the
 * taught words' prototypes (64 numbers each) and the decision settings are
 * saved, in .playground/vocabulary.json (git-ignored). The server listens on
 * 127.0.0.1 only.
 */
import { createServer, type IncomingMessage, type ServerResponse } from "node:http";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { deviceModelPath, loadDeviceModel } from "../device/model-file.ts";
import { DEVICE_SAMPLE_RATE } from "../device/pipeline.ts";
import { createPlayground, PlaygroundError, type Analysis, type MatchResult, type Vocabulary } from "./core.ts";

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
const STORE_FILE = values.store as string;

/** One line per Listen in the terminal (names and scores only, never audio), to see how it's doing over many tries. */
function logListen(a: Analysis, m: MatchResult) {
  const d = m.decision;
  const verdict = d.status === "recognized" ? `✓ ${d.name}` : d.reason === "empty-vocabulary" ? "no words taught" : `Not sure (${d.reason === "low-similarity" ? "below threshold" : "too close to call"})`;
  const top = [...m.scores].sort((x, y) => y.score - x.score).slice(0, 3).map((s) => `${s.name} ${s.score.toFixed(2)}`).join(", ");
  const peakDb = 20 * Math.log10(a.peak + 1e-9);
  console.log(`  listen: ${verdict}${top ? ` · scores ${top}` : ""} · peak ${peakDb.toFixed(0)} dB · window at ${(a.windowStart / DEVICE_SAMPLE_RATE).toFixed(2)} s`);
}

const playground = createPlayground(
  model,
  info,
  {
    label: STORE_FILE,
    load: () => (existsSync(STORE_FILE) ? (JSON.parse(readFileSync(STORE_FILE, "utf8")) as Vocabulary) : null),
    save: (v) => {
      mkdirSync(path.dirname(STORE_FILE), { recursive: true });
      writeFileSync(STORE_FILE, JSON.stringify(v, null, 1));
    },
  },
  {
    onListen: logListen,
    onLearn: (name, takes, words) => console.log(`  learned "${name}" from ${takes} takes (${words} word(s) now)`),
    onStaleVocabulary: (old) => {
      console.warn(`  ${STORE_FILE} was enrolled with ${old.modelId}, not ${playground.modelId}: starting with an empty vocabulary (the old file is kept as .old).`);
      writeFileSync(`${STORE_FILE}.old`, JSON.stringify(old, null, 1));
    },
  },
);

// HTTP ------------------------------------------------------------------------------------------
async function body(req: IncomingMessage, limit = 4_000_000): Promise<Uint8Array> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    size += chunk.length;
    if (size > limit) throw new PlaygroundError(413, "request too large");
    chunks.push(chunk);
  }
  return Buffer.concat(chunks);
}
function send(res: ServerResponse, status: number, data: unknown): void {
  res.writeHead(status, { "content-type": "application/json", "cache-control": "no-store" });
  res.end(JSON.stringify(data));
}

const PUBLIC_DIR = path.join(import.meta.dirname, "public");
const STATIC: Record<string, string> = { "/": "index.html", "/app.js": "app.js", "/style.css": "style.css", "/recorder-worklet.js": "recorder-worklet.js" };
const TYPES: Record<string, string> = { ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8" };

async function handle(req: IncomingMessage, res: ServerResponse): Promise<void> {
  const url = new URL(req.url ?? "/", "http://localhost");
  if (req.method === "GET" && STATIC[url.pathname]) {
    const file = path.join(PUBLIC_DIR, STATIC[url.pathname]);
    res.writeHead(200, { "content-type": TYPES[path.extname(file)], "cache-control": "no-store" });
    res.end(readFileSync(file));
    return;
  }
  const method = req.method ?? "GET";
  const data = method === "GET" ? undefined : await body(req);
  send(res, 200, playground.request(method, url.pathname + url.search, data));
}

createServer((req, res) => {
  handle(req, res).catch((err: unknown) => {
    const status = err instanceof PlaygroundError ? err.status : 500;
    if (status === 500) console.error(err);
    send(res, status, { error: err instanceof Error ? err.message : String(err) });
  });
}).listen(port, "127.0.0.1", () => {
  const { model: m, words } = playground.info();
  console.log(`tiny-voice playground: http://localhost:${port}`);
  console.log(`  model ${m.id} (int8, ${m.layers} layers, ${m.embeddingDim}-d embeddings), threshold ${info.threshold.toFixed(3)}, margin ${info.margin.toFixed(2)}`);
  console.log(`  ${words.length} word(s) enrolled; saved in ${STORE_FILE} (prototypes only, never audio)`);
});
