import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { deviceModelPath, loadDeviceModel } from "../src/device/model-file.ts";
import { createPlayground, PlaygroundError, type Vocabulary, type VocabularyStore } from "../src/playground/core.ts";

const { model, info } = loadDeviceModel(deviceModelPath("ge2e-64"));
const memoryStore = (initial: Vocabulary | null = null): VocabularyStore & { saved: Vocabulary | null } => ({
  label: "memory",
  saved: initial,
  load() {
    return this.saved;
  },
  save(v) {
    this.saved = structuredClone(v);
  },
});

/** 1.5 s at 48 kHz, like the page sends: silence, a gliding tone with an envelope, silence. */
function recording(f0: number): Uint8Array {
  const rate = 48000;
  const x = new Float32Array(Math.round(1.5 * rate));
  for (let i = Math.round(0.4 * rate); i < Math.round(0.9 * rate); i++) {
    const t = i / rate - 0.4;
    x[i] = 0.2 * Math.sin(Math.PI * (t / 0.5)) * Math.sin(2 * Math.PI * (f0 + 400 * t) * t);
  }
  return new Uint8Array(x.buffer);
}

test("the playground core answers the page's requests without a server", () => {
  const store = memoryStore();
  const learned: string[] = [];
  const p = createPlayground(model, info, store, { onLearn: (name) => learned.push(name) });
  const json = (body: unknown) => JSON.stringify(body);

  const a = p.request("POST", "/api/analyze?rate=48000", recording(300)) as { embedding: number[]; features: number[] };
  assert.equal(a.embedding.length, 64);
  assert.equal(a.features.length, 49 * 40);
  assert.ok(Math.abs(Math.hypot(...a.embedding) - 1) < 1e-3, "fingerprints have length 1");

  const saved = p.request("POST", "/api/words", json({ name: "  Glide  ", embeddings: [a.embedding, a.embedding] })) as { words: { id: string; name: string; takes: number }[] };
  assert.deepEqual(saved.words.map((w) => [w.name, w.takes]), [["Glide", 2]]);
  assert.deepEqual(learned, ["Glide"]);
  assert.equal(store.saved?.words.length, 1, "taught words go to the store");
  assert.ok(!JSON.stringify(store.saved).includes("features"), "the store gets fingerprints, never sound");

  const heard = p.request("POST", "/api/listen?rate=48000", recording(300)) as { match: { decision: { status: string; name: string | null } } };
  assert.equal(heard.match.decision.status, "recognized");
  assert.equal(heard.match.decision.name, "Glide");

  const after = p.request("DELETE", `/api/words/${saved.words[0].id}`) as { words: unknown[] };
  assert.equal(after.words.length, 0);

  assert.throws(() => p.request("POST", "/api/analyze?rate=12", recording(300)), (e: unknown) => e instanceof PlaygroundError && e.status === 400);
  assert.throws(() => p.request("GET", "/api/nothing"), (e: unknown) => e instanceof PlaygroundError && e.status === 404);
});

test("words taught with a different model are dropped, not misread", () => {
  const old: Vocabulary = { format: "tiny-voice-playground-v1", modelId: "other@1", threshold: 0.5, margin: 0.1, words: [{ id: "device_001", name: "Old", takes: 8, prototype: new Array(64).fill(0.125), created: "" }] };
  let stale: Vocabulary | null = null;
  const p = createPlayground(model, info, memoryStore(old), { onStaleVocabulary: (v) => (stale = v) });
  const now = p.info();
  assert.equal(now.words.length, 0);
  assert.equal(now.threshold, info.threshold);
  assert.equal((stale as Vocabulary | null)?.modelId, "other@1");
});

test("the Space build ships the page with only browser-loadable modules", () => {
  const out = mkdtempSync(path.join(tmpdir(), "tv-space-"));
  try {
    execFileSync(process.execPath, ["--disable-warning=ExperimentalWarning", "src/playground/build-space.ts", "--out", out], { stdio: "pipe" });
    assert.match(readFileSync(path.join(out, "index.html"), "utf8"), /<html data-backend="browser"/);
    const core = readFileSync(path.join(out, "lib/playground/core.js"), "utf8");
    assert.doesNotMatch(core, /from "[^.]/, "no package or node: imports");
    assert.doesNotMatch(core, /\.ts"/, "imports point at .js files");
    assert.match(readFileSync(path.join(out, "README.md"), "utf8"), /^---\n[\s\S]*sdk: static/);
  } finally {
    rmSync(out, { recursive: true, force: true });
  }
});
