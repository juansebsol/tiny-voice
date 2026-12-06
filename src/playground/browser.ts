/**
 * The playground engine running inside the web page, for the Hugging Face
 * Space. A static Space has no server, so the page does everything itself.
 * npm run space:build packs this module and everything it imports into
 * engine.js, which defines globalThis.tinyVoiceEngine = { start }; app.js uses
 * it instead of the local server when the page is marked
 * <html data-backend="browser">.
 *
 * It is the same core.ts the local server runs: the same int8 model, the
 * Core2's recording pipeline and the decision rule, so a recording gets the
 * same fingerprint in both places.
 *
 * Privacy: recordings stay in this page's memory and are dropped after each
 * analysis. Taught words (names and 64 numbers each) are kept in this
 * browser's localStorage, or only in memory if the browser blocks storage.
 */
import { parseDeviceModel } from "../device/model-json.ts";
import { createPlayground, type Vocabulary, type VocabularyStore } from "./core.ts";

const KEY = "tiny-voice-vocabulary";

interface KeyValueStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

function browserStore(): VocabularyStore {
  let storage: KeyValueStorage | null = null;
  try {
    storage = (globalThis as { localStorage?: KeyValueStorage }).localStorage ?? null;
    storage?.getItem(KEY); // throws when the browser blocks storage (some private modes, embedded pages)
  } catch {
    storage = null;
  }
  let memory: Vocabulary | null = null;
  return {
    label: storage ? "this browser's storage" : "this page's memory only (this browser blocks storage, so they're forgotten when you leave)",
    load: () => {
      const text = storage?.getItem(KEY);
      return text ? (JSON.parse(text) as Vocabulary) : memory;
    },
    save: (v) => {
      memory = v;
      storage?.setItem(KEY, JSON.stringify(v));
    },
  };
}

/** Loads the model and returns a stand-in for the local server, answering the same requests. */
export async function start(modelUrl = "model.json") {
  const res = await fetch(modelUrl);
  if (!res.ok) throw new Error(`can't load ${modelUrl} (HTTP ${res.status})`);
  const { model, info } = parseDeviceModel(await res.json(), modelUrl);
  const playground = createPlayground(model, info, browserStore(), {
    onStaleVocabulary: (old) => console.warn(`tiny-voice: the saved words were taught with ${old.modelId}; starting with no words.`),
  });
  return {
    /** Takes the same (path, options) app.js gives fetch() for the local server. */
    request(path: string, options: { method?: string; body?: unknown } = {}) {
      const b = options.body;
      const body = typeof b === "string" ? b : ArrayBuffer.isView(b) ? new Uint8Array(b.buffer, b.byteOffset, b.byteLength) : undefined;
      return playground.request(options.method ?? "GET", path, body);
    },
  };
}
