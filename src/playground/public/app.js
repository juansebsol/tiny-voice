// tiny-voice playground (browser side). This page only records audio and draws.
// Every decision is made by the device engine (src/playground/core.ts): behind the local server
// (src/playground/server.ts) on the Mac, or inside this page in the Hugging Face Space
// (src/playground/browser.ts, when the page is marked <html data-backend="browser">).

const $ = (id) => document.getElementById(id);
const RECORD_SECONDS = 1.5;
// A laptop's microphones sit next to its keyboard and trackpad, so the click that starts a recording
// can be louder than your voice. The model scales each clip to its loudest moment, so a click in the
// recording makes the word itself look faint. Measured with synthetic speech: a click as loud as the
// word drops the right word's score from 0.95 to 0.86, and 3× as loud to 0.80, with "Not sure" on
// 6 of 16 words. So recording starts only once the click is over (the Core2's touch button is silent).
// 0.15 s covers the click plus the audio that arrives late in chunks; longer cut off fast talkers.
const SETTLE_SECONDS = 0.15;
const RING = 339.3; // circumference of the progress ring
const QUIZ_LENGTH = 20;

const state = {
  info: null,
  mic: null, // { ctx, stream, rate }
  capture: null, // { buf, n, skip, resolve }
  level: 0,
  busy: false,
  enrol: null, // { takes: (analysis|null)[], check }
  last: null, // last recording shown in the engine panels
  prevEmbedding: null,
  quiz: null, // { prompts, index, trials, active }
};

// ---------------------------------------------------------------------------------------------
// Engine: the local server, or the same engine inside this page (Hugging Face Space)

const IN_PAGE = document.documentElement.dataset.backend === "browser";
let inPage = null; // the in-page engine, started on first use

// On the Space, index.html loads engine.js (the engine in one file) before this file. It is not
// imported from here: a private Space refuses files that one script imports from another.
function startInPageEngine() {
  const engine = globalThis.tinyVoiceEngine;
  const started = engine ? engine.start() : Promise.reject(new Error("engine.js didn't load. Reload the page."));
  return started.catch((err) => {
    inPage = null; // try again on the next request
    throw err;
  });
}

async function api(path, options = {}) {
  if (IN_PAGE) {
    inPage ??= startInPageEngine();
    return (await inPage).request(path, options);
  }
  const res = await fetch(path, options);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
const postJson = (path, body) => api(path, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) });
const postAudio = (path, samples, rate) => api(`${path}?rate=${rate}`, { method: "POST", headers: { "content-type": "application/octet-stream" }, body: samples });

function toast(text) {
  const el = document.createElement("div");
  el.className = "toast";
  el.textContent = text;
  document.body.append(el);
  setTimeout(() => el.remove(), 3500);
}

// ---------------------------------------------------------------------------------------------
// Microphone

async function startMic() {
  try {
    // No echo cancellation, noise suppression or automatic gain: the Core2's microphone has none either.
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    });
    const ctx = new AudioContext();
    await ctx.audioWorklet.addModule("recorder-worklet.js");
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "recorder");
    const mute = ctx.createGain();
    mute.gain.value = 0; // keeps the graph running without playing anything
    source.connect(node);
    node.connect(mute);
    mute.connect(ctx.destination);
    node.port.onmessage = (e) => onAudio(e.data);
    state.mic = { ctx, stream, rate: ctx.sampleRate };
  } catch (err) {
    $("micNote").textContent = `This browser blocked the microphone (${err.message}). Open ${location.origin} in Chrome or Safari and allow the microphone.`;
    $("micNote").style.color = "var(--bad)";
    return;
  }
  $("micButton").textContent = "Microphone on";
  $("micButton").disabled = true;
  $("micButton").classList.remove("primary");
  $("listenButton").disabled = false;
  $("micNote").textContent = `Recording at ${state.mic.rate / 1000} kHz, converted to 16 kHz like the Core2. Audio is processed in memory and never saved.`;
  if (!state.info) return; // the engine hasn't started: its own message says why
  const words = state.info.words.length;
  if (!state.last) setVerdict("", words ? "Press Listen and say a word" : "Teach it a word first", words ? "One of the words you taught it: it knows no others. Or press Space. You have 1.5 seconds." : "It knows no words until you teach it some. Press “+ Teach a word” on the left.");
  renderEnrol();
}

function onAudio(chunk) {
  let peak = 0;
  for (let i = 0; i < chunk.length; i++) peak = Math.max(peak, Math.abs(chunk[i]));
  state.level = Math.max(peak, state.level * 0.8);
  const db = 20 * Math.log10(state.level + 1e-9);
  $("meterFill").style.width = `${Math.max(0, Math.min(100, ((db + 60) / 60) * 100))}%`;
  $("meterFill").style.background = state.level > 0.98 ? "var(--bad)" : "var(--good)";

  const c = state.capture;
  if (c) {
    // Drop the first SETTLE_SECONDS: they hold the click that started the recording (and, because
    // audio arrives in chunks, a little from just before it).
    let data = chunk;
    if (c.skip > 0) {
      const drop = Math.min(c.skip, data.length);
      c.skip -= drop;
      data = data.subarray(drop);
    }
    const take = Math.min(data.length, c.buf.length - c.n);
    c.buf.set(data.subarray(0, take), c.n);
    c.n += take;
    if (c.n >= c.buf.length) {
      state.capture = null;
      c.resolve(c.buf);
    }
  }
}

/** Records exactly 1.5 s, like a press of the Core2's button, starting once the click is over. */
async function record() {
  await state.mic.ctx.resume();
  const rate = state.mic.rate;
  const length = Math.round(rate * RECORD_SECONDS);
  const done = new Promise((resolve) => (state.capture = { buf: new Float32Array(length), n: 0, skip: Math.round(rate * SETTLE_SECONDS), resolve }));
  const ring = $("ringFg");
  const button = $("listenButton");
  $("listenLabel").textContent = "…";
  const tick = () => {
    if (!state.capture) return;
    // "Speak" appears only when samples are really being kept, so you never talk into the skipped part.
    if (state.capture.skip <= 0 && !button.classList.contains("recording")) {
      button.classList.add("recording");
      $("listenLabel").textContent = "Speak";
      if (state.enrol) $("takeButton").textContent = "Speak now…";
    }
    ring.style.strokeDashoffset = String(RING * (1 - state.capture.n / state.capture.buf.length));
    requestAnimationFrame(tick);
  };
  tick();
  const samples = await done;
  button.classList.remove("recording");
  ring.style.strokeDashoffset = String(RING);
  $("listenLabel").textContent = "…";
  return samples;
}

function idleButton() {
  $("listenLabel").textContent = "Listen";
}

// ---------------------------------------------------------------------------------------------
// Words and the decision rule

async function refreshInfo(info) {
  state.info = info ?? (await api("/api/info"));
  const m = state.info.model;
  $("modelChip").textContent = `${m.id} · int8 · ${(m.weightBytes / 1000).toFixed(1)} KB · ${m.embeddingDim}-number fingerprints`;
  $("storeNote").textContent = `Taught words are saved in ${state.info.storeFile}: names and fingerprints only, never audio.`;
  renderWords();
  renderRule();
}

function renderWords(hitId = null) {
  const list = $("wordList");
  list.replaceChildren();
  if (!state.info.words.length) {
    const li = document.createElement("p");
    li.className = "empty";
    li.textContent = "No words yet. Teach it one: try “Jabba-dabba”, then a couple of others.";
    list.append(li);
    return;
  }
  for (const w of state.info.words) {
    const li = document.createElement("li");
    if (w.id === hitId) li.classList.add("hit");
    const name = Object.assign(document.createElement("span"), { className: "name", textContent: w.name });
    const meta = Object.assign(document.createElement("span"), { className: "meta", textContent: `${w.id} · ${w.takes} takes` });
    const del = Object.assign(document.createElement("button"), { className: "del", textContent: "×", title: `Forget “${w.name}”` });
    del.addEventListener("click", async () => {
      if (!confirm(`Forget “${w.name}”?`)) return;
      await refreshInfo(await api(`/api/words/${encodeURIComponent(w.id)}`, { method: "DELETE" }));
      await rescore();
    });
    li.append(name, meta, del);
    list.append(li);
  }
}

function renderRule() {
  $("threshold").value = state.info.threshold;
  $("margin").value = state.info.margin;
  $("thresholdOut").textContent = Number(state.info.threshold).toFixed(3);
  $("marginOut").textContent = Number(state.info.margin).toFixed(3);
  $("resetRule").textContent = `Core2 defaults (${state.info.defaults.threshold.toFixed(3)} / ${state.info.defaults.margin.toFixed(2)})`;
  $("ruleNote").textContent = `threshold ${Number(state.info.threshold).toFixed(3)} · margin ${Number(state.info.margin).toFixed(3)}`;
}

let ruleTimer = 0;
function onRuleInput() {
  $("thresholdOut").textContent = Number($("threshold").value).toFixed(3);
  $("marginOut").textContent = Number($("margin").value).toFixed(3);
  clearTimeout(ruleTimer);
  ruleTimer = setTimeout(async () => {
    await refreshInfo(await postJson("/api/settings", { threshold: Number($("threshold").value), margin: Number($("margin").value) }));
    await rescore();
  }, 120);
}

/** Re-decides the last recording and the test's recordings with the current words and rule. */
async function rescore() {
  if (state.last?.embedding) {
    const m = await postJson("/api/match", { embedding: state.last.embedding });
    state.last.match = m;
    if (!state.enrol) renderMatch(m);
  }
  if (state.quiz?.trials.length) {
    const { results } = await postJson("/api/match", { embeddings: state.quiz.trials.map((t) => t.embedding) });
    results.forEach((m, i) => (state.quiz.trials[i].decision = m.decision));
    renderQuiz();
  }
}

// ---------------------------------------------------------------------------------------------
// Listening

async function listen() {
  if (!state.mic || state.busy) return;
  state.busy = true;
  try {
    const samples = await record();
    const r = await postAudio("/api/listen", samples, state.mic.rate);
    showAnalysis({ ...r, samples, rate: state.mic.rate });
    renderMatch(r.match);
    // A clipped word explains a miss better than the scores do.
    const problem = soundProblem(state.last);
    if (problem?.startsWith("cut off") && r.match.decision.status !== "recognized") $("verdictWhy").textContent += ` Also, the recording was ${problem.split(":")[0]}, so the model didn't hear the whole word.`;
    if (state.quiz?.active) quizRecord(r);
  } catch (err) {
    toast(err.message);
  } finally {
    state.busy = false;
    idleButton();
  }
}

function setVerdict(kind, main, why) {
  $("verdict").className = `verdict ${kind}`;
  $("verdictMain").textContent = main;
  $("verdictWhy").textContent = why;
}

const f2 = (x) => x.toFixed(2);

function renderMatch(m) {
  const d = m.decision;
  const sorted = [...m.scores].sort((a, b) => b.score - a.score);
  const second = sorted[1];
  if (d.reason === "empty-vocabulary") {
    setVerdict("unsure", "No words yet", "Teach it a word on the left first, then try again.");
  } else if (d.status === "recognized") {
    setVerdict("good", `✓ ${d.name}`, `Score ${f2(d.score)} is past the ${f2(m.threshold)} threshold${second ? ` and ${f2(d.margin)} ahead of “${second.name}”` : ""}.`);
  } else if (d.reason === "low-similarity") {
    const known = sorted.length <= 5 ? ` (${sorted.map((s) => `“${s.name}”`).join(", ")})` : "";
    setVerdict(
      "unsure",
      "Not sure",
      `Closest was “${d.name}” at ${f2(d.score)}, below the ${f2(m.threshold)} threshold. It only knows the ${sorted.length} word${sorted.length === 1 ? "" : "s"} you taught it${known}: any other word should get “Not sure”.`,
    );
  } else {
    setVerdict("unsure", "Not sure", `“${d.name}” (${f2(d.score)}) and “${second.name}” (${f2(second.score)}) are only ${f2(d.margin)} apart, less than the ${f2(m.margin)} margin, so it won't guess.`);
  }

  const box = $("scores");
  box.replaceChildren();
  if (!sorted.length) {
    box.innerHTML = '<p class="empty">Each word you\'ve taught gets a similarity score here.</p>';
  }
  sorted.forEach((s, i) => {
    const row = document.createElement("div");
    row.className = "score";
    if (i === 0) row.classList.add("best", d.status === "recognized" ? "good" : "unsure");
    const pct = (v) => `${Math.max(0, Math.min(1, v)) * 100}%`;
    row.innerHTML = `<span class="label"></span><span class="track"><span class="bar" style="width:${pct(s.score)}"></span><span class="thr" style="left:${pct(m.threshold)}"></span></span><span class="val">${s.score.toFixed(3)}</span>`;
    row.querySelector(".label").textContent = s.name;
    box.append(row);
  });
  $("ruleNote").textContent = `threshold ${m.threshold.toFixed(3)} · margin ${m.margin.toFixed(3)}`;
  renderWords(d.status === "recognized" ? d.id : null);
  if (state.last) state.last.matchMs = m.ms;
  renderTiming();
}

// ---------------------------------------------------------------------------------------------
// Drawing the engine's stages

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

function fitCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(canvas.clientWidth * dpr);
  const h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) [canvas.width, canvas.height] = [w, h];
  return { ctx: canvas.getContext("2d"), w, h, dpr };
}

function showAnalysis(a) {
  if (state.last?.embedding) state.prevEmbedding = state.last.embedding;
  state.last = a;
  drawWave();
  drawSpec($("spec"), a.features);
  drawEmbedding();
  const peakDb = 20 * Math.log10(a.peak + 1e-9);
  const problem = soundProblem(a);
  $("waveNote").textContent = problem ?? `peak ${peakDb.toFixed(0)} dB`;
  $("waveNote").style.color = problem ? "var(--warn)" : "";
  renderTiming();
}

/** Recording problems that make a word hard to recognise, or null. */
function soundProblem(a) {
  if (a.peak < 0.003) return "very quiet: move closer";
  if (a.peak > 0.98) return "clipping: a bit further away";
  // Already loud in the first 60 ms: you started before "Speak", so the start of the word is missing.
  // Still loud in the last 80 ms: the word ran past the end of the 1.5 s.
  const head = Math.round(a.rate * 0.06);
  const tail = Math.round(a.rate * 0.08);
  let peak = 0;
  let headPeak = 0;
  let tailPeak = 0;
  for (let i = 0; i < a.samples.length; i++) {
    const v = Math.abs(a.samples[i]);
    peak = Math.max(peak, v);
    if (i < head) headPeak = Math.max(headPeak, v);
    if (i >= a.samples.length - tail) tailPeak = Math.max(tailPeak, v);
  }
  if (headPeak > 0.3 * peak) return "cut off at the start: wait for “Speak”";
  if (tailPeak > 0.3 * peak) return "cut off at the end: start sooner";
  return null;
}

function renderTiming() {
  const a = state.last;
  if (!a?.ms) return;
  const parts = [`resample to 16 kHz ${a.resampleMs.toFixed(1)} ms`, `front end ${a.ms.frontend.toFixed(1)} ms`, `int8 encoder ${a.ms.encoder.toFixed(1)} ms`];
  if (a.matchMs !== undefined) parts.push(`match ${a.matchMs.toFixed(2)} ms`);
  $("timing").textContent = `On this computer, in JavaScript: ${parts.join(" · ")}. The Core2's own timing comes from its bench command.`;
}

function drawWave() {
  const a = state.last;
  if (!a?.samples) return;
  const { ctx, w, h } = fitCanvas($("wave"));
  ctx.clearRect(0, 0, w, h);
  const seconds = a.samples.length / a.rate;
  const x0 = (a.windowStart / 16000 / seconds) * w;
  const x1 = ((a.windowStart / 16000 + 1) / seconds) * w;
  ctx.fillStyle = css("--accent-soft");
  ctx.fillRect(x0, 0, x1 - x0, h);
  let peak = 1e-4;
  for (const v of a.samples) peak = Math.max(peak, Math.abs(v));
  const per = a.samples.length / w;
  for (let x = 0; x < w; x++) {
    let lo = 0;
    let hi = 0;
    const end = Math.min(a.samples.length, Math.floor((x + 1) * per));
    for (let i = Math.floor(x * per); i < end; i++) {
      lo = Math.min(lo, a.samples[i]);
      hi = Math.max(hi, a.samples[i]);
    }
    ctx.fillStyle = x >= x0 && x <= x1 ? css("--accent") : css("--ink-3");
    const top = h / 2 - (hi / peak) * (h / 2 - 4);
    const bottom = h / 2 - (lo / peak) * (h / 2 - 4);
    ctx.fillRect(x, top, 1, Math.max(1, bottom - top));
  }
}

// Perceptual colour map (magma-like): dark = quiet, bright = loud.
const STOPS = [[0, 0, 4], [40, 11, 84], [101, 21, 110], [159, 42, 99], [212, 72, 66], [245, 125, 21], [250, 193, 39], [252, 255, 164]];
function colour(t) {
  const x = Math.max(0, Math.min(1, t)) * (STOPS.length - 1);
  const i = Math.min(STOPS.length - 2, Math.floor(x));
  const f = x - i;
  return STOPS[i].map((c, k) => Math.round(c + (STOPS[i + 1][k] - c) * f));
}

function drawSpec(canvas, features) {
  canvas.width = 49;
  canvas.height = 40;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(49, 40);
  let max = 0;
  for (const v of features) max = Math.max(max, v);
  for (let t = 0; t < 49; t++) {
    for (let m = 0; m < 40; m++) {
      const v = features[t * 40 + m];
      const [r, g, b] = colour(1 - (max - v) / 140); // 70 dB range (codes are 0.5 dB)
      const p = ((39 - m) * 49 + t) * 4; // low pitches at the bottom
      img.data.set([r, g, b, 255], p);
    }
  }
  ctx.putImageData(img, 0, 0);
}

function drawEmbedding() {
  const e = state.last?.embedding;
  if (!e) return;
  const { ctx, w, h, dpr } = fitCanvas($("emb"));
  ctx.clearRect(0, 0, w, h);
  const n = e.length;
  const slot = w / n;
  const scale = (h / 2 - 4) / 0.45;
  ctx.fillStyle = css("--line");
  ctx.fillRect(0, h / 2, w, dpr);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-0.45, Math.min(0.45, e[i]));
    ctx.fillStyle = v >= 0 ? css("--accent") : css("--warn");
    const bh = v * scale;
    ctx.fillRect(i * slot + slot * 0.15, h / 2 - Math.max(bh, 0), slot * 0.7, Math.abs(bh));
  }
  if (state.prevEmbedding) {
    ctx.fillStyle = css("--ink");
    for (let i = 0; i < n; i++) {
      const v = Math.max(-0.45, Math.min(0.45, state.prevEmbedding[i]));
      ctx.fillRect(i * slot + slot * 0.1, h / 2 - v * scale - dpr, slot * 0.8, 2 * dpr);
    }
    let cos = 0;
    for (let i = 0; i < n; i++) cos += e[i] * state.prevEmbedding[i];
    $("embNote").textContent = `dark ticks = previous recording · similarity ${cos.toFixed(2)}`;
  } else {
    $("embNote").textContent = "64 numbers";
  }
}

// ---------------------------------------------------------------------------------------------
// Teaching a word

function openEnrol() {
  if (state.quiz?.active) stopQuiz();
  state.enrol = { takes: Array(state.info.rules.enrolTakes).fill(null), check: null };
  $("enrolCard").hidden = false;
  $("wordName").value = "";
  $("wordName").focus();
  renderEnrol();
}

function closeEnrol() {
  state.enrol = null;
  $("enrolCard").hidden = true;
}

const nextTake = () => state.enrol.takes.findIndex((t) => t === null);

async function recordTake(i) {
  if (!state.mic) return toast("Turn on the microphone first.");
  if (state.busy) return;
  state.busy = true;
  $("takeButton").disabled = true;
  $("takeButton").textContent = "…";
  try {
    const samples = await record();
    const r = await postAudio("/api/analyze", samples, state.mic.rate);
    state.enrol.takes[i] = r;
    showAnalysis({ ...r, samples, rate: state.mic.rate });
    $("scores").innerHTML = '<p class="empty">Enrolment takes aren\'t compared with anything: averaged together, they become the new word\'s fingerprint.</p>';
    const done = state.enrol.takes.filter(Boolean).length;
    setVerdict("", `Take ${i + 1} recorded`, done < state.enrol.takes.length ? `${state.enrol.takes.length - done} to go. The panels below show this take.` : "All takes recorded. Check them on the left.");
    await checkEnrol();
  } catch (err) {
    toast(err.message);
  } finally {
    state.busy = false;
    idleButton();
    renderEnrol();
  }
}

async function checkEnrol() {
  const slots = state.enrol.takes.flatMap((t, i) => (t ? [i] : []));
  if (slots.length < 2) {
    state.enrol.check = null;
    return;
  }
  const c = await postJson("/api/enroll/check", { embeddings: slots.map((i) => state.enrol.takes[i].embedding) });
  const consistency = Array(state.enrol.takes.length).fill(null);
  slots.forEach((slot, k) => (consistency[slot] = c.consistency[k]));
  state.enrol.check = { ...c, consistency, weak: c.weakTakes.map((k) => slots[k]) };
}

function renderEnrol() {
  const e = state.enrol;
  if (!e) return;
  const min = state.info.rules.minTakeConsistency;
  const box = $("takes");
  box.replaceChildren();
  const next = nextTake();
  e.takes.forEach((t, i) => {
    const tile = document.createElement("div");
    tile.className = "take";
    if (!t) {
      if (i === next) tile.classList.add("next");
      tile.textContent = `Take ${i + 1}`;
    } else {
      const c = e.check?.consistency[i];
      tile.classList.add(c !== null && c !== undefined && c < min ? "weak" : "done");
      const canvas = document.createElement("canvas");
      drawSpec(canvas, t.features);
      const label = document.createElement("span");
      label.textContent = c === null || c === undefined ? `Take ${i + 1}` : `fits ${c.toFixed(2)}`;
      label.title = "Similarity of this take to the average of the others";
      const redo = Object.assign(document.createElement("button"), { textContent: "redo" });
      redo.addEventListener("click", () => recordTake(i));
      tile.append(canvas, label, redo);
    }
    box.append(tile);
  });

  const status = $("enrolStatus");
  const done = e.takes.filter(Boolean).length;
  status.className = "enrol-status";
  if (e.check?.weak.length) {
    const i = e.check.weak[0];
    status.classList.add("bad");
    status.textContent = `Take ${i + 1} doesn't sound like the others (${e.check.consistency[i].toFixed(2)}, needs ${min}). Redo it, like the Core2 would ask.`;
  } else if (done === e.takes.length && e.check?.confusable) {
    status.classList.add("warn");
    status.textContent = `Careful: this sounds a lot like “${e.check.closest.name}” (similarity ${e.check.closest.similarity.toFixed(2)}). It may mix them up or answer “Not sure”. A more distinct name works better.`;
  } else if (done === e.takes.length) {
    status.classList.add("good");
    status.textContent = `All ${done} takes agree.${e.check?.closest ? ` Closest existing word: “${e.check.closest.name}” (${e.check.closest.similarity.toFixed(2)}), different enough.` : ""} Name it and save.`;
  } else {
    status.textContent = done ? "Each tile shows a take's spectrogram; “fits” is how similar it is to the others." : "";
  }

  $("takeButton").disabled = next < 0 || !state.mic || state.busy;
  $("takeButton").innerHTML = next < 0 ? "All takes recorded" : `Record take ${next + 1} of ${e.takes.length} <kbd>Space</kbd>`;
  $("saveWord").disabled = next >= 0 || !!e.check?.weak.length || !$("wordName").value.trim();
}

async function saveWord() {
  const name = $("wordName").value.trim();
  const info = await postJson("/api/words", { name, embeddings: state.enrol.takes.map((t) => t.embedding) });
  closeEnrol();
  await refreshInfo(info);
  await rescore();
  setVerdict("", `Learned “${name}”`, "Press Listen (or Space) and say it. Try a word you didn't teach it too.");
}

// ---------------------------------------------------------------------------------------------
// Test yourself

const UNKNOWN_EXAMPLES = ["banana", "window", "hello", "seven", "pizza", "garden", "Tuesday", "monkey"];

function startQuiz() {
  const words = state.info.words;
  if (!words.length) return toast("Teach it at least one word first (two or three is better).");
  if (!state.mic) return toast("Turn on the microphone first.");
  closeEnrol();
  const unknownCount = Math.round(QUIZ_LENGTH / 4);
  const prompts = [];
  for (let i = 0; prompts.length < QUIZ_LENGTH - unknownCount; i++) prompts.push({ id: words[i % words.length].id, name: words[i % words.length].name });
  for (let i = 0; i < unknownCount; i++) prompts.push({ id: null, name: UNKNOWN_EXAMPLES[Math.floor(Math.random() * UNKNOWN_EXAMPLES.length)] });
  for (let i = prompts.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [prompts[i], prompts[j]] = [prompts[j], prompts[i]];
  }
  state.quiz = { prompts, index: 0, trials: [], active: true };
  $("quiz").hidden = false;
  $("quizIntro").hidden = true;
  renderQuiz();
}

function stopQuiz() {
  if (state.quiz) state.quiz.active = false;
  renderQuiz();
}

function quizRecord(r) {
  const q = state.quiz;
  const p = q.prompts[q.index];
  q.trials.push({ expectedId: p.id, expectedName: p.name, embedding: r.embedding, decision: r.match.decision });
  q.index++;
  if (q.index >= q.prompts.length) q.active = false;
  renderQuiz();
}

function outcome(t) {
  const d = t.decision;
  if (t.expectedId === null) return d.status === "recognized" ? { cls: "no", text: `said “${t.expectedName}” (not taught) → wrongly heard ${d.name} (${f2(d.score)})` } : { cls: "ok", text: `said “${t.expectedName}” (not taught) → Not sure ✓` };
  if (d.status !== "recognized") return { cls: "unsure", text: `said ${t.expectedName} → Not sure (best ${d.name ?? "-"} ${f2(d.score)})` };
  if (d.id === t.expectedId) return { cls: "ok", text: `said ${t.expectedName} → ${d.name} ✓ (${f2(d.score)})` };
  return { cls: "no", text: `said ${t.expectedName} → heard ${d.name} ✗ (${f2(d.score)})` };
}

function renderQuiz() {
  const q = state.quiz;
  $("quizButton").textContent = q?.active ? "Stop test" : q ? "Start again" : `Start a ${QUIZ_LENGTH}-prompt test`;
  if (!q) return;
  const prompt = $("quizPrompt");
  if (q.active) {
    const p = q.prompts[q.index];
    prompt.innerHTML = p.id === null ? `Say a word you have <u>not</u> taught it<small></small>` : `Say: <span></span><small></small>`;
    if (p.id === null) prompt.querySelector("small").textContent = `e.g. “${p.name}” · prompt ${q.index + 1} of ${q.prompts.length} · press Space`;
    else {
      prompt.querySelector("span").textContent = p.name;
      prompt.querySelector("small").textContent = `prompt ${q.index + 1} of ${q.prompts.length} · press Space or Listen`;
    }
  } else {
    prompt.innerHTML = `Test finished<small>Move the sliders: the score below is recomputed for every recording.</small>`;
  }

  const known = q.trials.filter((t) => t.expectedId !== null && state.info.words.some((w) => w.id === t.expectedId));
  const unknown = q.trials.filter((t) => t.expectedId === null);
  const correct = known.filter((t) => t.decision.status === "recognized" && t.decision.id === t.expectedId).length;
  const wrong = known.filter((t) => t.decision.status === "recognized" && t.decision.id !== t.expectedId).length;
  const unsure = known.length - correct - wrong;
  const rejected = unknown.filter((t) => t.decision.status !== "recognized").length;
  const pct = (a, b) => (b ? `${Math.round((100 * a) / b)}%` : "–");
  $("quizTally").innerHTML = `
    <div><b>${pct(correct, known.length)}</b>recognised correctly (${correct}/${known.length})</div>
    <div><b>${wrong}</b>wrong word</div>
    <div><b>${unsure}</b>“Not sure” on a taught word</div>
    <div><b>${rejected}/${unknown.length}</b>untaught words refused</div>`;
  const list = $("quizTrials");
  list.replaceChildren();
  [...q.trials].reverse().forEach((t) => {
    const o = outcome(t);
    const li = Object.assign(document.createElement("li"), { className: o.cls, textContent: o.text });
    list.append(li);
  });
}

// ---------------------------------------------------------------------------------------------
// Wiring

$("micButton").addEventListener("click", startMic);
$("listenButton").addEventListener("click", listen);
$("newWordButton").addEventListener("click", openEnrol);
$("cancelEnrol").addEventListener("click", closeEnrol);
$("takeButton").addEventListener("click", () => {
  const i = nextTake();
  if (i >= 0) recordTake(i);
});
$("saveWord").addEventListener("click", () => saveWord().catch((err) => toast(err.message)));
$("wordName").addEventListener("input", renderEnrol);
$("threshold").addEventListener("input", onRuleInput);
$("margin").addEventListener("input", onRuleInput);
$("resetRule").addEventListener("click", async () => {
  await refreshInfo(await postJson("/api/settings", { reset: true }));
  await rescore();
});
$("quizButton").addEventListener("click", () => (state.quiz?.active ? stopQuiz() : startQuiz()));

// Space records everywhere except while typing (a focused button must not also react to it).
// It starts when you let go of the key, so neither the press nor the release is recorded.
const typing = () => document.activeElement?.tagName === "INPUT" && document.activeElement.type !== "range";
window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && !typing()) e.preventDefault();
});
window.addEventListener("keyup", (e) => {
  if (e.code !== "Space" || typing()) return;
  e.preventDefault();
  if (state.enrol && nextTake() >= 0) recordTake(nextTake());
  else listen();
});
window.addEventListener("resize", () => {
  drawWave();
  drawEmbedding();
});

refreshInfo().catch((err) => {
  $("modelChip").textContent = IN_PAGE ? "engine didn't start: reload the page" : "no server: run npm run playground";
  toast(IN_PAGE ? `Can't start the engine: ${err.message}` : `Can't reach the playground server: ${err.message}`);
});
