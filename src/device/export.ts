/**
 * Export a trained encoder for the ESP32.
 *
 *   npm run device:export                     (run ge2e-64, checkpoint best)
 *   npm run device:export -- --run ge2e-64
 *
 * 1. Fold batch norm into the weights, calibrate int8 activation ranges on MSWC
 *    *dev* clips, and build the integer model (src/device/engine.ts).
 * 2. Measure the exact device arithmetic against the float model on held-out
 *    test episodes. The device must not be worse than the simulation promised.
 * 3. Calibrate the default threshold and margin for the device on SAME-SPEAKER
 *    dev data (Phase 1 showed a global threshold doesn't transfer, §7.6).
 * 4. Write C++ sources for firmware/lib/tiny_voice/src/:
 *      tv_model_data.cpp      int8 weights, biases, multipliers, zero points
 *      tv_frontend_tables.cpp Hann window, Mel filters, FFT twiddles
 *    and golden test vectors for the host test, firmware/test/golden_data.h
 *    (audio → expected features; features → expected embedding, bit for bit).
 * 5. Write models/encoder/<run>/device/report.{json,md}, and model.json: the same
 *    int8 model for tools on the Mac (src/device/model-file.ts, npm run playground).
 */
import { mkdirSync, writeFileSync } from "node:fs";
import path from "node:path";
import { loadClips, type Clips } from "../corpus/store.ts";
import { FEATURE_SIZE, FEATURE_SPEC, FRAMES, HANN, MEL_BINS, MEL_FILTERS, logMelU8, normalizeForModel, u8ToDb } from "../features/logmel.ts";
import { applyRule, calibrateThreshold, embeddingScorer, runEpisodes, summarize } from "../fewshot/metrics.ts";
import { clipsUsed, devTasks, testTasks } from "../fewshot/suite.ts";
import { Rng, seedFrom } from "../random.ts";
import { loadCheckpoint } from "../encoder/checkpoint.ts";
import { parseEncoderArgs } from "../encoder/cli.ts";
import { embedClips } from "../encoder/embed-clips.ts";
import { initTf } from "../encoder/gpu.ts";
import { calibrate, foldBatchNorm } from "../encoder/quantize.ts";
import { buildDeviceModel, deviceFootprint, runDeviceModel, type DeviceModel } from "./engine.ts";
import { deviceModelPath, saveDeviceModel } from "./model-file.ts";

const { values, config } = parseEncoderArgs({ checkpoint: { type: "string" } });
const runName = (values.run as string | undefined) ?? "ge2e-64";
const checkpointName = (values.checkpoint as string | undefined) ?? "best";
const runDir = path.join("models", "encoder", runName);
const LIB_DIR = path.join("firmware", "lib", "tiny_voice", "src");
const TEST_DIR = path.join("firmware", "test");

await initTf();
const { params, manifest } = loadCheckpoint(path.join(runDir, "checkpoints", checkpointName));
const mswc = loadClips("mswc-en");
const sc = loadClips("speech-commands");
const dim = manifest.model.embeddingDim;

// 1. Integer model -------------------------------------------------------------------
const folded = await foldBatchNorm(params);
const calibrationRows: number[] = [];
for (let i = 0; i < mswc.count && calibrationRows.length < 2048; i++) if (mswc.index.split[i] === 1) calibrationRows.push(i);
const batches: Float32Array[] = [];
for (let s = 0; s < calibrationRows.length; s += 256) {
  const chunk = calibrationRows.slice(s, s + 256);
  const b = new Float32Array(chunk.length * FEATURE_SIZE);
  chunk.forEach((r, i) => normalizeForModel(u8ToDb(mswc.features(r)), b, i * FEATURE_SIZE));
  batches.push(b);
}
const ranges = await calibrate(folded, batches);
const model = buildDeviceModel(folded, ranges);
const footprint = deviceFootprint(model);
console.log(`Device model: ${model.layers.length} int8 layers + float head; weights ${footprint.weightBytes.toLocaleString()} B, activation buffers 2 × ${footprint.largestActivation.toLocaleString()} B`);

function deviceEmbeddings(store: Clips, rows: number[]): Float32Array {
  const out = new Float32Array(store.count * dim);
  const started = Date.now();
  rows.forEach((r, i) => {
    out.set(runDeviceModel(model, store.features(r)), r * dim);
    if (i > 0 && i % 5000 === 0) console.log(`    ${i}/${rows.length} clips (${((Date.now() - started) / i).toFixed(1)} ms/clip in JS)`);
  });
  return out;
}

// 2. Accuracy: exact device arithmetic vs float ----------------------------------------
const testList = testTasks({ sc, mswc }, config, { shots: [5], episodes: 150 }).filter((t) =>
  ["SC · same-speaker 5-shot", "SC · cross-speaker 10-way 5-shot", "MSWC test · multi-spk 10-way 5-shot"].includes(t.name),
);
const testRows = { sc: clipsUsed(testList, "sc"), mswc: clipsUsed(testList, "mswc") };
console.log(`Accuracy check on ${testRows.sc.length + testRows.mswc.length} test clips (exact device engine runs in JS; this takes a few minutes)...`);
const floatEmb = { sc: await embedClips(params, sc, testRows.sc), mswc: await embedClips(params, mswc, testRows.mswc) };
const devEmb = { sc: deviceEmbeddings(sc, testRows.sc), mswc: deviceEmbeddings(mswc, testRows.mswc) };
let cosSum = 0;
let cosMin = 1;
let cosCount = 0;
for (const s of ["sc", "mswc"] as const) {
  for (const r of testRows[s]) {
    let c = 0;
    for (let d = 0; d < dim; d++) c += floatEmb[s][r * dim + d] * devEmb[s][r * dim + d];
    cosSum += c;
    cosMin = Math.min(cosMin, c);
    cosCount++;
  }
}
const accuracy = testList.map((t) => {
  const store = t.store as "sc" | "mswc";
  const fl = runEpisodes(t.episodes, embeddingScorer(floatEmb[store], dim));
  const dv = runEpisodes(t.episodes, embeddingScorer(devEmb[store], dim));
  return { task: t.name, float: summarize(t.episodes.length, fl.known, fl.unknown, [0.05]), device: summarize(t.episodes.length, dv.known, dv.unknown, [0.05]) };
});
for (const a of accuracy) {
  console.log(`  ${a.task.padEnd(36)} float ${(100 * a.float.points[0].correctAccept).toFixed(1)}% → device int8 ${(100 * a.device.points[0].correctAccept).toFixed(1)}% accept @5% FAR (closed-set ${(100 * a.float.closedSetAccuracy).toFixed(1)}% → ${(100 * a.device.closedSetAccuracy).toFixed(1)}%)`);
}
console.log(`  embedding cosine float vs device: mean ${(cosSum / cosCount).toFixed(4)}, min ${cosMin.toFixed(4)} over ${cosCount} clips`);

// 3. Default threshold and margin, calibrated on same-speaker DEV data -------------------
const sameSpeakerDev = devTasks({ sc, mswc }, config).filter((t) => t.name.startsWith("SC dev spk · same-spk"));
const devRows = clipsUsed(sameSpeakerDev, "sc");
const devEmbSc = deviceEmbeddings(sc, devRows);
const devTrials = sameSpeakerDev.flatMap((t) => [runEpisodes(t.episodes, embeddingScorer(devEmbSc, dim))]);
const devKnown = devTrials.flatMap((t) => t.known);
const devUnknown = devTrials.flatMap((t) => t.unknown);
const DEFAULT_MARGIN = 0.06;
const defaultThreshold = calibrateThreshold(devUnknown, 0.05, DEFAULT_MARGIN);
const devAtDefault = applyRule(devKnown, devUnknown, defaultThreshold, DEFAULT_MARGIN);
// …and how it transfers to the same-speaker TEST task.
const sameTest = testList.find((t) => t.name === "SC · same-speaker 5-shot")!;
const sameTestTrials = runEpisodes(sameTest.episodes, embeddingScorer(devEmb.sc, dim));
const testAtDefault = applyRule(sameTestTrials.known, sameTestTrials.unknown, defaultThreshold, DEFAULT_MARGIN);
console.log(`Default device rule: threshold ${defaultThreshold.toFixed(3)}, margin ${DEFAULT_MARGIN} (calibrated for 5% FAR on same-speaker dev)`);
console.log(`  same-speaker test, 5-shot: FAR ${(100 * testAtDefault.far).toFixed(1)}%, accept ${(100 * testAtDefault.correctAccept).toFixed(1)}%, wrong ${(100 * testAtDefault.substitution).toFixed(1)}%`);

// 4. C++ sources --------------------------------------------------------------------------
mkdirSync(LIB_DIR, { recursive: true });
mkdirSync(TEST_DIR, { recursive: true });
const fl = (x: number) => {
  const v = Math.fround(x);
  if (!Number.isFinite(v)) throw new Error(`non-finite float ${x}`);
  return `${v.toPrecision(9)}f`; // 9 significant digits round-trip every float32
};
const list = (values: ArrayLike<number>, fmt: (v: number) => string, perLine = 24) => {
  const items = Array.from(values, fmt);
  const lines: string[] = [];
  for (let i = 0; i < items.length; i += perLine) lines.push(`  ${items.slice(i, i + perLine).join(", ")},`);
  return lines.join("\n");
};
const int = (v: number) => String(v);
const header = (what: string) =>
  `// GENERATED by \`npm run device:export\` (src/device/export.ts) — do not edit by hand.\n// ${what}\n// Encoder run: ${runName}, checkpoint "${checkpointName}" (step ${manifest.step}), features ${FEATURE_SPEC.version}.\n`;

function modelSource(m: DeviceModel): string {
  const parts: string[] = [header("int8 encoder weights and quantisation parameters."), '#include "tv_model_data.h"', "", "namespace tv {", ""];
  m.layers.forEach((l, i) => {
    parts.push(`// ${l.name}: ${l.kind} ${l.kernelH}x${l.kernelW}/${l.strideH} ${l.inH}x${l.inW}x${l.inC} -> ${l.outH}x${l.outW}x${l.outC}`);
    parts.push(`static const int8_t L${i}_W[${l.weights.length}] = {\n${list(l.weights, int, 32)}\n};`);
    parts.push(`static const int32_t L${i}_B[${l.biasQ.length}] = {\n${list(l.biasQ, int, 16)}\n};`);
    parts.push(`static const float L${i}_M[${l.multiplier.length}] = {\n${list(l.multiplier, fl, 8)}\n};`, "");
  });
  const kindName = { conv: "kConv", depthwise: "kDepthwise", pointwise: "kPointwise" };
  parts.push(`const ConvLayer kLayers[kLayerCount] = {`);
  m.layers.forEach((l, i) => {
    parts.push(
      `  {LayerKind::${kindName[l.kind]}, ${l.inH}, ${l.inW}, ${l.inC}, ${l.outH}, ${l.outW}, ${l.outC}, ${l.kernelH}, ${l.kernelW}, ${l.strideH}, ${l.strideW}, ${l.padTop}, ${l.padLeft}, L${i}_W, L${i}_B, L${i}_M, ${l.input.zeroPoint}, ${l.output.zeroPoint}},`,
    );
  });
  parts.push("};", "");
  parts.push(`const float kInputScale = ${fl(m.input.scale)};`, `const int32_t kInputZeroPoint = ${m.input.zeroPoint};`, `const float kPoolScale = ${fl(m.poolScale)};`, "");
  parts.push(`const int8_t kHeadWeights[kPooledChannels * kEmbeddingDim] = {\n${list(m.head.weights, int, 32)}\n};`);
  parts.push(`const float kHeadScales[kEmbeddingDim] = {\n${list(m.head.scales, fl, 8)}\n};`);
  parts.push(`const float kHeadBias[kEmbeddingDim] = {\n${list(m.head.bias, fl, 8)}\n};`, "");
  parts.push(`const float kDefaultThreshold = ${fl(defaultThreshold)};`, `const float kDefaultMargin = ${fl(DEFAULT_MARGIN)};`, "");
  parts.push("}  // namespace tv", "");
  return parts.join("\n");
}

const last = model.layers[model.layers.length - 1];
writeFileSync(
  path.join(LIB_DIR, "tv_model_data.h"),
  [
    header("Declarations for tv_model_data.cpp."),
    "#pragma once",
    "#include <stdint.h>",
    "",
    "namespace tv {",
    "",
    "enum class LayerKind : uint8_t { kConv, kDepthwise, kPointwise };",
    "",
    "struct ConvLayer {",
    "  LayerKind kind;",
    "  uint16_t inH, inW, inC, outH, outW, outC;",
    "  uint8_t kernelH, kernelW, strideH, strideW, padTop, padLeft;",
    "  const int8_t* weights;      // conv [kh][kw][cin][cout], depthwise [kh][kw][c], pointwise [cin][cout]",
    "  const int32_t* bias;        // int32, already in accumulator units",
    "  const float* multiplier;    // per output channel: sIn * sW[c] / sOut",
    "  int32_t inZeroPoint, outZeroPoint;",
    "};",
    "",
    `constexpr int kLayerCount = ${model.layers.length};`,
    `constexpr int kPooledChannels = ${last.outC};`,
    `constexpr int kPooledPositions = ${last.outH * last.outW};`,
    `constexpr int kEmbeddingDim = ${model.head.outC};`,
    `constexpr int kLargestActivation = ${footprint.largestActivation};  // bytes, int8`,
    `constexpr int kModelWeightBytes = ${footprint.weightBytes};`,
    `constexpr const char* kModelName = "${runName}@${manifest.step}";`,
    "",
    "extern const ConvLayer kLayers[kLayerCount];",
    "extern const float kInputScale;",
    "extern const int32_t kInputZeroPoint;",
    "extern const float kPoolScale;",
    "extern const int8_t kHeadWeights[kPooledChannels * kEmbeddingDim];",
    "extern const float kHeadScales[kEmbeddingDim];",
    "extern const float kHeadBias[kEmbeddingDim];",
    "extern const float kDefaultThreshold;  // calibrated for 5% false accepts on same-speaker dev data",
    "extern const float kDefaultMargin;",
    "",
    "}  // namespace tv",
    "",
  ].join("\n"),
);
writeFileSync(path.join(LIB_DIR, "tv_model_data.cpp"), modelSource(model));

// Front-end tables: identical constants on both sides.
const twiddleCos = Float32Array.from({ length: FEATURE_SPEC.fftSize / 2 }, (_, k) => Math.cos((-2 * Math.PI * k) / FEATURE_SPEC.fftSize));
const twiddleSin = Float32Array.from({ length: FEATURE_SPEC.fftSize / 2 }, (_, k) => Math.sin((-2 * Math.PI * k) / FEATURE_SPEC.fftSize));
let hannSum = 0;
for (const v of HANN) hannSum += v;
const melStart = MEL_FILTERS.map((m) => m.start);
const melLength = MEL_FILTERS.map((m) => m.weights.length);
const melWeights = MEL_FILTERS.flatMap((m) => Array.from(m.weights));
writeFileSync(
  path.join(LIB_DIR, "tv_frontend_tables.cpp"),
  [
    header("Front-end constants (src/features/logmel.ts, rounded to float32)."),
    '#include "tv_frontend.h"',
    "",
    "namespace tv {",
    "",
    `const float kHann[kFrameLength] = {\n${list(HANN, fl, 8)}\n};`,
    `const float kPowerScale = ${fl(4 / (hannSum * hannSum))};`,
    `const float kTwiddleCos[kFftSize / 2] = {\n${list(twiddleCos, fl, 8)}\n};`,
    `const float kTwiddleSin[kFftSize / 2] = {\n${list(twiddleSin, fl, 8)}\n};`,
    `const uint16_t kMelStart[kMelBins] = {\n${list(melStart, int)}\n};`,
    `const uint16_t kMelLength[kMelBins] = {\n${list(melLength, int)}\n};`,
    `const float kMelWeights[${melWeights.length}] = {\n${list(melWeights, fl, 8)}\n};`,
    "",
    "}  // namespace tv",
    "",
  ].join("\n"),
);

// Golden vectors -------------------------------------------------------------------------
const rng = new Rng(seedFrom(config.seed, "golden"));
const SR = FEATURE_SPEC.sampleRate;
const toInt16 = (x: Float32Array) => Int16Array.from(x, (v) => Math.max(-32768, Math.min(32767, Math.round(v * 32767))));
const signals: { name: string; audio: Int16Array }[] = [
  { name: "chirp 100 Hz to 7 kHz", audio: toInt16(Float32Array.from({ length: SR }, (_, i) => 0.5 * Math.sin(2 * Math.PI * (100 * (i / SR) + ((7000 - 100) / 2) * (i / SR) ** 2)))) },
  { name: "two tones, quiet", audio: toInt16(Float32Array.from({ length: SR }, (_, i) => 0.02 * Math.sin((2 * Math.PI * 440 * i) / SR) + 0.01 * Math.sin((2 * Math.PI * 3100 * i) / SR))) },
  { name: "white noise burst", audio: toInt16(Float32Array.from({ length: SR }, (_, i) => (i > 4000 && i < 11000 ? 0.3 : 0.003) * rng.gaussian())) },
  { name: "near-silence with a click", audio: toInt16(Float32Array.from({ length: SR }, (_, i) => (i === 8000 ? 0.9 : 0.0005 * rng.gaussian()))) },
];
const frontendCases = signals.map((s) => ({ ...s, expected: logMelU8(Float32Array.from(s.audio, (v) => v / 32768)) }));

const encoderRows: { store: Clips; row: number; label: string }[] = [];
for (let k = 0; k < 12; k++) {
  const r = rng.int(0, sc.count - 1);
  encoderRows.push({ store: sc, row: r, label: `speech-commands "${sc.index.words[sc.index.word[r]]}"` });
}
for (let k = 0; k < 4; k++) {
  const r = rng.int(0, mswc.count - 1);
  encoderRows.push({ store: mswc, row: r, label: `mswc "${mswc.index.words[mswc.index.word[r]]}"` });
}
const encoderCases = encoderRows.map(({ store, row, label }) => {
  const features = store.features(row);
  return { label, features, expected: runDeviceModel(model, features) };
});
// The front end's own output also goes through the encoder, so the test can check the whole chain.
const chainExpected = frontendCases.map((c) => runDeviceModel(model, c.expected));
const bits = (x: Float32Array) => Array.from(new Uint32Array(x.buffer.slice(x.byteOffset, x.byteOffset + x.byteLength)), (u) => `0x${u.toString(16).padStart(8, "0")}u`);
writeFileSync(
  path.join(TEST_DIR, "golden_data.h"),
  [
    header("Golden vectors for test/host_test.cpp: TypeScript reference outputs."),
    "#pragma once",
    "#include <stdint.h>",
    "",
    `constexpr int kGoldenAudioSamples = ${SR};`,
    `constexpr int kGoldenFrontendCases = ${frontendCases.length};`,
    `constexpr int kGoldenEncoderCases = ${encoderCases.length};`,
    `constexpr int kGoldenFeatureSize = ${FEATURE_SIZE};`,
    `constexpr int kGoldenEmbeddingDim = ${dim};`,
    "",
    `static const char* const kFrontendNames[kGoldenFrontendCases] = {${frontendCases.map((c) => JSON.stringify(c.name)).join(", ")}};`,
    `static const int16_t kFrontendAudio[kGoldenFrontendCases][kGoldenAudioSamples] = {\n${frontendCases.map((c) => `  {\n${list(c.audio, int, 32)}\n  },`).join("\n")}\n};`,
    `static const uint8_t kFrontendExpected[kGoldenFrontendCases][kGoldenFeatureSize] = {\n${frontendCases.map((c) => `  {\n${list(c.expected, int, 40)}\n  },`).join("\n")}\n};`,
    `// Embedding bits of the encoder applied to kFrontendExpected (whole chain, TypeScript reference).`,
    `static const uint32_t kChainExpectedBits[kGoldenFrontendCases][kGoldenEmbeddingDim] = {\n${chainExpected.map((e) => `  {${bits(e).join(", ")}},`).join("\n")}\n};`,
    "",
    `static const char* const kEncoderLabels[kGoldenEncoderCases] = {${encoderCases.map((c) => JSON.stringify(c.label)).join(", ")}};`,
    `static const uint8_t kEncoderFeatures[kGoldenEncoderCases][kGoldenFeatureSize] = {\n${encoderCases.map((c) => `  {\n${list(c.features, int, 40)}\n  },`).join("\n")}\n};`,
    `// float32 bit patterns: the C++ engine must reproduce these exactly.`,
    `static const uint32_t kEncoderExpectedBits[kGoldenEncoderCases][kGoldenEmbeddingDim] = {\n${encoderCases.map((c) => `  {${bits(c.expected).join(", ")}},`).join("\n")}\n};`,
    "",
  ].join("\n"),
);

// 5. Report ---------------------------------------------------------------------------------
const deviceDir = path.join(runDir, "device");
mkdirSync(deviceDir, { recursive: true });
const report = {
  run: runName,
  checkpoint: checkpointName,
  step: manifest.step,
  created: new Date().toISOString(),
  footprint,
  activationRanges: ranges,
  embeddingAgreement: { meanCosine: cosSum / cosCount, minCosine: cosMin, clips: cosCount },
  accuracy,
  defaultRule: { threshold: defaultThreshold, margin: DEFAULT_MARGIN, calibratedOn: "SC dev speakers, same-speaker 3-shot, 5% FAR", dev: devAtDefault, sameSpeakerTest5Shot: testAtDefault },
};
writeFileSync(path.join(deviceDir, "report.json"), JSON.stringify(report, null, 1));
// The firmware stores the rule as float32 constants; keep the identical values.
saveDeviceModel(deviceModelPath(runName), model, { run: runName, checkpoint: checkpointName, step: manifest.step, threshold: Math.fround(defaultThreshold), margin: Math.fround(DEFAULT_MARGIN) });
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;
writeFileSync(
  path.join(deviceDir, "report.md"),
  [
    `# Device export: ${runName}`,
    "",
    `Checkpoint \`${checkpointName}\` (step ${manifest.step}). Generated ${report.created}. The "device" numbers come from the exact integer arithmetic the ESP32 runs (src/device/engine.ts), not a simulation.`,
    "",
    `- Weights: ${footprint.weightBytes.toLocaleString()} bytes (int8 weights, int32 biases, float32 multipliers; float32 head scales and bias).`,
    `- Activation buffers: 2 × ${footprint.largestActivation.toLocaleString()} bytes (int8, ping-pong).`,
    `- Embedding cosine, float model vs device arithmetic: mean ${report.embeddingAgreement.meanCosine.toFixed(4)}, min ${report.embeddingAgreement.minCosine.toFixed(4)} over ${cosCount.toLocaleString()} test clips.`,
    "",
    "| Test task | Float: closed-set / accept @5% FAR | Device int8: closed-set / accept @5% FAR |",
    "|---|---|---|",
    ...accuracy.map((a) => `| ${a.task} | ${pct(a.float.closedSetAccuracy)} / ${pct(a.float.points[0].correctAccept)} | ${pct(a.device.closedSetAccuracy)} / ${pct(a.device.points[0].correctAccept)} |`),
    "",
    `**Default decision rule** (built into the firmware): threshold ${defaultThreshold.toFixed(3)}, margin ${DEFAULT_MARGIN}, calibrated for 5% false accepts on same-speaker *dev* data. On the same-speaker *test* task (5 recordings): real false-accept rate ${pct(testAtDefault.far)}, accept ${pct(testAtDefault.correctAccept)}, wrong word ${pct(testAtDefault.substitution)}.`,
    "",
  ].join("\n"),
);
console.log(`\nWrote ${LIB_DIR}/tv_model_data.{h,cpp}, tv_frontend_tables.cpp, ${TEST_DIR}/golden_data.h and ${deviceDir}/{report.md, model.json}`);

