/**
 * Publish to Hugging Face, as private repos: the model, or the Space (the
 * playground page, running the engine in the visitor's browser).
 *
 * Model (`npm run hf:publish`) uploads exactly these files, nothing else:
 *   models/encoder/<run>/device/README.md   → README.md (the model card)
 *   models/encoder/<run>/device/model.json  → model.json
 *   models/encoder/<run>/device/report.md   → report.md
 *   models/encoder/<run>/device/report.json → report.json
 *   LICENSE, NOTICE                         → LICENSE, NOTICE
 *
 * Space (`npm run space:publish`, which builds space/ first) uploads every
 * file in space/: see src/playground/build-space.ts for what that is.
 *
 * It creates the repo as **private** if it doesn't exist yet. It never changes
 * a repo's visibility: make it public yourself on huggingface.co (Settings)
 * once the page looks right. Running it again uploads a new commit with the
 * current files.
 *
 * The token comes only from the HF_TOKEN environment variable: never pass it
 * as an argument, never save it in a file in this repository.
 *
 *   read -s HF_TOKEN && export HF_TOKEN
 *   npm run hf:publish                         → huggingface.co/<your username>/tiny-voice
 *   npm run space:publish                      → huggingface.co/spaces/<your username>/tiny-voice
 *   npm run hf:publish -- --repo you/other-name
 *   npm run hf:publish -- --dry-run            → list the files; no token, no upload
 */
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";
import { createRepo, HubApiError, repoExists, uploadFiles, whoAmI } from "@huggingface/hub";

const { values } = parseArgs({
  options: {
    run: { type: "string", default: "ge2e-64" },
    space: { type: "boolean", default: false },
    repo: { type: "string" },
    name: { type: "string", default: "tiny-voice" },
    "dry-run": { type: "boolean", default: false },
  },
});

const SPACE_DIR = "space";
const kind = values.space ? "space" : "model";
const modelDir = `models/encoder/${values.run}/device`;
const card = values.space ? `${SPACE_DIR}/README.md` : `${modelDir}/README.md`;

const walk = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap((e) => (e.isDirectory() ? walk(path.join(dir, e.name)) : [path.join(dir, e.name)]));
let files: { from: string; to: string }[];
if (values.space) {
  if (!existsSync(card)) fail(`No ${card}. Build the Space first: npm run space:build (npm run space:publish does both).`);
  files = walk(SPACE_DIR).sort().map((from) => ({ from, to: path.relative(SPACE_DIR, from).split(path.sep).join("/") }));
} else {
  files = ["README.md", "model.json", "report.md", "report.json"].map((f) => ({ from: `${modelDir}/${f}`, to: f }));
  files.push({ from: "LICENSE", to: "LICENSE" }, { from: "NOTICE", to: "NOTICE" });
}

const missing = files.filter((f) => !existsSync(f.from));
if (missing.length) fail(`Missing: ${missing.map((f) => f.from).join(", ")}. Run from the project root.`);
if (!readFileSync(card, "utf8").startsWith("---\n")) fail(`${card} has no metadata block at the top (--- … ---), so Hugging Face wouldn't read it.`);

const modelJson = values.space ? `${SPACE_DIR}/model.json` : `${modelDir}/model.json`;
const info = JSON.parse(readFileSync(modelJson, "utf8")).info as { run: string; step: number };
const kb = (file: string) => `${(statSync(file).size / 1024).toFixed(1)} KB`;
const pageUrl = (name: string) => `https://huggingface.co/${values.space ? "spaces/" : ""}${name}`;
const width = Math.max(...files.map((f) => f.from.length));

if (values["dry-run"]) {
  console.log(`Would upload this ${kind} to ${pageUrl(values.repo ?? `<your username>/${values.name}`)} (created private if new):`);
  for (const f of files) console.log(`  ${f.from.padEnd(width)} → ${f.to.padEnd(28)} ${kb(f.from)}`);
  process.exit(0);
}

const accessToken = process.env.HF_TOKEN;
if (!accessToken) fail("HF_TOKEN is not set. Create a token with write access at https://huggingface.co/settings/tokens, then run: read -s HF_TOKEN && export HF_TOKEN");

// A clean message instead of a stack trace when Hugging Face refuses (bad token, missing permission).
process.on("uncaughtException", (e) => {
  if (!(e instanceof HubApiError)) throw e;
  const hint = e.statusCode === 401 ? " Check HF_TOKEN: it may be mistyped or revoked." : e.statusCode === 403 ? " The token may lack write access to this account or repo." : "";
  fail(`Hugging Face refused (HTTP ${e.statusCode}): ${e.message.split(". URL:")[0].replace(/\.+$/, "")}.${hint}`);
});

const me = await whoAmI({ accessToken });
if (me.auth.accessToken?.role === "read") fail("This token is read-only. Create one with write access.");
if (!values.repo && me.type !== "user") fail("This token doesn't belong to a user account. Pass --repo owner/name.");
const name = values.repo ?? `${me.name}/${values.name}`;
const repo = { type: kind, name } as const;

if (await repoExists({ repo, accessToken })) {
  console.log(`Updating the ${kind} ${name} (its visibility is unchanged).`);
} else {
  await createRepo({ repo, accessToken, private: true, ...(values.space ? { sdk: "static" as const } : {}) });
  console.log(`Created the ${kind} ${name} as a private repo.`);
}

const commit = await uploadFiles({
  repo,
  accessToken,
  commitTitle: values.space ? `Upload the tiny-voice Space (encoder ${info.run}, checkpoint step ${info.step})` : `Upload tiny-voice encoder ${info.run} (checkpoint step ${info.step})`,
  files: files.map((f) => ({ path: f.to, content: new Blob([readFileSync(f.from)]) })),
});
for (const f of files) console.log(`  ${f.to.padEnd(28)} ${kb(f.from)}`);
console.log(commit ? `Uploaded: ${pageUrl(name)}` : `No changes: every file on ${pageUrl(name)} is already up to date.`);

function fail(message: string): never {
  console.error(message);
  process.exit(1);
}
