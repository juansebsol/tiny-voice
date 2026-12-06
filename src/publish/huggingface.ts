/**
 * Publish the encoder to a Hugging Face model repository, as a private repo.
 *
 * Uploads exactly these files, nothing else:
 *   models/encoder/<run>/device/README.md   → README.md (the model card)
 *   models/encoder/<run>/device/model.json  → model.json
 *   models/encoder/<run>/device/report.md   → report.md
 *   models/encoder/<run>/device/report.json → report.json
 *   LICENSE, NOTICE                         → LICENSE, NOTICE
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
 *   npm run hf:publish                         → <your username>/tiny-voice
 *   npm run hf:publish -- --repo you/other-name
 *   npm run hf:publish -- --dry-run            → list the files; no token, no upload
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { parseArgs } from "node:util";
import { createRepo, HubApiError, repoExists, uploadFiles, whoAmI } from "@huggingface/hub";

const { values } = parseArgs({
  options: {
    run: { type: "string", default: "ge2e-64" },
    repo: { type: "string" },
    name: { type: "string", default: "tiny-voice" },
    "dry-run": { type: "boolean", default: false },
  },
});

const dir = `models/encoder/${values.run}/device`;
const files = [
  { from: `${dir}/README.md`, to: "README.md" },
  { from: `${dir}/model.json`, to: "model.json" },
  { from: `${dir}/report.md`, to: "report.md" },
  { from: `${dir}/report.json`, to: "report.json" },
  { from: "LICENSE", to: "LICENSE" },
  { from: "NOTICE", to: "NOTICE" },
];

const missing = files.filter((f) => !existsSync(f.from));
if (missing.length) fail(`Missing: ${missing.map((f) => f.from).join(", ")}. Run from the project root; the model card is ${dir}/README.md.`);
if (!readFileSync(`${dir}/README.md`, "utf8").startsWith("---\n")) fail(`${dir}/README.md has no metadata block at the top (--- … ---), so Hugging Face wouldn't index it.`);

const info = JSON.parse(readFileSync(`${dir}/model.json`, "utf8")).info as { run: string; step: number };
const kb = (path: string) => `${(statSync(path).size / 1024).toFixed(1)} KB`;

if (values["dry-run"]) {
  console.log(`Would upload to ${values.repo ?? `<your username>/${values.name}`} (created private if new):`);
  for (const f of files) console.log(`  ${f.from.padEnd(44)} → ${f.to.padEnd(12)} ${kb(f.from)}`);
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
const repo = { type: "model" as const, name };

if (await repoExists({ repo, accessToken })) {
  console.log(`Updating ${name} (its visibility is unchanged).`);
} else {
  await createRepo({ repo, accessToken, private: true });
  console.log(`Created ${name} as a private repo.`);
}

const commit = await uploadFiles({
  repo,
  accessToken,
  commitTitle: `Upload tiny-voice encoder ${info.run} (checkpoint step ${info.step})`,
  files: files.map((f) => ({ path: f.to, content: new Blob([readFileSync(f.from)]) })),
});
for (const f of files) console.log(`  ${f.to.padEnd(12)} ${kb(f.from)}`);
console.log(commit ? `Uploaded: https://huggingface.co/${name}` : `No changes: every file on https://huggingface.co/${name} is already up to date.`);

function fail(message: string): never {
  console.error(message);
  process.exit(1);
}
