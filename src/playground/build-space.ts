/**
 * Build the Hugging Face Space: the playground page, with the engine running
 * inside the page instead of on a local server (a static Space has no server).
 *
 *   npm run space:build        → space/ (git-ignored; rebuilt from scratch each time)
 *   npm run space:serve        → try it at http://localhost:5181
 *   npm run space:publish      → build, then upload to a private Space
 *
 * What goes in space/:
 *   index.html, app.js, style.css, recorder-worklet.js   the playground page, unchanged
 *                                                        except <html data-backend="browser">
 *   lib/…                                                core.ts, browser.ts and the device engine,
 *                                                        with types stripped (Node's own stripper,
 *                                                        the same one that runs them on the Mac)
 *   model.json                                           the int8 model
 *   README.md                                            the Space card (src/playground/space/README.md)
 *   LICENSE, NOTICE
 *
 * No bundler and no new dependency: each TypeScript file becomes one
 * JavaScript file at the same relative place, so imports keep working.
 */
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import path from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: { run: { type: "string", default: "ge2e-64" }, out: { type: "string", default: "space" } } });
const OUT = values.out!;
const PUBLIC = "src/playground/public";
const ENTRY = "src/playground/browser.ts";

rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
const write = (file: string, content: string | Buffer) => {
  mkdirSync(path.dirname(path.join(OUT, file)), { recursive: true });
  writeFileSync(path.join(OUT, file), content);
};

// 1. The engine: every module the in-page engine imports, as plain JavaScript.
const modules: string[] = [];
const queue = [ENTRY];
while (queue.length) {
  const file = queue.shift()!;
  if (modules.includes(file)) continue;
  modules.push(file);
  const js = stripTypeScriptTypes(readFileSync(file, "utf8"), { mode: "strip" }).replace(/(\bfrom\s*|\bimport\s*\(\s*)"([^"]+)"/g, (whole, before: string, spec: string) => {
    if (!spec.startsWith(".")) fail(`${file} imports "${spec}", which a browser can't load. The in-page engine may only import project files.`);
    if (!spec.endsWith(".ts")) return whole;
    queue.push(path.join(path.dirname(file), spec));
    return `${before}"${spec.slice(0, -3)}.js"`;
  });
  write(path.join("lib", path.relative("src", file)).replace(/\.ts$/, ".js"), js);
}

// 2. The page, marked so app.js uses the in-page engine.
const html = readFileSync(path.join(PUBLIC, "index.html"), "utf8");
const marked = html.replace(/<html(\s|>)/, `<html data-backend="browser"$1`);
if (marked === html) fail(`${PUBLIC}/index.html has no <html> tag to mark.`);
const MAC = "Runs the Core2's int8 maths on your Mac, offline.";
if (!marked.includes(MAC)) fail(`${PUBLIC}/index.html no longer says "${MAC}": update the replacement in build-space.ts.`);
write("index.html", marked.replace(MAC, "Runs the Core2's int8 maths right here in your browser: your voice never leaves this page."));
for (const f of ["app.js", "style.css", "recorder-worklet.js"]) copyFileSync(path.join(PUBLIC, f), path.join(OUT, f));

// 3. Model, Space card, licence.
copyFileSync(path.join("models", "encoder", values.run!, "device", "model.json"), path.join(OUT, "model.json"));
const card = readFileSync("src/playground/space/README.md", "utf8");
const short = card.match(/^short_description: (.*)$/m)?.[1] ?? "";
if (short.length > 60) fail(`The Space card's short_description is ${short.length} characters; Hugging Face allows 60.`);
write("README.md", card);
for (const f of ["LICENSE", "NOTICE"]) copyFileSync(f, path.join(OUT, f));

console.log(`Built ${OUT}/ with the ${values.run} model and ${modules.length} engine modules: ${modules.map((m) => path.relative("src", m)).join(", ")}`);
console.log("Try it: npm run space:serve");

function fail(message: string): never {
  console.error(message);
  process.exit(1);
}
