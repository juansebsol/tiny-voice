/**
 * Build the Hugging Face Space: the playground page, with the engine running
 * inside the page instead of on a local server (a static Space has no server).
 *
 *   npm run space:build        → space/ (git-ignored; rebuilt from scratch each time)
 *   npm run space:serve        → try it at http://localhost:5181
 *   npm run space:publish      → build, then upload to a private Space
 *
 * What goes in space/:
 *   index.html, app.js, style.css, recorder-worklet.js   the playground page, unchanged except
 *                                                        <html data-backend="browser"> and a
 *                                                        <script> tag for engine.js before app.js
 *   engine.js                                            browser.ts, core.ts and the device engine,
 *                                                        types stripped (Node's own stripper, the same
 *                                                        one that runs them on the Mac) and packed
 *                                                        into one file with no imports
 *   model.json                                           the int8 model
 *   README.md                                            the Space card (src/playground/space/README.md)
 *   LICENSE, NOTICE
 *
 * Why one file with no imports: a private Space accepts a request only with
 * Hugging Face's sign-in cookie or with the page's signed address as the
 * referrer. Inside huggingface.co's frame the cookie is third-party and isn't
 * sent, so a file one script imports from another (referrer: that script) is
 * refused with 401. Files the page itself loads (its <script> tags, fetch())
 * carry the page as referrer and work. Measured on the Space, December 2026.
 *
 * No bundler and no new dependency: each module is wrapped in its own function
 * scope, in dependency order. That only works for the simple module forms this
 * engine uses (named imports; exported functions, classes and consts;
 * export { a as b }), so anything else stops the build with a message.
 */
import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { stripTypeScriptTypes } from "node:module";
import path from "node:path";
import { parseArgs } from "node:util";
import { Script } from "node:vm";

const { values } = parseArgs({ options: { run: { type: "string", default: "ge2e-64" }, out: { type: "string", default: "space" } } });
const OUT = values.out!;
const PUBLIC = "src/playground/public";
const ENTRY = "src/playground/browser.ts";
/** What engine.js defines for app.js to find. */
const GLOBAL = "tinyVoiceEngine";

rmSync(OUT, { recursive: true, force: true });
mkdirSync(OUT, { recursive: true });
const write = (file: string, content: string | Buffer) => {
  mkdirSync(path.dirname(path.join(OUT, file)), { recursive: true });
  writeFileSync(path.join(OUT, file), content);
};

// 1. The engine: every module the in-page engine imports, packed into engine.js.
const IMPORT = /^import\s*\{([^}]*)\}\s*from\s*"([^"]+)";?/gm;
const EXPORT_DECLARATION = /^export\s+((?:async\s+)?function\*?|class|const)\s+([\w$]+)/gm;
const EXPORT_LIST = /^export\s*\{([^}]*)\};?/gm;

const sources = new Map<string, string>(); // file → JavaScript
const order: string[] = []; // dependencies before the modules that import them
const visiting: string[] = [];
const resolveImport = (from: string, spec: string) => {
  if (!spec.startsWith(".")) fail(`${from} imports "${spec}", which a browser can't load. The in-page engine may only import project files.`);
  if (!spec.endsWith(".ts")) fail(`${from} imports "${spec}": write project imports with their .ts extension.`);
  return path.join(path.dirname(from), spec);
};
const visit = (file: string) => {
  if (order.includes(file)) return;
  if (visiting.includes(file)) fail(`Circular import: ${[...visiting.slice(visiting.indexOf(file)), file].join(" → ")}. engine.js can't pack that.`);
  visiting.push(file);
  const js = stripTypeScriptTypes(readFileSync(file, "utf8"), { mode: "strip" });
  sources.set(file, js);
  for (const [, , spec] of js.matchAll(IMPORT)) visit(resolveImport(file, spec));
  visiting.pop();
  order.push(file);
};
visit(ENTRY);

const ids = new Map(order.map((file, i) => [file, `$tinyVoice${i}`]));
const packed = order.map((file) => {
  const exported: string[] = [];
  let js = sources.get(file)!;
  js = js.replace(IMPORT, (_, names: string, spec: string) => `const {${names.replace(/([\w$]+)\s+as\s+([\w$]+)/g, "$1: $2")}} = ${ids.get(resolveImport(file, spec))};`);
  js = js.replace(EXPORT_DECLARATION, (_, kind: string, name: string) => {
    exported.push(name);
    return `${kind} ${name}`;
  });
  js = js.replace(EXPORT_LIST, (_, list: string) => {
    for (const item of list.split(",").map((s) => s.trim()).filter(Boolean)) {
      const [local, as = local] = item.split(/\s+as\s+/);
      exported.push(as === local ? local : `${as}: ${local}`);
    }
    return "";
  });
  const left = js.match(/^\s*(import|export)\b.*$|\bimport\s*\(|\bimport\.meta\b/m);
  if (left) fail(`${file} has a module form engine.js can't pack: "${left[0].trim()}". Use named imports and export function/class/const.`);
  return `// ${path.relative("src", file)}\nconst ${ids.get(file)} = (() => {\n${js.trimEnd()}\nreturn { ${exported.join(", ")} };\n})();\n`;
});
const engine = [
  `// tiny-voice: the playground engine for the Hugging Face Space, packed by npm run space:build from`,
  `// ${order.map((f) => path.relative("src", f)).join(", ")} (TypeScript in src/). Don't edit: rebuild.`,
  `"use strict";`,
  ...packed,
  `globalThis.${GLOBAL} = Object.freeze({ start: ${ids.get(ENTRY)}.start });`,
  ``,
].join("\n");
try {
  new Script(engine, { filename: "engine.js" }); // a syntax check: the packed file has no import/export left
} catch (e) {
  fail(`The packed engine.js doesn't parse: ${(e as Error).message}`);
}
write("engine.js", engine);

// 2. The page, marked so app.js uses the in-page engine, which index.html loads first.
const html = readFileSync(path.join(PUBLIC, "index.html"), "utf8");
let page = html.replace(/<html(\s|>)/, `<html data-backend="browser"$1`);
if (page === html) fail(`${PUBLIC}/index.html has no <html> tag to mark.`);
const APP = `<script type="module" src="app.js"></script>`;
if (!page.includes(APP)) fail(`${PUBLIC}/index.html no longer has ${APP}: update build-space.ts.`);
page = page.replace(APP, `<script type="module" src="engine.js"></script>\n  ${APP}`);
const MAC = "Runs the Core2's int8 maths on your Mac, offline.";
if (!page.includes(MAC)) fail(`${PUBLIC}/index.html no longer says "${MAC}": update the replacement in build-space.ts.`);
write("index.html", page.replace(MAC, "Runs the Core2's int8 maths right here in your browser: your voice never leaves this page."));
for (const f of ["app.js", "style.css", "recorder-worklet.js"]) copyFileSync(path.join(PUBLIC, f), path.join(OUT, f));

// 3. Model, Space card, licence.
copyFileSync(path.join("models", "encoder", values.run!, "device", "model.json"), path.join(OUT, "model.json"));
const card = readFileSync("src/playground/space/README.md", "utf8");
const short = card.match(/^short_description: (.*)$/m)?.[1] ?? "";
if (short.length > 60) fail(`The Space card's short_description is ${short.length} characters; Hugging Face allows 60.`);
write("README.md", card);
for (const f of ["LICENSE", "NOTICE"]) copyFileSync(f, path.join(OUT, f));

console.log(`Built ${OUT}/ with the ${values.run} model; engine.js packs ${order.length} modules (${(engine.length / 1024).toFixed(1)} KB): ${order.map((m) => path.relative("src", m)).join(", ")}`);
console.log("Try it: npm run space:serve");

function fail(message: string): never {
  console.error(message);
  process.exit(1);
}
