/**
 * Serve the built Space (space/) locally, to try it exactly as Hugging Face
 * will host it: plain static files, no playground server behind them.
 *
 *   npm run space:build && npm run space:serve     then open http://localhost:5181
 *
 * Listens on 127.0.0.1 only. A microphone works here because browsers treat
 * localhost as secure.
 */
import { existsSync, readFileSync, statSync } from "node:fs";
import { createServer } from "node:http";
import path from "node:path";
import { parseArgs } from "node:util";

const { values } = parseArgs({ options: { port: { type: "string", default: "5181" }, dir: { type: "string", default: "space" } } });
const ROOT = path.resolve(values.dir!);
if (!existsSync(path.join(ROOT, "index.html"))) {
  console.error(`No ${values.dir}/index.html. Build it first: npm run space:build`);
  process.exit(1);
}
const TYPES: Record<string, string> = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json",
  ".md": "text/markdown; charset=utf-8",
};

createServer((req, res) => {
  const pathname = decodeURIComponent(new URL(req.url ?? "/", "http://localhost").pathname);
  const file = path.join(ROOT, pathname === "/" ? "index.html" : pathname);
  const ok = req.method === "GET" && file.startsWith(ROOT + path.sep) && existsSync(file) && statSync(file).isFile();
  if (!ok) {
    res.writeHead(404, { "content-type": "text/plain" }).end("not found");
    return;
  }
  res.writeHead(200, { "content-type": TYPES[path.extname(file)] ?? "application/octet-stream", "cache-control": "no-store" });
  res.end(readFileSync(file));
}).listen(Number(values.port), "127.0.0.1", () => console.log(`tiny-voice Space (static, engine in the page): http://localhost:${values.port}`));
