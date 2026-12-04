/**
 * Resumable HTTP download. Big archives arrive as `<file>.part` and are
 * renamed only once complete. If the connection drops, rerunning continues
 * from where it stopped (using an HTTP Range request).
 */
import { createWriteStream, existsSync, renameSync, statSync, mkdirSync } from "node:fs";
import path from "node:path";
import { Readable } from "node:stream";
import { pipeline } from "node:stream/promises";

const mb = (bytes: number) => (bytes / 1e6).toFixed(0);

export async function download(url: string, dest: string, expectedBytes?: number): Promise<void> {
  if (existsSync(dest)) {
    if (expectedBytes && statSync(dest).size !== expectedBytes) {
      throw new Error(`${dest} exists but is ${statSync(dest).size} bytes, expected ${expectedBytes}. Delete it and rerun.`);
    }
    return;
  }
  mkdirSync(path.dirname(dest), { recursive: true });
  const part = `${dest}.part`;
  const have = existsSync(part) ? statSync(part).size : 0;

  const res = await fetch(url, { headers: have ? { Range: `bytes=${have}-` } : {} });
  if (res.status === 416 && expectedBytes === have) {
    renameSync(part, dest);
    return;
  }
  if (!res.ok || !res.body) throw new Error(`Download failed: HTTP ${res.status} for ${url}`);
  const resumed = res.status === 206;
  const start = resumed ? have : 0;
  const total = start + Number(res.headers.get("content-length") ?? 0);
  if (expectedBytes && total && total !== expectedBytes) {
    throw new Error(`Server reports ${total} bytes for ${url}, expected ${expectedBytes}`);
  }

  console.log(`Downloading ${url}\n  → ${dest}${resumed ? ` (resuming at ${mb(start)} MB)` : ""}, ${mb(total)} MB`);
  let received = start;
  let lastPrint = 0;
  const body = Readable.fromWeb(res.body as import("node:stream/web").ReadableStream);
  body.on("data", (chunk: Buffer) => {
    received += chunk.length;
    const now = Date.now();
    if (now - lastPrint > 2000) {
      lastPrint = now;
      process.stdout.write(`  ${mb(received)} / ${mb(total)} MB (${((100 * received) / (total || 1)).toFixed(1)}%)\n`);
    }
  });
  await pipeline(body, createWriteStream(part, { flags: resumed ? "a" : "w" }));
  const size = statSync(part).size;
  if (total && size !== total) throw new Error(`Download incomplete: ${size} of ${total} bytes. Rerun to resume.`);
  renameSync(part, dest);
  console.log(`  done: ${mb(size)} MB`);
}
