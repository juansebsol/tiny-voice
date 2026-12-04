/**
 * Minimal streaming .tar reader, so archives can be processed straight from a
 * (gunzipped) stream without first unpacking ~100k small files onto the disk.
 *
 * Handles ustar names (prefix + name), GNU long names ("L" entries) and pax
 * "path=" records. That is all the public speech corpora use.
 *
 * Two interfaces:
 *   readTar(stream)        yields { name, data } for every regular file (small files)
 *   readTarStreaming(...)  passes each file's bytes to a callback chunk by chunk
 *                          (for entries too big to hold in memory, like a 1 GB CSV)
 */
import type { Readable } from "node:stream";

export interface TarEntry {
  name: string;
  data: Buffer;
}

const BLOCK = 512;

type Event = { kind: "start"; name: string; size: number } | { kind: "data"; chunk: Buffer } | { kind: "end" };

async function* tarEvents(stream: Readable): AsyncGenerator<Event> {
  let buffer: Buffer = Buffer.alloc(0);
  let longName: string | null = null;
  const iterator = stream[Symbol.asyncIterator]();
  let ended = false;

  // Pull bytes from the stream until `buffer` holds at least `n` bytes (or the stream ends).
  async function fill(n: number): Promise<boolean> {
    while (buffer.length < n && !ended) {
      const { value, done } = await iterator.next();
      if (done) ended = true;
      else buffer = buffer.length === 0 ? (value as Buffer) : Buffer.concat([buffer, value as Buffer]);
    }
    return buffer.length >= n;
  }

  while (await fill(BLOCK)) {
    const header = buffer.subarray(0, BLOCK);
    if (header.every((b) => b === 0)) return; // end-of-archive marker
    const field = (start: number, length: number) => {
      const raw = header.subarray(start, start + length);
      const end = raw.indexOf(0);
      return raw.subarray(0, end < 0 ? length : end).toString("utf8");
    };
    const size = parseInt(field(124, 12).trim() || "0", 8);
    const type = String.fromCharCode(header[156] || 48); // NUL means a regular file
    const prefix = field(257, 6).startsWith("ustar") ? field(345, 155) : "";
    let name = prefix ? `${prefix}/${field(0, 100)}` : field(0, 100);
    buffer = buffer.subarray(BLOCK);
    const padded = Math.ceil(size / BLOCK) * BLOCK;

    if (type === "L" || type === "x") {
      if (!(await fill(padded))) throw new Error("Truncated tar archive (in a long-name header)");
      const text = buffer.subarray(0, size).toString("utf8");
      buffer = buffer.subarray(padded);
      if (type === "L") longName = text.replace(/\0+$/, "");
      else longName = /\d+ path=([^\n]*)\n/.exec(text)?.[1] ?? longName;
      continue;
    }
    if (longName) {
      name = longName;
      longName = null;
    }
    const isFile = type === "0" || type === "7";
    if (isFile) yield { kind: "start", name: name.replace(/^\.\//, ""), size };

    // Stream the body through, then skip the padding.
    let remaining = size;
    while (remaining > 0) {
      if (buffer.length === 0 && !(await fill(1))) throw new Error(`Truncated tar archive (inside ${name})`);
      const take = Math.min(remaining, buffer.length);
      if (isFile) yield { kind: "data", chunk: buffer.subarray(0, take) };
      buffer = buffer.subarray(take);
      remaining -= take;
    }
    if (!(await fill(padded - size))) throw new Error(`Truncated tar archive (after ${name})`);
    buffer = buffer.subarray(padded - size);
    if (isFile) yield { kind: "end" };
  }
}

/** Every regular file, fully buffered. */
export async function* readTar(stream: Readable): AsyncGenerator<TarEntry> {
  let name = "";
  let parts: Buffer[] = [];
  for await (const e of tarEvents(stream)) {
    if (e.kind === "start") {
      name = e.name;
      parts = [];
    } else if (e.kind === "data") parts.push(Buffer.from(e.chunk)); // copy: the read buffer is reused
    else yield { name, data: parts.length === 1 ? parts[0] : Buffer.concat(parts) };
  }
}

/**
 * Stream large entries. `open(name, size)` returns a chunk handler for files
 * you want, or null to skip them.
 */
export async function readTarStreaming(stream: Readable, open: (name: string, size: number) => ((chunk: Buffer) => void) | null): Promise<void> {
  let sink: ((chunk: Buffer) => void) | null = null;
  for await (const e of tarEvents(stream)) {
    if (e.kind === "start") sink = open(e.name, e.size);
    else if (e.kind === "data") sink?.(e.chunk);
    else sink = null;
  }
}
