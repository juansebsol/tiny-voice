/**
 * Reads and writes WAV files with no dependencies.
 *
 * A WAV file is a RIFF container made of chunks. The `fmt ` chunk describes
 * the audio (sample rate, channels, bit depth), and the `data` chunk holds the
 * raw samples. We always write the simplest form: one 44-byte header, then
 * mono 16-bit signed little-endian PCM, which is exactly what Edge Impulse
 * and the ESP32 expect.
 *
 * Internally, all audio is a Float32Array in [-1, 1]. Converting to 16-bit
 * integers happens only when writing a file.
 */

export interface WavInfo {
  sampleRate: number;
  channels: number;
  bitsPerSample: number;
  /** 1 = integer PCM, 3 = IEEE float */
  audioFormat: number;
  /** Number of samples per channel */
  frames: number;
}

export function encodeWav(samples: Float32Array, sampleRate: number): Buffer {
  const dataBytes = samples.length * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4); // size of everything after this field
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16); // fmt chunk size
  buf.writeUInt16LE(1, 20); // audio format 1 = PCM
  buf.writeUInt16LE(1, 22); // channels = mono
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 2, 28); // bytes per second
  buf.writeUInt16LE(2, 32); // bytes per sample frame
  buf.writeUInt16LE(16, 34); // bits per sample
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < samples.length; i++) {
    const clamped = Math.max(-1, Math.min(1, samples[i]!));
    buf.writeInt16LE(Math.round(clamped * 32767), 44 + i * 2);
  }
  return buf;
}

/** Decodes PCM (8/16/24/32-bit) or float (32/64-bit) WAV and mixes it down to mono. */
export function decodeWav(buf: Buffer): { info: WavInfo; samples: Float32Array } {
  if (buf.length < 12 || buf.toString("ascii", 0, 4) !== "RIFF" || buf.toString("ascii", 8, 12) !== "WAVE") {
    throw new Error("Not a RIFF/WAVE file");
  }
  let fmt: Omit<WavInfo, "frames"> | null = null;
  let dataStart = -1;
  let dataSize = 0;

  let offset = 12;
  while (offset + 8 <= buf.length) {
    const id = buf.toString("ascii", offset, offset + 4);
    const size = buf.readUInt32LE(offset + 4);
    const body = offset + 8;
    if (id === "fmt ") {
      let audioFormat = buf.readUInt16LE(body);
      if (audioFormat === 0xfffe && size >= 26) audioFormat = buf.readUInt16LE(body + 24); // WAVE_FORMAT_EXTENSIBLE
      fmt = {
        audioFormat,
        channels: buf.readUInt16LE(body + 2),
        sampleRate: buf.readUInt32LE(body + 4),
        bitsPerSample: buf.readUInt16LE(body + 14),
      };
    } else if (id === "data") {
      dataStart = body;
      dataSize = Math.min(size, buf.length - body);
    }
    offset = body + size + (size & 1); // chunks are padded to an even length
  }
  if (!fmt) throw new Error("WAV file has no fmt chunk");
  if (dataStart < 0) throw new Error("WAV file has no data chunk");

  const bytesPerSample = fmt.bitsPerSample / 8;
  const frames = Math.floor(dataSize / (bytesPerSample * fmt.channels));
  const read = sampleReader(buf, fmt.audioFormat, fmt.bitsPerSample);
  const samples = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    for (let ch = 0; ch < fmt.channels; ch++) {
      sum += read(dataStart + (f * fmt.channels + ch) * bytesPerSample);
    }
    samples[f] = sum / fmt.channels;
  }
  return { info: { ...fmt, frames }, samples };
}

function sampleReader(buf: Buffer, audioFormat: number, bits: number): (at: number) => number {
  if (audioFormat === 1) {
    if (bits === 8) return (at) => (buf.readUInt8(at) - 128) / 128;
    if (bits === 16) return (at) => buf.readInt16LE(at) / 32768;
    if (bits === 24) return (at) => buf.readIntLE(at, 3) / 8388608;
    if (bits === 32) return (at) => buf.readInt32LE(at) / 2147483648;
  }
  if (audioFormat === 3) {
    if (bits === 32) return (at) => buf.readFloatLE(at);
    if (bits === 64) return (at) => buf.readDoubleLE(at);
  }
  throw new Error(`Unsupported WAV encoding (format ${audioFormat}, ${bits}-bit)`);
}
