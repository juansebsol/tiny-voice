/**
 * Band-limited resampling with a windowed-sinc filter.
 *
 * Kokoro outputs 24 kHz audio, but our model expects 16 kHz. Dropping every
 * third sample would be wrong: anything between 8 and 12 kHz would "fold
 * back" into the audible range as distortion. This folding is called
 * aliasing. To avoid it, each output sample is a weighted sum of nearby input
 * samples. The weights come from a sinc function, which is an ideal low-pass
 * filter. A Blackman window keeps the filter finite.
 *
 * The resampler also handles any ratio. That gives us pitch shifting for free:
 * pretend 24 kHz audio is 24 kHz × 1.06 and resample it to 16 kHz, and it
 * plays back about one semitone higher (and about 6% faster).
 */
export function resample(input: Float32Array, fromRate: number, toRate: number, quality = 16): Float32Array {
  if (fromRate === toRate) return input.slice();
  const ratio = toRate / fromRate;
  const outLength = Math.round(input.length * ratio);
  // Cut-off as a fraction of the input Nyquist frequency. When downsampling we
  // must also remove everything above the *output* Nyquist. 0.95 leaves room
  // for the filter's transition band.
  const cutoff = Math.min(1, ratio) * 0.95;
  const halfWidth = Math.ceil(quality / cutoff); // filter half-length, in input samples
  const out = new Float32Array(outLength);

  for (let n = 0; n < outLength; n++) {
    const center = n / ratio; // position of this output sample on the input timeline
    const first = Math.max(0, Math.ceil(center - halfWidth));
    const last = Math.min(input.length - 1, Math.floor(center + halfWidth));
    let acc = 0;
    for (let k = first; k <= last; k++) {
      const x = center - k;
      acc += input[k]! * cutoff * sinc(cutoff * x) * blackman(x / halfWidth);
    }
    out[n] = acc;
  }
  return out;
}

function sinc(x: number): number {
  if (x === 0) return 1;
  const px = Math.PI * x;
  return Math.sin(px) / px;
}

/** Blackman window over t in [-1, 1]: 1 at the centre, falling smoothly to 0 at the edges. */
function blackman(t: number): number {
  if (t <= -1 || t >= 1) return 0;
  return 0.42 + 0.5 * Math.cos(Math.PI * t) + 0.08 * Math.cos(2 * Math.PI * t);
}
