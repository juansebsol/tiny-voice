/**
 * The evaluation suite: which episodes we run, on which data.
 *
 * Nothing here was seen in training:
 *   - Speech Commands (all 35 words, all 2,618 speakers) is evaluation-only.
 *     Its official *validation* speakers form the DEV set (used to choose
 *     checkpoints and settings); every other speaker is TEST.
 *   - MSWC dev words (60) are DEV, MSWC test words (120) are TEST. Neither
 *     appears in the 1,000 training words.
 *
 * Only TEST numbers are reported as results.
 */
import type { Clips } from "../corpus/store.ts";
import { Rng, seedFrom } from "../random.ts";
import type { EncoderConfig } from "../encoder/config.ts";
import { crossSpeakerEpisodes, multiSpeakerEpisodes, sameSpeakerEpisodes, type Episode } from "./protocols.ts";

export type StoreName = "sc" | "mswc" | "names";

export interface EvalTask {
  name: string;
  store: StoreName;
  episodes: Episode[];
}

export interface EvalData {
  sc: Clips | null;
  mswc: Clips;
  /** Synthetic invented names (Kokoro), evaluation only. */
  names?: Clips | null;
}

const SC_VALIDATION = 1; // index into SOURCE_SPLITS
const MSWC_DEV = 1;
const MSWC_TEST = 2;

export function clipsUsed(tasks: EvalTask[], store: StoreName): number[] {
  const set = new Set<number>();
  for (const t of tasks) {
    if (t.store !== store) continue;
    for (const ep of t.episodes) {
      for (const rows of ep.enroll) for (const r of rows) set.add(r);
      for (const q of ep.known) set.add(q.clip);
      for (const u of ep.unknown) set.add(u);
    }
  }
  return [...set].sort((a, b) => a - b);
}

/** A task that lacks data (e.g. when smoke-testing on one corpus shard) is skipped, not fatal. */
function collector(kind: string) {
  const tasks: EvalTask[] = [];
  const add = (name: string, store: StoreName, make: () => Episode[]) => {
    try {
      const episodes = make();
      if (episodes.length) tasks.push({ name, store, episodes });
      else console.warn(`  (skipping ${kind} task "${name}": no episodes)`);
    } catch (err) {
      console.warn(`  (skipping ${kind} task "${name}": ${(err as Error).message})`);
    }
  };
  return { tasks, add };
}

export function devTasks(data: EvalData, config: EncoderConfig): EvalTask[] {
  const ev = config.evaluation;
  const rng = (name: string) => new Rng(seedFrom(config.seed, "dev", name));
  const { tasks, add } = collector("dev");
  const mswcDev = (i: number) => data.mswc.index.split[i] === MSWC_DEV;
  add("MSWC dev words · multi-spk 10-way 5-shot", "mswc", () => multiSpeakerEpisodes(data.mswc, mswcDev, 5, 10, 10, ev.queriesPerWord, 150, rng("mswc")));
  if (data.sc) {
    const scDev = (i: number) => data.sc!.index.split[i] === SC_VALIDATION;
    add("SC dev spk · same-spk 3-shot", "sc", () => sameSpeakerEpisodes(data.sc!, scDev, 3, ev.ways, ev.queriesPerWord, rng("sc-same")));
    add("SC dev spk · cross-spk 10-way 5-shot", "sc", () => crossSpeakerEpisodes(data.sc!, scDev, 5, 10, 10, ev.queriesPerWord, 150, rng("sc-cross")));
  }
  return tasks;
}

export function testTasks(data: EvalData, config: EncoderConfig, options: { shots?: number[]; episodes?: number } = {}): EvalTask[] {
  const ev = config.evaluation;
  const shots = options.shots ?? ev.shots;
  const count = options.episodes ?? ev.episodes;
  const rng = (name: string) => new Rng(seedFrom(config.seed, "test", name));
  const { tasks, add } = collector("test");
  if (data.sc) {
    const sc = data.sc;
    const scTest = (i: number) => sc.index.split[i] !== SC_VALIDATION;
    for (const k of shots.filter((k) => k <= 5)) {
      add(`SC · same-speaker ${k}-shot`, "sc", () => sameSpeakerEpisodes(sc, scTest, k, ev.ways, ev.queriesPerWord, rng(`same-${k}`)));
    }
    for (const k of shots) {
      add(`SC · cross-speaker 10-way ${k}-shot`, "sc", () => crossSpeakerEpisodes(sc, scTest, k, ev.ways, ev.unknownWords, ev.queriesPerWord, count, rng(`cross-${k}`)));
    }
  }
  const mswcTest = (i: number) => data.mswc.index.split[i] === MSWC_TEST;
  for (const k of shots) {
    add(`MSWC test · multi-spk 10-way ${k}-shot`, "mswc", () => multiSpeakerEpisodes(data.mswc, mswcTest, k, 10, 20, ev.queriesPerWord, count, rng(`mswc-${k}`)));
  }
  if (data.names) {
    const names = data.names;
    const all = () => true;
    add("Invented names (synthetic) · same-voice 10-way 5-shot", "names", () => sameSpeakerEpisodes(names, all, 5, 10, 2, rng("names-same"), 20));
    add("Invented names (synthetic) · cross-voice 10-way 5-shot", "names", () =>
      crossSpeakerEpisodes(names, all, 5, 10, 10, ev.queriesPerWord, Math.max(50, Math.round(count / 2)), rng("names-cross")),
    );
  }
  for (const ways of [20, 50, 100]) {
    add(`MSWC test · multi-spk ${ways}-way 5-shot`, "mswc", () =>
      multiSpeakerEpisodes(data.mswc, mswcTest, 5, ways, 20, ev.queriesPerWord, Math.max(50, Math.round(count / 4)), rng(`mswc-ways-${ways}`)),
    );
  }
  return tasks;
}
