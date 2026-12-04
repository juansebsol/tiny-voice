/** Shared command-line handling for the encoder scripts. */
import { parseArgs, type ParseArgsOptionsConfig } from "node:util";
import { loadEncoderConfig, type EncoderConfig } from "./config.ts";

export type ArgValues = Record<string, string | boolean | string[] | undefined>;

export function parseEncoderArgs(extra: ParseArgsOptionsConfig = {}): { values: ArgValues; config: EncoderConfig } {
  const { values } = parseArgs({
    options: {
      config: { type: "string" },
      run: { type: "string" },
      set: { type: "string", multiple: true },
      ...extra,
    },
    allowPositionals: false,
  });
  const v = values as ArgValues;
  const config = loadEncoderConfig(v.config as string | undefined);
  for (const assignment of (v.set as string[] | undefined) ?? []) applyOverride(config, assignment);
  return { values: v, config };
}

/** `--set training.epochs=10` → config.training.epochs = 10 (values parsed as JSON when possible). */
export function applyOverride(config: EncoderConfig, assignment: string): void {
  const eq = assignment.indexOf("=");
  if (eq < 0) throw new Error(`--set expects key=value, got "${assignment}"`);
  const keys = assignment.slice(0, eq).split(".");
  const raw = assignment.slice(eq + 1);
  let value: unknown;
  try {
    value = JSON.parse(raw);
  } catch {
    value = raw;
  }
  let target = config as unknown as Record<string, unknown>;
  for (const k of keys.slice(0, -1)) {
    if (typeof target[k] !== "object" || target[k] === null) throw new Error(`--set: unknown config key "${keys.join(".")}"`);
    target = target[k] as Record<string, unknown>;
  }
  const last = keys[keys.length - 1];
  if (!(last in target)) throw new Error(`--set: unknown config key "${keys.join(".")}"`);
  target[last] = value;
}
