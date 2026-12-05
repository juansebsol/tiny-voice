/**
 * Compile the C++ engine with the Mac's own compiler and run it against the
 * TypeScript golden vectors.
 *
 *   npm run device:test
 *
 * Needs firmware/test/golden_data.h and the generated model sources, both
 * written by `npm run device:export`.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, writeFileSync } from "node:fs";
import path from "node:path";

const LIB = path.join("firmware", "lib", "tiny_voice", "src");
const TEST = path.join("firmware", "test");
const OUT_DIR = path.join(TEST, ".build");
const BINARY = path.join(OUT_DIR, "host_test");

for (const required of [path.join(TEST, "golden_data.h"), path.join(LIB, "tv_model_data.cpp")]) {
  if (!existsSync(required)) throw new Error(`${required} is missing. Run: npm run device:export`);
}
mkdirSync(OUT_DIR, { recursive: true });
const sources = [...readdirSync(LIB).filter((f) => f.endsWith(".cpp")).map((f) => path.join(LIB, f)), path.join(TEST, "host_test.cpp")];

// Find a compiler + SDK combination that can actually link. On some Macs the Command
// Line Tools ship a newer SDK than their linker understands ("tapi error: malformed
// file"), so fall back to Xcode's own toolchain, or to an older installed SDK.
const helloSource = path.join(OUT_DIR, "hello.cpp");
writeFileSync(helloSource, "#include <cstdio>\nint main() { std::puts(\"ok\"); }\n");
const candidates: { compiler: string; extra: string[] }[] = [{ compiler: "c++", extra: [] }, { compiler: "clang++", extra: [] }];
const xcode = "/Applications/Xcode.app/Contents/Developer";
const xcodeClang = `${xcode}/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++`;
if (existsSync(xcodeClang)) candidates.push({ compiler: xcodeClang, extra: ["-isysroot", `${xcode}/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk`] });
const cltSdks = "/Library/Developer/CommandLineTools/SDKs";
if (existsSync(cltSdks)) {
  for (const sdk of readdirSync(cltSdks).filter((s) => /^MacOSX\d/.test(s)).sort().reverse()) candidates.push({ compiler: "c++", extra: ["-isysroot", path.join(cltSdks, sdk)] });
}
candidates.push({ compiler: "g++", extra: [] });
const toolchain = candidates.find((c) => spawnSync(c.compiler, [...c.extra, helloSource, "-o", path.join(OUT_DIR, "hello")]).status === 0);
if (!toolchain) throw new Error("No working C++ compiler found (install the Xcode command line tools: xcode-select --install)");

// -ffp-contract=off: never fuse a*b+c into one rounding, so float32 results match TypeScript exactly.
const flags = ["-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", `-I${LIB}`, `-I${TEST}`, ...toolchain.extra];
console.log(`Compiling ${sources.length} files with ${toolchain.compiler}${toolchain.extra.length ? ` (${toolchain.extra.join(" ")})` : ""}...`);
const build = spawnSync(toolchain.compiler, [...flags, ...sources, "-o", BINARY], { stdio: "inherit" });
if (build.status !== 0) process.exit(build.status ?? 1);
const run = spawnSync(BINARY, [], { stdio: "inherit" });
process.exit(run.status ?? 1);
