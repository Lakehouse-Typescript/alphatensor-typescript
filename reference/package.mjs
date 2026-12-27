import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import {
  copyFileSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const cwd = mkdtempSync(join(tmpdir(), "alphatensor-consumer-"));
const run = (bin, args) => execFileSync(bin, args, { cwd, encoding: "utf8" });
try {
  const [{ filename, files, size }] = JSON.parse(
    execFileSync(
      "npm",
      ["pack", "--silent", "--json", "--pack-destination", cwd],
      { cwd: root, encoding: "utf8" },
    ),
  );
  const paths = new Set(files.map((f) => f.path));
  for (const path of [
    "dist/index.d.ts",
    "dist/cli.js",
    "dist/catalog.d.ts",
    "data/factors.json.gz",
    "data/index.json",
    "examples/2x2-f2.safetensors",
    "NOTICE",
    "LICENSE",
    "README.md",
  ])
    assert(paths.has(path), path);
  const readme = readFileSync(join(root, "README.md"), "utf8");
  for (const [, url] of readme.matchAll(/\]\(([^)]+)\)/g)) {
    if (!/^(https?:|#)/.test(url)) assert(paths.has(url.split("#")[0]), url);
  }
  writeFileSync(
    join(cwd, "package.json"),
    JSON.stringify({ private: true, type: "module" }),
  );
  const dependencies = ["./" + filename];
  if (process.argv.includes("--minimum"))
    dependencies.push("pytorch-typescript@0.2.0");
  run("npm", [
    "install",
    "--offline",
    "--ignore-scripts",
    "--no-fund",
    "--no-audit",
    ...dependencies,
  ]);
  copyFileSync(join(root, "examples/usage.ts"), join(cwd, "usage.ts"));
  run(join(root, "node_modules/.bin/tsc"), [
    "--strict",
    "--target",
    "ES2022",
    "--module",
    "NodeNext",
    "usage.ts",
  ]);
  run(process.execPath, ["usage.js"]);
  const cli = (...args) =>
    JSON.parse(run(join(cwd, "node_modules/.bin/alphatensor-ts"), args));
  assert.equal(cli("search", "2", "--out", "new.json").rank, 7);
  assert.equal(cli("verify", "new.json").valid, true);
  assert.equal(cli("export", "4", "--field", "f2").factors.length, 47);
  console.log(
    run(process.execPath, [
      "node_modules/alphatensor-typescript/examples/discover.mjs",
    ]).trim(),
  );
  const dependency = JSON.parse(
    readFileSync(
      join(cwd, "node_modules/pytorch-typescript/package.json"),
      "utf8",
    ),
  );
  console.log(
    `Packed ${size} bytes, installed and tested with pytorch-typescript ${dependency.version}`,
  );
} finally {
  rmSync(cwd, { recursive: true, force: true });
}
