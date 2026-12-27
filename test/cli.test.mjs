import { test } from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { mkdtempSync, rmSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

function cli(args, code = 0, input) {
  const result = spawnSync(
    process.execPath,
    [fileURLToPath(new URL("../dist/cli.js", import.meta.url)), ...args],
    { input, encoding: "utf8" },
  );
  assert.equal(
    result.status,
    code,
    `${args.join(" ")}\n${result.stdout}\n${result.stderr}`,
  );
  return code === 2 ? result.stderr : JSON.parse(result.stdout);
}

test("search writes an executable signed algorithm and failure states stay distinct", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "at-cli-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "answer.json");
  assert.equal(cli(["search", "2", "--out", path, "--rank", "7"]).rank, 7);
  assert.equal(cli(["verify", path]).valid, true);
  assert.deepEqual(cli(["multiply", path, "[[1,2],[3,4]]", "[[5,6],[7,8]]"]), [
    [19, 22],
    [43, 50],
  ]);
  const broken = JSON.parse(readFileSync(path, "utf8"));
  broken.factors.pop();
  assert.equal(cli(["verify", "-"], 1, JSON.stringify(broken)).valid, false);
  assert.equal(cli(["search", "2", "--nodes", "1"], 1).status, "budget");
  assert.equal(
    cli(["search", "2", "--rank", "6", "--field", "f2"], 1).status,
    "exhausted",
  );
  assert.match(cli(["search", "0"], 2), /Dimension/);
  assert.match(cli(["search", "2", "--engine", "unknown"], 2), /exact or mcts/);
});

test("published data can be listed, exported, and checked via stdin", () => {
  assert.equal(cli(["list", "--field", "f2"]).length, 20);
  const data = cli(["export", "3x4x5"]);
  assert.equal(data.factors.length, 47);
  assert.equal(cli(["verify", "-"], 0, JSON.stringify(data)).valid, true);
  assert.match(cli(["train", "2"], 2), /requires --out/);
});

test("training writes a loadable model for a separate search process", (t) => {
  const dir = mkdtempSync(join(tmpdir(), "at-model-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const model = join(dir, "model.safetensors");
  const train = cli([
    "train",
    "1",
    "--field",
    "f2",
    "--out",
    model,
    "--steps",
    "2",
    "--basis",
  ]);
  assert.equal(train.solved, 1);
  const solution = cli(["search", "1", "--model", model, "--rank", "1"]);
  assert.equal(solution.field, "f2");
  assert.deepEqual(solution.factors, [[[1], [1], [1]]]);
});
