#!/usr/bin/env node
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { listAlgorithms, loadAlgorithm } from "./catalog.js";
import {
  AlphaTensor,
  Trainer,
  demonstration,
  discover,
  matrixMultiplicationTensor,
  multiply,
  verify,
  type Algorithm,
  type Field,
  type Shape,
} from "./index.js";
import { checkField, checkShape, integer } from "./tensor.js";

const help = `alphatensor-ts: matrix multiplication search, training and verification

Usage: alphatensor-ts <command> [arguments] [options]

  list [--field standard|f2]
  export SHAPE [--field standard|f2] [--out algorithm.json]
  verify algorithm.json
  multiply algorithm.json '[[1,2],[3,4]]' '[[5,6],[7,8]]'
  search SHAPE [--engine exact|mcts] [--rank N] [--nodes N] [--out algorithm.json]
  train SHAPE --out model.safetensors [--steps N] [--batch N] [--demo algorithm.json] [--warmup N]

SHAPE is a square size or dimensions such as 2x3x4. Arithmetic defaults to
standard. Search and train accept --field, --seed, --model, --samples and
--simulations. A model selects MCTS. The exact engine searches small binary
tensors and tries to lift signs for standard arithmetic. Training accepts
--rank as the move limit and --basis to randomize the game basis.
Use - for a JSON input on stdin. Results are JSON. Exit 1 means a failed
verification or unfinished search. Exit 2 means an input or runtime error.

  -h, --help  Show this help
  --version   Print the installed version

Example:
  alphatensor-ts list --field f2`;

function dimensions(text: string): Shape {
  if (!/^\d+(?:x\d+x\d+)?$/.test(text))
    throw new RangeError("Expected a size or m x n x p without spaces");
  const [m, n = m, p = m] = text.split("x").map(Number);
  const shape: Shape = [m, n, p];
  checkShape(shape);
  return shape;
}

function algorithmFile(path: string): Algorithm {
  return JSON.parse(readFileSync(path === "-" ? 0 : path, "utf8"));
}

function print(value: unknown) {
  process.stdout.write(JSON.stringify(value) + "\n");
}

function emitAlgorithm(algorithm: Algorithm, path?: string) {
  if (!path) {
    print(algorithm);
    return;
  }
  writeFileSync(path, JSON.stringify(algorithm) + "\n");
  print({
    path,
    shape: algorithm.shape,
    field: algorithm.field,
    rank: algorithm.factors.length,
  });
}

function main(args: string[]) {
  if (args.length === 1 && args[0] === "--version") {
    const { version } = createRequire(import.meta.url)("../package.json") as { version: string };
    console.log(version);
    return;
  }
  const [command, ...rest] = args;
  if (
    !command ||
    command === "help" ||
    args.includes("--help") ||
    args.includes("-h")
  ) {
    console.log(help);
    return;
  }
  const allowed: Record<string, string[]> = {
    list: ["field"],
    export: ["field", "out"],
    verify: [],
    multiply: [],
    search: [
      "field",
      "engine",
      "rank",
      "nodes",
      "out",
      "seed",
      "model",
      "samples",
      "simulations",
      "greedy",
    ],
    train: [
      "field",
      "rank",
      "out",
      "steps",
      "batch",
      "demo",
      "warmup",
      "seed",
      "model",
      "samples",
      "simulations",
      "basis",
    ],
  };
  if (!Object.hasOwn(allowed, command))
    throw new Error(`Unknown command: ${command}. Run alphatensor-ts --help`);
  const options = Object.fromEntries(
    allowed[command].map((k) => [
      k,
      {
        type: (k === "greedy" || k === "basis" ? "boolean" : "string") as
          "boolean" | "string",
      },
    ]),
  );
  const { values, positionals } = parseArgs({
    args: rest,
    options,
    allowPositionals: true,
  });
  const count = command === "list" ? 0 : command === "multiply" ? 3 : 1;
  if (positionals.length !== count)
    throw new Error(`Expected ${count} argument(s) for ${command}`);
  const string = (key: string) => values[key] as string | undefined;
  const number = (key: string, fallback: number, min = 1) =>
    integer(Number(string(key) ?? fallback), key, min);
  const [arg, left, right] = positionals;
  if (command === "verify") {
    const report = verify(algorithmFile(arg));
    print(report);
    if (!report.valid) process.exitCode = 1;
    return;
  }
  if (command === "multiply") {
    print(multiply(algorithmFile(arg), JSON.parse(left), JSON.parse(right)));
    return;
  }
  const path = string("out"),
    modelPath = string("model");
  const model = modelPath
    ? AlphaTensor.load(readFileSync(modelPath))
    : undefined;
  const field = (string("field") ?? model?.config.field ?? "standard") as Field;
  checkField(field);
  if (command === "list") {
    print(listAlgorithms().filter((e) => !values.field || e.field === field));
    return;
  }
  const shape = dimensions(arg);
  if (command === "export") {
    emitAlgorithm(loadAlgorithm(shape, field), path);
    return;
  }
  const limit = number("rank", shape[0] * shape[1] * shape[2]);
  const seed = number("seed", 1, 0);
  const planning = {
    simulations: number("simulations", command === "search" ? 16 : 4),
    samples: number("samples", 8),
  };
  if (command === "search") {
    const engine = string("engine") ?? (model ? "mcts" : "exact");
    if (engine !== "mcts" && engine !== "exact")
      throw new Error("Expected exact or mcts");
    if (
      engine === "exact" &&
      (values.samples || values.simulations || values.greedy || values.seed)
    )
      throw new Error("Sampling options require MCTS");
    if (engine === "mcts" && values.nodes)
      throw new Error("--nodes requires exact search");
    const result = discover(shape, {
      engine,
      field,
      maxRank: limit,
      maxNodes: number("nodes", 2_000_000),
      seed,
      ...planning,
      greedy: !!values.greedy,
      ...(model && { evaluate: model.evaluate }),
    });
    if (result.status !== "solved") {
      print(result);
      process.exitCode = 1;
      return;
    }
    emitAlgorithm(result.algorithm, path);
    return;
  }
  if (!path) throw new Error("Training requires --out model.safetensors");
  const target = matrixMultiplicationTensor(shape, field);
  const net =
    model ??
    new AlphaTensor({
      size: Math.max(...target.shape),
      field,
      seed,
      width: 24,
    });
  const trainer = new Trainer(net, { seed });
  const demo = string("demo");
  if (!demo && values.warmup) throw new Error("--warmup requires --demo");
  let warmup = 0;
  let demonstrations: ReturnType<typeof demonstration> = [];
  if (demo) {
    const data = algorithmFile(demo);
    if (data.field !== field || data.shape.join() !== shape.join())
      throw new Error("Demonstration and target must match");
    demonstrations = demonstration(target, data.factors);
    warmup = number("warmup", 65);
    for (let i = 0; i < warmup; i++) trainer.trainStep(demonstrations);
    trainer.optimizer.lr = 0.0002;
  }
  const steps = number("steps", demo ? 4 : 8);
  const report = trainer.train(target, {
    ...planning,
    steps,
    demonstrations,
    augment: !demo,
    batchSize: number("batch", 4),
    limit,
    changeBasis: !!values.basis,
  });
  writeFileSync(path, net.save());
  print({
    path,
    steps,
    warmup,
    games: report.games,
    solved: report.solved,
    bestRank: report.best?.length ?? null,
    loss: report.losses.at(-1),
  });
}

try {
  main(process.argv.slice(2));
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 2;
}
