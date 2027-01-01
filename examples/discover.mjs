// Run `npm run demo` from the repository root.

import { readFileSync } from "node:fs";
import {
  AlphaTensor,
  discover,
  multiply,
  verify,
} from "alphatensor-typescript";
import { loadAlgorithm } from "alphatensor-typescript/catalog";

const shape = [2, 2, 2];
const result = discover(shape, { maxRank: 7 });
if (result.status !== "solved") throw new Error(result.status);
console.log("Independent search with sign lifting", verify(result.algorithm));
console.log(
  "Product",
  multiply(
    result.algorithm,
    [
      [1, 2],
      [3, 4],
    ],
    [
      [5, 6],
      [7, 8],
    ],
  ),
);

const model = AlphaTensor.load(
  readFileSync(new URL("./2x2-f2.safetensors", import.meta.url)),
);
const learned = discover(shape, {
  field: "f2",
  maxRank: 7,
  evaluate: model.evaluate,
  greedy: true,
});
if (learned.status !== "solved") throw new Error(learned.status);
console.log(
  "Tree search with the demonstration-trained model",
  verify(learned.algorithm),
);

const published = loadAlgorithm([4, 4, 4], "f2");
console.log("Published 4x4 over F2", verify(published));
