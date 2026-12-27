import {
  AlphaTensor,
  Trainer,
  compile,
  discover,
  matrixMultiplicationTensor,
  type Shape,
} from "alphatensor-typescript";
import { loadAlgorithm } from "alphatensor-typescript/catalog";

const dimensions: Shape = [2, 2, 2];
const result = discover(dimensions, { field: "standard", maxRank: 7 });
if (result.status === "solved") {
  const multiply = compile(result.algorithm);
  console.log(
    multiply(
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
}
const published = loadAlgorithm([4, 4, 4], "f2");
console.log(published.factors.length);

const model = new AlphaTensor({ size: 4, field: "f2" });
const trainer = new Trainer(model);
const report = trainer.train(matrixMultiplicationTensor(dimensions, "f2"), {
  limit: 8,
  steps: 2,
});
console.log(report.losses);
