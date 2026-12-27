// A reproducible imitation and self-play experiment on one small target.
import { writeFileSync } from "node:fs";
import {
  AlphaTensor,
  Trainer,
  Random,
  demonstration,
  exactSearch,
  matrixMultiplicationTensor,
  play,
  verifyTensor,
} from "alphatensor-typescript";

const target = matrixMultiplicationTensor([2, 2, 2], "f2");
const found = exactSearch(target, 7);
if (found.status !== "solved") throw new Error(found.status);
const examples = demonstration(target, found.factors);
const model = new AlphaTensor({ size: 4, field: "f2", width: 24, seed: 1 });
const trainer = new Trainer(model);
const initial = model.loss(examples).total.item();
for (let i = 0; i < 65; i++) trainer.trainStep(examples);
trainer.optimizer.lr = 0.0002;
const report = trainer.train(target, {
  steps: 4,
  limit: 7,
  demonstrations: examples,
  augment: false,
  simulations: 4,
  samples: 8,
  batchSize: 4,
});
const bytes = model.save();
const restored = AlphaTensor.load(bytes);
const final = restored.loss(examples).total.item();
const episode = play(
  target,
  7,
  restored.evaluate,
  { simulations: 16, samples: 8, greedy: true },
  new Random(1),
);
const result = verifyTensor(target, episode.final.history);
console.log({
  initialLoss: initial,
  finalLoss: final,
  trainingGames: report.games,
  solved: report.solved,
  searchNodes: episode.expanded,
  verification: result,
});
if (!episode.solved || !result.valid || final >= initial)
  throw new Error("Learned replay failed");
if (process.argv[2]) writeFileSync(process.argv[2], bytes);
