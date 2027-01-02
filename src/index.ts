export {
  tensor,
  tensorShape,
  matrixMultiplicationTensor,
  schoolbook,
  canonical,
  isZero,
  reconstruct,
  subtract,
} from "./tensor.js";
export type { Shape, Field, Factor, Algorithm, Tensor3 } from "./tensor.js";
export { verify, verifyTensor, type Verification } from "./verify.js";
export {
  compile,
  compose,
  multiply,
  type Matrix,
  type MatrixInput,
  type MatrixView,
} from "./multiply.js";
export { exactSearch, type ExactResult } from "./exact.js";
export {
  fiberActions,
  move,
  score,
  sliceRankBound,
  startGame,
  terminal,
  type GameState,
} from "./game.js";
export { Random } from "./random.js";
export {
  fiberPolicy,
  play,
  type Decision,
  type Episode,
  type Evaluator,
  type MoveStat,
  type Prediction,
  type SearchOptions,
} from "./search.js";
export { ActionCodec } from "./tokens.js";
export {
  AlphaTensor,
  quantileLoss,
  riskValue,
  type Example,
  type NetworkConfig,
  type NetworkOptions,
} from "./model.js";
export {
  augmentedPolicy,
  augmentExample,
  inverse,
  randomBasis,
  signedPermutation,
  transformFactor,
  transformTensor,
  type BasisChange,
  type BasisOperation,
} from "./basis.js";
export {
  demonstration,
  episodeExamples,
  syntheticExample,
  Trainer,
  type LossReport,
  type TrainerOptions,
  type TrainingOptions,
  type TrainingReport,
} from "./train.js";
export { liftSigns } from "./lift.js";
export { discover, type Discovery, type DiscoveryOptions } from "./discover.js";
