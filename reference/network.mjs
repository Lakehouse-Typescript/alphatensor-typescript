// Export a small rectangular case for an independent float64 forward pass.
import {
  AlphaTensor,
  demonstration,
  matrixMultiplicationTensor,
  schoolbook,
} from "alphatensor-typescript";

const shape = [1, 2, 2];
const model = new AlphaTensor({
  size: 4,
  field: "standard",
  width: 12,
  heads: 3,
  history: 2,
  seed: 123,
  torsoLayers: 2,
  policyLayers: 2,
});
const game = demonstration(
  matrixMultiplicationTensor(shape),
  schoolbook(shape).factors,
);
const examples = [game[0], game[2], game[3]];
const states = examples.map((e) => e.state);
const actions = examples.map((e) => e.policy[0].action);
const { logits, quantiles } = model.teacherForce(states, actions);
const { policy, value } = model.loss(examples);

console.log(
  JSON.stringify({
    config: model.config,
    weights: Object.fromEntries(
      Object.entries(model.network.stateDict()).map(([k, t]) => [
        k,
        t.toArray(),
      ]),
    ),
    shape: states[0].residual.shape,
    residuals: states.map((s) => Array.from(s.residual.data)),
    histories: states.map((s) => s.history),
    actions,
    returns: examples.map((e) => e.value),
    actual: {
      logits: logits.toArray(),
      quantiles: quantiles.toArray(),
      policy: policy.item(),
      value: value.item(),
    },
  }),
);
