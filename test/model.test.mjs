import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { torch } from "pytorch-typescript";
import {
  ActionCodec,
  AlphaTensor,
  Random,
  Trainer,
  augmentExample,
  canonical,
  demonstration,
  discover,
  inverse,
  matrixMultiplicationTensor,
  quantileLoss,
  randomBasis,
  reconstruct,
  riskValue,
  schoolbook,
  signedPermutation,
  startGame,
  syntheticExample,
  tensor,
  transformFactor,
  transformTensor,
  verify,
  verifyTensor,
} from "alphatensor-typescript";

const small = { size: 2, width: 8, field: "f2", history: 1 };
const example = () => syntheticExample([2, 2, 2], "f2", 3, new Random(4));

test("basis transforms commute with reconstruction and invert on rectangular tensors", () => {
  for (const field of ["standard", "f2"]) {
    const a = schoolbook([1, 2, 3], field);
    const target = matrixMultiplicationTensor(a.shape, field);
    const rng = new Random(22);
    for (const change of [
      randomBasis(target.shape, rng, 0.9),
      signedPermutation(target.shape, rng),
    ]) {
      const changed = transformTensor(target, change);
      const factors = a.factors.map((f) => transformFactor(f, field, change));
      assert.deepEqual(reconstruct(target.shape, field, factors), changed);
      assert.deepEqual(transformTensor(changed, inverse(change)), target);
      assert.deepEqual(
        factors.map((f) => transformFactor(f, field, inverse(change))),
        a.factors,
      );
    }
    const demos = demonstration(target, a.factors);
    assert.deepEqual(
      demos.map((e) => e.value),
      [-6, -5, -4, -3, -2, -1],
    );
    const last = augmentExample(demos.at(-1), rng);
    assert(verifyTensor(last.state.residual, [last.policy[0].action]).valid);
    assert.equal(last.state.history.length, 5);
  }
});

test("synthetic demonstrations are deterministic, respect their alphabet, and reconstruct at rank one", () => {
  for (const field of ["f2", "standard"]) {
    const a = syntheticExample([3, 4, 2], field, 1, new Random(3));
    assert.deepEqual(a, syntheticExample([3, 4, 2], field, 1, new Random(3)));
    assert(verifyTensor(a.state.residual, [a.policy[0].action]).valid);
    assert.equal(a.value, -1);
    assert(a.policy[0].action.flat().every((x) => Math.abs(x) <= 2));
  }
});

test("token chunks preserve canonical factors, including padded rectangular dimensions", () => {
  const codec = new ActionCodec(5, "standard", 2);
  const f = [[-1, 2, 0], [1], [0, 1, 0, -2, 1]];
  const shape = [3, 1, 5];
  const ids = codec.encode(f, shape);
  assert.equal(ids.length, 9);
  assert.deepEqual(codec.decode(ids, shape), canonical(f));
  assert.throws(() => codec.decode(ids.slice(1), shape), /number/);
  assert.throws(() => codec.decode(Array(9).fill(0), shape), /token/);
  assert.throws(() => codec.encode([[3], [1], [1]], [1, 1, 1]), /alphabet/);
  assert.throws(() => new ActionCodec(6, "standard", 6), /vocabulary/);
});

test("autoregressive tokens cannot see the future and value predictions are independent of the action", () => {
  const model = new AlphaTensor({ ...small, policyLayers: 2 });
  const state = startGame(tensor([2, 2, 2], "f2", [1, 0, 1, 0, 0, 0, 0, 0]), 3);
  const a = [
      [1, 0],
      [0, 1],
      [0, 1],
    ],
    b = [
      [0, 1],
      [1, 0],
      [1, 0],
    ];
  const { logits, quantiles } = model.teacherForce([state, state], [a, b]);
  assert.deepEqual(logits.shape, [2, 3, 4]);
  assert.deepEqual(
    logits.select(1, 0).select(0, 0).data,
    logits.select(1, 0).select(0, 1).data,
  );
  assert.deepEqual(quantiles.select(0, 0).data, quantiles.select(0, 1).data);
  assert.notDeepEqual(
    logits.select(1, 1).select(0, 0).data,
    logits.select(1, 1).select(0, 1).data,
  );
  assert.deepEqual(
    [...quantiles.select(0, 0).data],
    model.predict(state, 2).quantiles,
  );
});

test("legal sampling handles partial chunks, canonical signs and padded modes", () => {
  for (const field of ["standard", "f2"]) {
    const model = new AlphaTensor({
      size: 4,
      width: 8,
      tokenWidth: 2,
      history: 0,
      field,
    });
    const state = startGame(matrixMultiplicationTensor([1, 3, 1], field), 3);
    const { actions, logProbabilities } = model.predict(
      state,
      8,
      new Random(43),
    );
    for (const f of actions) {
      assert.deepEqual(
        f.map((v) => v.length),
        [3, 3, 1],
      );
      assert.deepEqual(f, canonical(f));
      assert(f.every((v) => v.some(Boolean)));
    }
    assert(logProbabilities.every((p) => Number.isFinite(p) && p <= 0));
  }
});

test("quantile Huber loss and risk-seeking tail match hand calculations", () => {
  const q = torch.tensor([
    [0, 0],
    [2, 2],
  ]);
  const errors = quantileLoss(q, torch.tensor([2, 1]));
  assert.deepEqual([...errors.data], [0.75, 0.25]);
  assert.equal(riskValue([-8, -7, -6, -5, -4, -3, -2, -1]), -1.5);
  assert.throws(() => riskValue([]), /range/);
});

test("visit-weighted cross entropy equals the weighted sum of teacher-forced losses", () => {
  const model = new AlphaTensor(small);
  const first = example();
  const second = {
    ...first,
    policy: [
      {
        action: [
          [1, 1],
          [1, 0],
          [0, 1],
        ],
        probability: 1,
      },
    ],
  };
  const mixed = {
    ...first,
    policy: [
      { ...first.policy[0], probability: 0.7 },
      { ...second.policy[0], probability: 0.3 },
    ],
  };
  const expected =
    0.7 * model.loss([first]).total.item() +
    0.3 * model.loss([second]).total.item();
  assert(Math.abs(model.loss([mixed]).total.item() - expected) < 1e-5);
  assert.throws(() => model.loss([{ ...first, policy: [] }]), /probabilities/);
});

test("gradients reach every layer and match a torso finite difference", () => {
  const model = new AlphaTensor(small),
    batch = [example()];
  const loss = model.loss(batch);
  loss.total.backward();
  for (const [name, p] of model.network.namedParameters()) {
    assert(p.grad && p.grad.data.every(Number.isFinite), name);
  }
  const p = new Map(model.network.namedParameters()).get("uv.weight");
  const grad = p.grad.data;
  const i = grad.reduce(
    (best, g, k) => (Math.abs(g) > Math.abs(grad[best]) ? k : best),
    0,
  );
  assert(Math.abs(grad[i]) > 1e-4);
  const initial = p.detach();
  const at = (epsilon) => {
    const data = initial.data;
    data[i] += epsilon;
    p.copy_(torch.tensor(data).reshape(initial.shape));
    return torch.noGrad(() => model.loss(batch).total.item());
  };
  const numerical = (at(0.001) - at(-0.001)) / 0.002;
  assert(Math.abs(numerical - grad[i]) < 0.002, `${numerical} vs ${grad[i]}`);
});

test("training reduces loss with a reproducible checkpoint and caller-owned random state", () => {
  const prev = torch.getRngState();
  const model = new AlphaTensor(small);
  assert.equal(torch.getRngState(), prev);
  const trainer = new Trainer(model, { learningRate: 0.009 });
  const batch = [example()];
  const before = model.loss(batch).total.item();
  for (let i = 0; i < 20; i++) trainer.trainStep(batch);
  const after = model.loss(batch).total.item();
  assert(after < before / 2, `${after} vs ${before}`);
  const restored = AlphaTensor.load(model.save());
  assert.deepEqual(restored.config, model.config);
  assert.deepEqual(
    restored.predict(batch[0].state, 3),
    model.predict(batch[0].state, 3),
  );
  assert.throws(() => AlphaTensor.load(model.save().slice(0, -10)));
  assert.throws(() => new AlphaTensor({ ...small, width: 7 }), /divisible/);
});

test("fresh self-play and synthetic updates solve a two-term dot product", () => {
  const shape = [1, 2, 1];
  const target = matrixMultiplicationTensor(shape, "f2");
  const model = new AlphaTensor(small);
  const trainer = new Trainer(model, { capacity: 2, bestCapacity: 1 });
  const report = trainer.train(target, {
    steps: 8,
    limit: 2,
    samples: 12,
    simulations: 16,
    batchSize: 4,
    playEvery: 2,
  });
  assert.equal(report.games, 4);
  assert(report.solved > 0);
  assert.equal(report.losses.length, 8);
  assert(verifyTensor(target, report.best).valid);
  assert(report.losses.every((l) => Number.isFinite(l.gradientNorm)));
  const solution = discover(shape, {
    field: "f2",
    maxRank: 2,
    evaluate: model.evaluate,
    samples: 12,
    simulations: 16,
    greedy: true,
  });
  assert.equal(solution.status, "solved");
  assert.equal(verify(solution.algorithm).rank, 2);
});

test("the packaged demonstration-trained checkpoint reproduces a seven-step trajectory", () => {
  const model = AlphaTensor.load(
    readFileSync(new URL("../examples/2x2-f2.safetensors", import.meta.url)),
  );
  const result = discover([2, 2, 2], {
    field: "f2",
    maxRank: 7,
    evaluate: model.evaluate,
    greedy: true,
  });
  assert.equal(result.engine, "mcts");
  assert.equal(result.status, "solved");
  assert.deepEqual(verify(result.algorithm), {
    valid: true,
    rank: 7,
    mismatches: 0,
  });
});
