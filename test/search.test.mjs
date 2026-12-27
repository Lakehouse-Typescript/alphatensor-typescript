import test from "node:test";
import assert from "node:assert/strict";
import {
  Random,
  compile,
  discover,
  episodeExamples,
  exactSearch,
  fiberPolicy,
  matrixMultiplicationTensor,
  move,
  play,
  score,
  sliceRankBound,
  startGame,
  tensor,
  terminal,
  verify,
  verifyTensor,
} from "alphatensor-typescript";

test("small F2 search agrees with breadth-first enumeration of all 256 two-by-two-by-two tensors", () => {
  const vectors = [
    [0, 1],
    [1, 0],
    [1, 1],
  ];
  const masks = [];
  for (const u of vectors)
    for (const v of vectors)
      for (const w of vectors) {
        let mask = 0;
        for (const x of u)
          for (const y of v)
            for (const z of w) mask = (mask << 1) | (x * y * z);
        masks.push(mask);
      }
  const distances = new Map([[0, 0]]);
  for (const [bits, d] of distances)
    for (const mask of masks)
      if (!distances.has(bits ^ mask)) distances.set(bits ^ mask, d + 1);
  assert.equal(distances.size, 256);
  for (const [bits, d] of distances) {
    const t = tensor(
      [2, 2, 2],
      "f2",
      Array.from({ length: 8 }, (_, i) => (bits >>> i) & 1),
    );
    const solution = exactSearch(t, 4);
    assert.equal(solution.status, "solved");
    assert.equal(solution.lowerBound, d);
    assert.equal(solution.factors.length, d);
    assert.equal(verifyTensor(t, solution.factors).valid, true);
    assert(sliceRankBound(t) >= d);
  }
});

test("bounded search distinguishes a node limit, rank exhaustion, and a verified solution", () => {
  const t = matrixMultiplicationTensor([2, 2, 2], "f2");
  assert.equal(exactSearch(t, 7, 1).status, "budget");
  assert.equal(exactSearch(t, 3).lowerBound, 4);
  const six = exactSearch(t, 6);
  assert.equal(six.status, "exhausted");
  assert.equal(six.lowerBound, 7);
  const seven = discover([2, 2, 2], { maxRank: 7 });
  assert.equal(seven.status, "solved");
  assert.equal(verify(seven.algorithm).rank, 7);
  assert.throws(
    () => exactSearch(matrixMultiplicationTensor([2, 2, 2]), 7),
    /F2/,
  );
  assert.throws(
    () => exactSearch(matrixMultiplicationTensor([3, 3, 3], "f2"), 23),
    /requires/,
  );
});

test("the discovered binary identity multiplies every pair of 2x2 binary matrices", () => {
  const result = discover([2, 2, 2], { field: "f2", maxRank: 7 });
  const multiply = compile(result.algorithm);
  const matrices = Array.from({ length: 16 }, (_, x) => [
    [x & 1, (x >> 1) & 1],
    [(x >> 2) & 1, (x >> 3) & 1],
  ]);
  for (const a of matrices)
    for (const b of matrices) {
      const expected = a.map(([x, y]) => [
        (x * b[0][0]) ^ (y * b[1][0]),
        (x * b[0][1]) ^ (y * b[1][1]),
      ]);
      assert.deepEqual(multiply(a, b), expected);
    }
});

test("slice penalty uses the selected field and includes the last move cost", () => {
  const rows = [1, 1, 0, 1, 0, 1, 0, 1, 1];
  assert.equal(sliceRankBound(tensor([1, 3, 3], "standard", rows)), 3);
  assert.equal(sliceRankBound(tensor([1, 3, 3], "f2", rows)), 2);
  const t = matrixMultiplicationTensor([2, 2, 2]);
  const start = startGame(t, 1);
  assert.throws(() => score(start), /finished/);
  const end = move(start, fiberPolicy(start).actions[0]);
  assert.equal(score(end), -8);
  assert(terminal(end));
  assert.throws(() => move(end, end.history[0]), /ended/);
  assert.equal(
    discover([2, 2, 2], { engine: "mcts", maxRank: 1 }).status,
    "move-limit",
  );
});

test("MCTS merges sign equivalents, backs up costs and keeps normalized visit targets", () => {
  const t = tensor([1, 1, 2], "standard", [1, 1]);
  const one = [[1], [1], [1, 0]],
    equivalent = [[-1], [1], [-1, 0]],
    both = [[1], [1], [1, 1]];
  const evaluate = (state) =>
    state.history.length
      ? fiberPolicy(state)
      : { value: -2, actions: [one, equivalent, both] };
  const episode = play(t, 2, evaluate, {
    simulations: 50,
    greedy: true,
    visitThreshold: 5,
  });
  assert(episode.solved);
  assert.equal(episode.reward, -1);
  const [first] = episode.decisions;
  assert.equal(first.policy.length, 2);
  assert.equal(first.policy[0].prior, 2 / 3);
  assert.equal(first.policy[1].value, -1);
  assert.equal(first.policy[0].value, -2);
  assert.equal(first.policy[0].visits + first.policy[1].visits, 50);
  assert(
    Math.abs(first.policy[0].probability + first.policy[1].probability - 1) <
      1e-12,
  );
  assert(first.policy[0].probability > first.policy[0].visits / 50);
  assert.equal(episodeExamples(episode)[0].value, -1);
});

test("MCTS reuses transpositions, accounts for incomplete games, and is seed reproducible", () => {
  const target = matrixMultiplicationTensor([2, 2, 2]);
  const run = () =>
    play(target, 8, fiberPolicy, { simulations: 14 }, new Random(12));
  const a = run();
  assert.deepEqual(a, run());
  assert(a.transpositions > 0);
  assert.equal(a.reward, -8);
  assert.equal(verifyTensor(target, a.final.history).valid, true);
  const partial = play(target, 2, fiberPolicy, { simulations: 3 });
  assert.equal(partial.solved, false);
  assert.deepEqual(
    episodeExamples(partial).map((e) => e.value),
    [-8, -7],
  );
  assert.throws(
    () => play(target, 2, () => ({ value: 0, actions: [] })),
    /samples/,
  );
});
