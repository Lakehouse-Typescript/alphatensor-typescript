import test from "node:test";
import assert from "node:assert/strict";
import {
  canonical,
  compile,
  compose,
  discover,
  isZero,
  liftSigns,
  matrixMultiplicationTensor,
  multiply,
  reconstruct,
  schoolbook,
  subtract,
  tensor,
  verify,
  verifyTensor,
} from "alphatensor-typescript";
import { listAlgorithms, loadAlgorithm } from "alphatensor-typescript/catalog";

test("rectangular multiplication indexes transposed output and returns conventional rows", () => {
  const t = matrixMultiplicationTensor([2, 3, 4]);
  assert.deepEqual(t.shape, [6, 12, 8]);
  assert.equal(
    t.data.reduce((a, b) => a + b),
    24,
  );
  assert.equal(t.data[(5 * 12 + 11) * 8 + 7], 1);
  const a = schoolbook([2, 3, 4]);
  assert.deepEqual(reconstruct(t.shape, t.field, a.factors), t);
  assert.deepEqual(
    multiply(
      a,
      [
        [1, 2, 3],
        [-1, 0, 1],
      ],
      [
        [1, 2, 3, 4],
        [5, 6, 7, 8],
        [9, 10, 11, 12],
      ],
    ),
    [
      [38, 44, 50, 56],
      [8, 8, 8, 8],
    ],
  );
  assert.equal(verify(a).valid, true);
});

test("compiled products accept strided matrix views and typed rows", () => {
  const product = compile(schoolbook([2, 3, 1]));
  const matrix = {
    shape: [2, 3],
    storage: [1, 4, 2, 5, 3, 6],
    get(i, j) {
      return this.storage[2 * j + i];
    },
  };
  const column = [Float64Array.of(1), Float32Array.of(2), Int32Array.of(3)];
  assert.deepEqual(product(matrix, column), [[14], [32]]);
  for (const shape of [[2], [3, 2], [2, 3, 1]]) {
    assert.throws(() => product({ shape, get: assert.fail }, column), /2x3/);
  }
  assert.throws(
    () => product({ shape: [2, 3], get: () => NaN }, column),
    /element/,
  );
});

test("compiled rectangular factors keep their weights across repeated products", () => {
  const algorithm = loadAlgorithm([3, 4, 5]);
  const product = compile(algorithm);
  for (const factor of algorithm.factors)
    for (const vector of factor) vector.fill(0);
  const a = [
    [1, -1, 2, 0],
    [3, 4, 5, 6],
    [-1, 1, 0, 0],
  ];
  const b = Array.from({ length: 4 }, (_, j) =>
    Array.from({ length: 5 }, (_, k) => 5 * j + k),
  );
  for (const shift of [0, 2]) {
    b[0][0] = shift;
    const expected = a.map((row) =>
      b[0].map((_, k) => row.reduce((s, x, j) => s + x * b[j][k], 0)),
    );
    assert.deepEqual(product(a, b), expected);
  }
});

test("verification identifies an omitted monomial and a spurious cross-term", () => {
  const a = schoolbook([2, 2, 2]);
  a.factors.pop();
  assert.deepEqual(verify(a), {
    valid: false,
    rank: 7,
    mismatches: 1,
    firstMismatch: { index: [3, 3, 3], expected: 1, actual: "0" },
  });
  const bad = schoolbook([2, 2, 2]);
  bad.factors[0][0][3] = 1;
  assert.deepEqual(verify(bad).firstMismatch, {
    index: [3, 0, 0],
    expected: 0,
    actual: "1",
  });
  assert.throws(() => compile(bad), /identity/);
});

test("dyadic factors, large cancellation and tiny mistakes use exact arithmetic", () => {
  const scalar = (...xs) => ({
    shape: [1, 1, 1],
    field: "standard",
    factors: xs.map((x) => [[x], [1], [1]]),
  });
  assert.equal(verify(scalar(0.125, 0.5, 0.375)).valid, true);
  assert.equal(verify(scalar(2 ** 60, 1, -(2 ** 60))).valid, true);
  assert.equal(
    verify(scalar(2 ** 60, 2, -(2 ** 60))).firstMismatch.actual,
    "2",
  );
  assert.equal(verify(scalar(1, Number.MIN_VALUE)).valid, false);
  assert.equal(verify(scalar(1.5)).firstMismatch.actual, "3/2");
  assert.equal(
    verifyTensor(tensor([1, 1, 1], "standard", [0]), []).valid,
    true,
  );
});

test("binary arithmetic reduces after subtraction and rejects invalid coefficients", () => {
  const a = tensor([1, 1, 2], "f2", [-3, 4]);
  assert.deepEqual([...a.data], [1, 0]);
  const b = subtract(a, [[1], [1], [1, 1]]);
  assert.deepEqual([...b.data], [0, 1]);
  assert.deepEqual([...a.data], [1, 0]);
  assert(isZero(subtract(b, [[1], [1], [0, 1]])));
  assert.throws(() => subtract(a, [[2], [1], [1, 1]]), /binary/);
  assert.throws(() => subtract(a, [[0], [1], [1, 1]]), /nonzero/);
  assert.throws(() => subtract(a, [[1], [1], [1]]), /length/);
  assert.throws(() => tensor([1, 0, 1], "standard"), /Dimension/);
  assert.throws(() => tensor([1, 1, 1], "other"), /Arithmetic/);
  assert.throws(() => tensor([1, 1, 1], "standard", [0.5]), /integer/);
  assert.throws(() => tensor([1, 1, 1], "standard", []), /length/);
  assert.throws(
    () => subtract(tensor([1, 1, 1], "standard"), [[2 ** 50], [2 ** 20], [1]]),
    /overflow/,
  );
  assert.throws(() => verify({ shape: [1, 1, 1], factors: [] }), /field/);
});

test("catalog is indexed, isolated between calls, and includes published record ranks", () => {
  const entries = listAlgorithms();
  assert.equal(entries.length, 113);
  assert.equal(
    new Set(entries.map((e) => [e.field, ...e.shape].join())).size,
    113,
  );
  entries[0].shape[0] = 0;
  const a = loadAlgorithm([2, 2, 2]);
  a.factors[0][0].fill(0);
  assert.equal(verify(loadAlgorithm([2, 2, 2])).valid, true);
  for (const [shape, field, rank] of [
    [[3, 4, 5], "standard", 47],
    [[4, 4, 4], "f2", 47],
    [[4, 4, 4], "standard", 49],
    [[5, 5, 5], "standard", 98],
    [[5, 5, 5], "f2", 96],
  ]) {
    assert.deepEqual(verify(loadAlgorithm(shape, field)), {
      valid: true,
      rank,
      mismatches: 0,
    });
  }
  assert.throws(() => loadAlgorithm([1, 1, 1]), /No published/);
});

test("compiled products own their linear forms and validate matrix dimensions", () => {
  const a = schoolbook([1, 2, 1], "f2");
  const execute = compile(a);
  a.factors.length = 0;
  assert.deepEqual(execute([[3, -2]], [[3], [4]]), [[1]]);
  assert.throws(() => execute([[1]], [[1], [1]]), /matrix/);
  assert.throws(() => execute([[1, 2]], [[1]]), /matrix/);
  assert.throws(() => execute([[1, 2]], [[0.1], [1]]), /element/);
});

test("changing two signs preserves the rank-one tensor", () => {
  const f = [
    [-2, 1],
    [0, -1],
    [1, -2],
  ];
  assert.deepEqual(canonical(f), [
    [2, -1],
    [0, 1],
    [1, -2],
  ]);
  assert.deepEqual(canonical([[-1], [1], [3]]), [[1], [1], [-3]]);
  assert.deepEqual(
    reconstruct([2, 2, 2], "standard", [f]),
    reconstruct([2, 2, 2], "standard", [canonical(f)]),
  );
});

test("composition preserves exact coefficients across scale and cancellation", () => {
  const scalar = (x) => ({
    shape: [1, 1, 1],
    field: "standard",
    factors: [
      [[x], [1], [1]],
      [[1 - x], [1], [1]],
    ],
  });
  const exact = scalar(1.5);
  assert.equal(verify(compose(exact, exact)).valid, true);
  const large = scalar(2 ** 27 + 1);
  assert.equal(verify(large).valid, true);
  assert.throws(() => compose(large, large), /coefficient/);
  for (const exponent of [600, -600]) {
    const scaled = {
      shape: [1, 1, 1],
      field: "standard",
      factors: [[[2 ** exponent], [2 ** -exponent], [1]]],
    };
    assert.equal(verify(scaled).valid, true);
    assert.throws(() => compose(scaled, scaled), /coefficient/);
    assert.equal(verify(compose(scaled, schoolbook([1, 1, 1]))).valid, true);
  }
});
test("Kronecker composition reindexes blocks for square and rectangular shapes", () => {
  const small = loadAlgorithm([2, 2, 2]);
  const twice = compose(small, small);
  assert.deepEqual(twice.shape, [4, 4, 4]);
  assert.deepEqual(verify(twice), { valid: true, rank: 49, mismatches: 0 });
  const rect = compose(schoolbook([1, 2, 3]), loadAlgorithm([2, 2, 3]));
  assert.deepEqual(rect.shape, [2, 4, 9]);
  assert.equal(verify(rect).valid, true);
  assert.throws(() => compose(small, schoolbook([2, 2, 2], "f2")), /fields/);
});

test("binary support lifts to a signed seven-product identity in standard arithmetic", () => {
  const result = discover([2, 2, 2], { field: "f2", maxRank: 7 });
  const signed = liftSigns(result.algorithm);
  assert(signed.factors.some((f) => f.flat().includes(-1)));
  assert.equal(verify(signed).valid, true);
  assert.deepEqual(
    multiply(
      signed,
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ),
    [
      [19, 22],
      [43, 50],
    ],
  );
  assert.equal(liftSigns(loadAlgorithm([4, 4, 4], "f2")), undefined);
  assert.throws(() => liftSigns(signed), /F2/);
});
