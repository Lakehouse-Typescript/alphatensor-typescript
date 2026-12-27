import assert from "node:assert/strict";
import { compile, Random, verify } from "alphatensor-typescript";
import { listAlgorithms, loadAlgorithm } from "alphatensor-typescript/catalog";

const random = new Random(2022);
const matrix = (rows, cols) =>
  Array.from({ length: rows }, () =>
    Array.from({ length: cols }, () => random.int(11) - 5),
  );
const entries = listAlgorithms();
const counts = { standard: 0, f2: 0 };
let terms = 0,
  coefficients = 0,
  products = 0;
for (const { shape, field, rank } of entries) {
  const [m, n, p] = shape;
  const algorithm = loadAlgorithm(shape, field);
  const proof = verify(algorithm);
  assert.deepEqual(
    proof,
    { valid: true, rank, mismatches: 0 },
    JSON.stringify({ shape, field, proof }),
  );
  counts[field]++;
  terms += rank;
  coefficients += (m * n * p) ** 2;
  const execute = compile(algorithm);
  for (let trial = 0; trial < 3; trial++) {
    const left = matrix(m, n),
      right = matrix(n, p);
    const actual = execute(left, right);
    // Independent row-column multiplication also checks the output transpose.
    const expected = left.map((row) =>
      Array.from({ length: p }, (_, k) => {
        const sum = row.reduce((s, a, j) => s + a * right[j][k], 0);
        return field === "f2" ? sum & 1 : sum;
      }),
    );
    assert.deepEqual(actual, expected, JSON.stringify({ shape, field, trial }));
    products++;
  }
}
assert.deepEqual(counts, { standard: 93, f2: 20 });
console.log({ counts, terms, coefficients, products });
