import {
  canonical,
  matrixMultiplicationTensor,
  type Algorithm,
  type Factor,
} from "./tensor.js";
import { verify } from "./verify.js";

function parity(bits: bigint) {
  let p = 0;
  while (bits) {
    bits &= bits - 1n;
    p ^= 1;
  }
  return p;
}

/**
 * Try to lift a binary matrix identity to standard arithmetic using signs.
 * For a coefficient with n contributing terms, exactly (n - target)/2 must
 * be negative. Its parity gives a linear constraint on individual signs.
 * This is sufficient for up to two terms per coefficient. For larger counts
 * the full verification below checks the proposed assignment.
 */
export function liftSigns(binary: Algorithm): Algorithm | undefined {
  if (binary.field !== "f2" || !verify(binary).valid)
    throw new Error("Expected a valid F2 identity");
  const target = matrixMultiplicationTensor(binary.shape);
  const [, b, c] = target.shape;
  let next = 1n;
  const variables = binary.factors.map((f) =>
    f.map((v) =>
      v.map((x) => {
        if (!x) return 0n;
        const mask = next;
        next <<= 1n;
        return mask;
      }),
    ),
  );
  const cells = new Map<number, { mask: bigint; count: number }>();
  for (const [u, v, w] of variables) {
    for (let i = 0; i < u.length; i++)
      if (u[i])
        for (let j = 0; j < v.length; j++)
          if (v[j])
            for (let k = 0; k < w.length; k++)
              if (w[k]) {
                const id = (i * b + j) * c + k;
                const cell = cells.get(id) ?? { mask: 0n, count: 0 };
                cell.mask ^= u[i] | v[j] | w[k];
                cell.count++;
                cells.set(id, cell);
              }
  }
  const pivots = new Map<bigint, { row: bigint; rhs: number }>();
  for (const [i, { mask, count }] of cells) {
    let row = mask,
      rhs = ((count - target.data[i]) / 2) & 1;
    while (row) {
      const pivot = row & -row;
      const previous = pivots.get(pivot);
      if (!previous) {
        pivots.set(pivot, { row, rhs });
        break;
      }
      row ^= previous.row;
      rhs ^= previous.rhs;
    }
    if (!row && rhs) return;
  }
  let negatives = 0n;
  for (const [bit, { row, rhs }] of [...pivots].sort(([a], [b]) =>
    a > b ? -1 : 1,
  )) {
    if (parity(row & negatives) !== rhs) negatives |= bit;
  }
  const signs = (v: bigint[]) =>
    v.map((bit) => (!bit ? 0 : bit & negatives ? -1 : 1));
  const factors: Factor[] = variables.map(([u, v, w]) =>
    canonical([signs(u), signs(v), signs(w)]),
  );
  const candidate: Algorithm = {
    field: "standard",
    shape: binary.shape,
    factors,
  };
  if (verify(candidate).valid) return candidate;
}
