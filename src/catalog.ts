import { readFileSync } from "node:fs";
import { gunzipSync } from "node:zlib";
import {
  checkField,
  checkShape,
  type Algorithm,
  type Field,
  type Shape,
} from "./tensor.js";

export interface CatalogEntry {
  readonly shape: Shape;
  readonly field: Field;
  readonly rank: number;
}

interface RecordIndex extends CatalogEntry {
  offset: number;
  length: number;
}

const index: RecordIndex[] = JSON.parse(
  readFileSync(new URL("../data/index.json", import.meta.url), "utf8"),
);
let archive: Buffer | undefined;

export function listAlgorithms(): CatalogEntry[] {
  return index.map(({ shape, field, rank }) => ({
    shape: [...shape],
    field,
    rank,
  }));
}

/** Each entry is a separate gzip member, so only the requested factors are decoded. */
export function loadAlgorithm(
  shape: Shape,
  field: Field = "standard",
): Algorithm {
  checkShape(shape);
  checkField(field);
  const record = index.find(
    (r) => r.field === field && r.shape.every((n, i) => n === shape[i]),
  );
  if (!record)
    throw new RangeError(
      `No published ${field} factorization for ${shape.join("x")}`,
    );
  archive ??= readFileSync(new URL("../data/factors.json.gz", import.meta.url));
  const { offset, length } = record;
  const factors = JSON.parse(
    gunzipSync(archive.subarray(offset, offset + length)).toString("utf8"),
  );
  if (factors.length !== record.rank)
    throw new Error("Unexpected catalog rank");
  return { shape: [...shape], field, factors };
}
