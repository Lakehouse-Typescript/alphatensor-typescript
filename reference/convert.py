"""Rebuild the catalog from the two pinned upstream NumPy archives."""
import gzip
import hashlib
import io
import json
import pathlib
import sys
import urllib.request

import numpy as np

COMMIT = "1949163da3bef7e3eb268a3ac015fd1c2dbfc767"
BASE = f"https://raw.githubusercontent.com/google-deepmind/alphatensor/{COMMIT}/algorithms/"
HASHES = {
    "r": "4d59571a2537a9472e8229176d5ebe2925f3e041ad403c095b41853026caec33",
    "f2": "70f09f349d8d2874ef0e0e089459c7320f5aa3eef277df5ffa67f573709db2da",
}
DATA = pathlib.Path(__file__).resolve().parents[1] / "data"


def read_archive(name, digest):
    filename = f"factorizations_{name}.npz"
    if len(sys.argv) == 2:
        raw = (pathlib.Path(sys.argv[1]) / filename).read_bytes()
    else:
        with urllib.request.urlopen(BASE + filename, timeout=60) as stream:
            raw = stream.read()
    # Rectangular entries are NumPy object arrays. Check the exact published
    # bytes before allowing NumPy to deserialize them.
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {filename}")
    return np.load(io.BytesIO(raw), allow_pickle=True)


def compact(matrix):
    if np.equal(matrix, np.trunc(matrix)).all():
        matrix = matrix.astype(np.int64)
    return matrix.T.tolist()


def main():
    index, data = [], bytearray()
    for name, digest in HASHES.items():
        with read_archive(name, digest) as archive:
            for key in archive.files:
                dims = list(map(int, key.split(",")))
                u, v, w = archive[key]
                factors = list(zip(*map(compact, (u, v, w)), strict=True))
                packed = gzip.compress(json.dumps(factors, separators=(",", ":")).encode(), mtime=0)
                index.append(dict(shape=dims, field="standard" if name == "r" else "f2",
                                  rank=len(factors), offset=len(data), length=len(packed)))
                data.extend(packed)
    (DATA / "factors.json.gz").write_bytes(data)
    (DATA / "index.json").write_text("[\n" + ",\n".join(json.dumps(x) for x in index) + "\n]\n")
    print(f"Packed {len(index)} factorizations in {len(data)} bytes")


if __name__ == "__main__":
    main()
