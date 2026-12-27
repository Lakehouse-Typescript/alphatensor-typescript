"""Independent float64 check of the three grids, decoder, value head and losses."""
import json
from pathlib import Path
import subprocess

import numpy as np


fixture = Path(__file__).with_suffix(".mjs")
case = json.loads(subprocess.check_output(["node", fixture]))
weights = {k: np.asarray(v) for k, v in case["weights"].items()}
cfg = case["config"]
size, width, heads = cfg["size"], cfg["width"], cfg["heads"]


def linear(x, name):
    return x @ weights[name + ".weight"].T + weights[name + ".bias"]


def norm(x, name):
    centered = x - x.mean(axis=-1, keepdims=True)
    scales = np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)
    return centered / scales * weights[name + ".weight"] + weights[name + ".bias"]


def softmax(x):
    exp = np.exp(x - x.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


def attention(x, source, name, causal=False):
    def split(a):
        return a.reshape(len(a), heads, width // heads)

    q = split(linear(norm(x, name + ".queryNorm"), name + ".q"))
    context = norm(source, name + ".sourceNorm")
    k, v = (split(linear(context, name + key)) for key in (".k", ".v"))
    scores = np.einsum("ihd,jhd->hij", q, k) / np.sqrt(width // heads)
    if causal:
        scores[:, np.triu_indices(len(x), k=1)[0], np.triu_indices(len(x), k=1)[1]] = -np.inf
    out = np.einsum("hij,jhd->ihd", softmax(scores), v)
    x = x + linear(out.reshape(x.shape), name + ".output")
    z = linear(norm(x, name + ".dense.0"), name + ".dense.1")
    gelu = 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))
    return x + linear(gelu, name + ".dense.3")


def forward(residual, past, action):
    x = np.zeros((size, size, size, cfg["history"] + 1))
    region = tuple(slice(n) for n in case["shape"])
    x[region + (0,)] = np.reshape(residual, case["shape"])
    for h, factor in enumerate(reversed(past[-cfg["history"]:]), start=1):
        x[region + (h,)] = np.einsum("i,j,k->ijk", *factor)
    scalars = linear(np.array([len(past)]), "scalar").reshape(3, size, size, 1)
    grids = []
    for s, name, axes in zip(scalars, ("uv", "wu", "vw"), ((0, 1, 2), (2, 0, 1), (1, 2, 0))):
        fibers = x.transpose(*axes, 3).reshape(size, size, -1)
        grids.append(linear(np.concatenate([fibers, s], axis=-1), name))
    for layer in range(cfg["torsoLayers"]):
        for i, j, key in [(0, 1, "uv"), (2, 0, "vw"), (1, 2, "wu")]:
            for row in range(size):
                pair = np.vstack([grids[i][row], grids[j][:, row]])
                y = attention(pair, pair, f"modes.{layer}.{key}")
                grids[i][row], grids[j][:, row] = np.split(y, 2)
    memory = np.stack(grids, axis=1).reshape(-1, width)
    tokens = []
    for v in action:
        digits = [[0, 1, -1, 2, -2].index(d) for d in v] + [0] * (size - len(v))
        tokens.extend(a + 5 * b for a, b in zip(digits[::2], digits[1::2]))
    x = weights["tokens.weight"][[25] + tokens[:-1]] + weights["positions"]
    for layer in range(cfg["policyLayers"]):
        x = attention(x, x, f"decoder.{layer}.self", True)
        x = attention(x, memory, f"decoder.{layer}.cross")
    logits = linear(np.maximum(x, 0), "logits")
    q = x[0]
    for layer in [0, 2, 4]:
        q = np.maximum(linear(q, f"value.{layer}"), 0)
    q = linear(q, "value.6")
    ce = -np.log(softmax(logits)[np.arange(len(tokens)), tokens]).sum()
    return logits, q, ce


samples = [forward(*inputs) for inputs in zip(case["residuals"], case["histories"], case["actions"])]
logits, q, policy = map(np.stack, zip(*samples))
error = np.asarray(case["returns"])[:, None] - q
tau = (np.arange(q.shape[-1]) + 0.5) / q.shape[-1]
huber = np.where(np.abs(error) < 1, error**2 / 2, np.abs(error) - 0.5)
value = (huber * np.abs(tau - (error < 0))).mean()
for name, expected in dict(logits=logits, quantiles=q, policy=policy.mean(), value=value).items():
    observed = np.asarray(case["actual"][name])
    np.testing.assert_allclose(observed, expected, atol=1e-5, rtol=1e-5)
    print(f"{name} maximum absolute error {np.abs(observed - expected).max():.3g}")
