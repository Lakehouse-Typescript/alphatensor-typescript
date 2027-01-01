# Reproducing the checks

[Project overview](../README.md) · [Quick start](../README.md#quick-start) · [CLI](../README.md#command-line) · [Features](../FEATURES.md) · [Guide](../GUIDE.md)

Run the commands from the source checkout with Node.js 20+ after `npm ci` and `npm run build`. The Python comparisons use Python 3.10+ and NumPy. The application and its training loop run entirely in TypeScript.

| Command | What it checks |
| --- | --- |
| `npm run typecheck` | Strict library and example types |
| `npm test` | Tensor arithmetic, exact search, Monte Carlo tree search, augmentation, model gradients, training, checkpoints and CLI |
| `npm run reference` | 113 archived identities, 33,960 rank-one terms, 40,608,928 tensor coefficients, and three independent products per entry |
| `npm run demo:train` | Fit a local solution, mix self-play with replay and synthetic data, reload the checkpoint and solve the target again |
| `python3 reference/network.py` | Compare logits, quantiles and both losses against an independent NumPy float64 implementation |
| `npm run reference:package` | Pack and install into a temporary project, typecheck and execute a consumer, exercise the CLI, and run the bundled example |

The package check uses npm's local cache. To repeat it with the earliest supported dependency, run `npm cache add pytorch-typescript@0.2.0` and `npm run reference:package -- --minimum`.

## Training experiment

The 2×2 example obtains its demonstration from binary subspace search. It trains on each of the seven residuals for 65 full-batch updates at learning rate 0.003, then takes four mixed updates at 0.0002. The experiment uses seed 1, feature width 24, two heads, seven history slots, a single grid block, one decoder block and eight quantiles. The final search uses 16 simulations per move and eight samples per expansion. A fresh process can load the same model and run the search independently.

To generate a separate checkpoint, run `node examples/train.mjs my-model.safetensors`. The measured loss is the sum of the mean policy and value losses on the seven demonstration positions. The result measures imitation and replay on this target.

The small dot-product test starts with randomly initialized weights, a binary multiplication tensor and synthetic examples. It runs four self-play games across eight updates and verifies a two-product decomposition. Both experiments optimize product count. Running time depends on the chosen implementation and hardware.

## Mapping to the research

The [paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9534758/) and its [supplement](https://pmc-oa-opendata.s3.amazonaws.com/PMC9534758.1/41586_2022_5172_MOESM1_ESM.pdf) describe the mathematical game, planning and learning.

| Reference | Implementation |
| --- | --- |
| TensorGame and Methods | Subtract rank-one moves, charge one per move, and charge the sum of residual slice ranks at the move cap |
| Sample-based MCTS | Empirical priors, sign canonicalization, visit-adjusted exploration, state reuse at equal depths, adaptive temperature and value-filtered play |
| A.1–A.3 | Paired grid attention, residual feed-forward layers and cyclic projections |
| A.4–A.6 | Learned token and position embeddings, shifted teacher forcing, causal self-attention and cross-attention |
| A.7–A.11 | Four-layer value head, quantile Huber loss, upper-tail inference and joint policy/value optimization |
| A.12–A.13 | Synthetic factor distributions and reversible triangular basis changes |

The local architecture uses a common width for the torso and decoder, one residual path per attention block, deterministic layers, and a legal-token mask for sampling. The trainer runs synchronously on one CPU process with configurable buffers and freshly sampled synthetic positions. The small binary solver and parity-based sign lifting are independent additions. The solver is tested against breadth-first enumeration on every binary 2×2×2 tensor. The catalog provides separate reference results.

## Rebuild the data

The converter reads [DeepMind's two NumPy archives](https://github.com/google-deepmind/alphatensor/tree/1949163da3bef7e3eb268a3ac015fd1c2dbfc767/algorithms) and checks both SHA-256 digests before loading their object arrays. Run `python3 reference/convert.py` to fetch that revision, or append a local directory containing `factorizations_r.npz` and `factorizations_f2.npz`.

Each source matrix holds one factor vector per column. The converter groups corresponding columns into triples and writes one gzip member per identity. The index records dimensions, arithmetic, rank and the byte range of each member. The output mode follows the original transposed layout. See the project NOTICE for the CC BY 4.0 attribution.
