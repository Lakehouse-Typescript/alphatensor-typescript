# AlphaTensor TypeScript - Find and verify matrix multiplication algorithms

Search for matrix multiplication algorithms and check the result exactly, starting with a 2×2 example that uses seven multiplications. This independent TypeScript implementation of [AlphaTensor](https://doi.org/10.1038/s41586-022-05172-4) combines a trainable transformer, Monte Carlo tree search and an exact verifier.

Node.js 20+ · [Quick start](#quick-start) · [Install from source](#install-from-source) · [CLI](#command-line) · [Features](https://github.com/Lakehouse-Typescript/alphatensor-typescript/blob/main/FEATURES.md) · [Guide](https://github.com/Lakehouse-Typescript/alphatensor-typescript/blob/main/GUIDE.md) · [Ecosystem](https://github.com/Lakehouse-Typescript/lakehouse-ecosystem-docs) · [Apache 2.0](LICENSE)

<a id="try-it-locally"></a>

## Quick start

Run the [discovery example](examples/discover.mjs) from the repository root.

```sh
npm ci
npm run demo
```

For the 2×2 case, `rank: 7` counts the products and `valid: true` confirms the identity. The demo also verifies the published 47-product algorithm for 4×4 matrices over the binary field.

After the demo, save this as `multiply.mjs` in the same directory. Run `node multiply.mjs` to try the algorithm on two matrices.

```ts
import { compile, discover, verify } from "alphatensor-typescript";

const result = discover([2, 2, 2], { maxRank: 7 });
if (result.status === "solved") {
  console.log(verify(result.algorithm));
  // { valid: true, rank: 7, mismatches: 0 }

  const multiply = compile(result.algorithm);
  console.log(multiply([[1, 2], [3, 4]], [[5, 6], [7, 8]]));
  // [[19, 22], [43, 50]]
}
```

Run `npm run demo:train` to train a policy from a discovered solution. The [algorithm guide](GUIDE.md) covers search methods and the catalog of 113 published factorizations.

## Verification and attribution

Run `npm run reference` to check all published coefficients and compare 339 matrix products with conventional multiplication.

The scientific reference is Fawzi et al., [Discovering faster matrix multiplication algorithms with reinforcement learning](https://doi.org/10.1038/s41586-022-05172-4), Nature 610, 47–53 (2022). Code is available under [Apache 2.0](LICENSE). The published data carries [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [NOTICE](NOTICE) for attribution and the data conversion.

## Command line

After `npm run build`, use `node dist/cli.js --help` for options or `node dist/cli.js --version` to check the version. The installed command is `alphatensor-ts`.

Run `node dist/cli.js list --field f2` to see the available binary-field algorithms. Compare the product count for each matrix shape with the counts in the discovery example.

[Training example](examples/train.mjs) · [TypeScript usage](examples/usage.ts) · [Verification guide](reference/README.md)

## Install from source

### Run the local CLI

After `npm install` and `npm run build` in the repository root, use these commands to see the options and version for `alphatensor-ts`.

```sh
npm run --silent cli -- --help
npm run --silent cli -- --version
```

### Test the npm archive

Pack the checkout and install the archive in a temporary project. The final command prints the version of `alphatensor-ts` from that project.

```sh
npm install
app=$(mktemp -d)
npm pack --silent --pack-destination "$app"
npm --prefix "$app" install "$app"/*.tgz
"$app/node_modules/.bin/alphatensor-ts" --version
```
