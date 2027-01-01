# AlphaTensor features

[Project overview](README.md) · [Quick start](README.md#quick-start) · [CLI](README.md#command-line) · [Guide](GUIDE.md)

## Find a multiplication algorithm

- Use [exact search or Monte Carlo tree search](GUIDE.md#choose-a-search-method) to factor a matrix multiplication tensor.
- Follow the [discovery example](examples/discover.mjs) to find a seven-product algorithm for 2×2 matrices and verify its coefficients.

## Multiply matrices

- Choose ordinary arithmetic or arithmetic modulo two from the [catalog of 113 identities](GUIDE.md#use-the-published-catalog).
- Use `compile` to reuse a verified algorithm. [Compose two 2×2 algorithms](GUIDE.md#reuse-a-block-algorithm) to multiply 4×4 matrices in 49 products.

## Train a search policy

- Learn from demonstrations and self-play with the [training example](examples/train.mjs).
- Save the model in SafeTensors format and [run another search](GUIDE.md#command-line) with the learned weights.
