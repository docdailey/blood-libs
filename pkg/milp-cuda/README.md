# milp-cuda

Runs [`milp`](../milp)'s relaxation on an NVIDIA GPU, through [`cuda`](../cuda).

- `milp_cuda.solve_large(m, opt)` is `Model.solve_large` with the relaxation on whichever of the GPU and the processor suits the model. The search after it always uses the processor.
- `milp_cuda.relax_best(m, opt)` does only the relaxation, chosen the same way.
- `milp_cuda.relax(m, opt, wide)` always uses the GPU, in 64 bits if `wide`. On a GB10, 32 bits was faster on every model tried.
- `milp_cuda.relax_on(g, m, opt, wide)` is the same on a GPU you have already opened. Opening one takes about a second on some servers.

Accuracy and bounds are checked in 64 bits on the processor, so rounding can cost time but can't make a bound wrong.

## Install

First let the packages it uses have threads and C code. Add these lines to your `package.blood`:

```blood
grants: [
    Grant { via: ["milp_cuda", "milp"], caps: [.Scheduler] }
    Grant { via: ["milp_cuda", "cuda"], allow_ffi: true }
]
```

Then:

```sh
blood pkg add github:docdailey/blood-libs@v0.3.2 --path pkg/milp-cuda --name milp_cuda --caps Scheduler --allow-ffi
```

To build models yourself, add `milp` too, as in the [main README](../../README.md).
