# milp-cuda

Runs [`milp`](../milp)'s relaxation on an NVIDIA GPU, through [`cuda`](../cuda).

- `milp_cuda.solve_large(m, opt)` is `Model.solve_large` with the relaxation on whichever of the GPU and the processor suits the model. The search after it always uses the processor.
- `milp_cuda.relax_best(m, opt)` does only the relaxation, chosen the same way.
- `milp_cuda.relax(m, opt, wide)` always uses the GPU, in 64 bits if `wide`. On a GB10, 32 bits was faster on every model tried.
- `milp_cuda.relax_on(g, m, opt, wide)` is the same on a GPU you have already opened. Opening one takes about a second on some servers.

Accuracy and bounds are checked in 64 bits on the processor, so rounding can cost time but can't make a bound wrong.

## Install

```sh
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/milp --name milp --caps Scheduler
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/cuda --name cuda --allow-ffi
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/milp-cuda --name milp_cuda --caps Scheduler --allow-ffi
```

Then, in `main`:

```blood
let r = provide { std.tasks.PoolTasks, cuda.Driver } { milp_cuda.relax_best(m, milp.RelaxOptions {}) }
```
