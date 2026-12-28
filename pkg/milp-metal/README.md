# milp-metal

Runs [`milp`](../milp)'s relaxation on an Apple GPU, through [`metal`](../metal). macOS only.

- `milp_metal.solve_large(m, opt)` is `Model.solve_large` with the relaxation on whichever of the GPU and the processor suits the model. The search after it always uses the processor.
- `milp_metal.relax_best(m, opt)` does only the relaxation, chosen the same way.
- `milp_metal.relax(m, opt)` always uses the GPU.

The choice comes from `Model.profile()`: small models take less time than the GPU needs to get going. The crossover, about 40,000 coefficients, rows and columns together, was measured on one M3 Ultra; other machines will differ.

The GPU works in 32 bits. Accuracy and bounds are checked in 64 bits on the processor, so rounding can cost time but can't make a bound wrong.
