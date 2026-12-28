# Benchmarks

Measured on 28 December 2026. All problems are made up; [`pkg/milp/bench/large.py`](pkg/milp/bench/large.py) writes them. `fac` is choosing sites and assigning customers, `tr` is shipping from many places to many others, and `cov` is choosing sets that cover everything.

| Problem | Constraints | Variables | Coefficients | Whole variables |
|---|---|---|---|---|
| `cov-m` | 1,000 | 8,000 | 33,992 | all |
| `tr-m` | 1,050 | 50,000 | 100,000 | none |
| `fac-m` | 33,150 | 30,150 | 120,150 | all |
| `cov-l` | 4,000 | 40,000 | 327,981 | all |
| `tr-l` | 2,700 | 500,000 | 1,000,000 | none |
| `tr-xl` | 2,500 | 1,500,000 | 3,000,000 | none |
| `cov-xl` | 20,000 | 300,000 | 3,000,000 | none |

## Relaxation on four GPUs

Seconds to solve the problem without its whole-number rule to a relative error of 1e-6, with `milp_metal.relax` or `milp_cuda.relax` in 32 bits. This includes preparing the model and starting the GPU, but not reading the file. Median of three runs; the first is often slower.

| Problem | M3 Ultra, 80 cores | M5 Max, 40 cores | GB10 (DGX Spark class) | RTX PRO 4500 Blackwell |
|---|---|---|---|---|
| `cov-m` | 0.48 | 0.28 | **0.25** | **0.25** |
| `tr-m` | 0.11 | **0.09** | 0.12 | 0.13 |
| `fac-m` | 0.94 | 0.57 | 0.54 | **0.49** |
| `cov-l` | 0.89 | 0.64 | 0.73 | **0.57** |
| `tr-l` | 0.35 | **0.29** | 0.43 | 0.31 |
| `tr-xl` | **0.46** | 0.48 | 1.15 | 0.59 |
| `cov-xl` | 4.15 | 4.48 | 9.27 | **3.80** |

How many steps a problem takes changed by up to half with small changes to the method, so don't read much into one problem.

Each machine also had an idle language model loaded. On the M3 Ultra, unloading it made no measurable difference.

## Relaxation against cuOpt

NVIDIA cuOpt 26.10.1 on the same GB10. Seconds, median of up to three runs. cuOpt's are the times it reports itself. Tolerances were 1e-6 for both, though the two don't define error in quite the same way. The PDLP column, the method closest to ours, takes the faster of cuOpt's 32-bit and default precision for each problem.

| Problem | `milp_cuda` | cuOpt, PDLP only | cuOpt, choosing its own method |
|---|---|---|---|
| `cov-m` | 0.25 | 0.48 | **0.15** |
| `tr-m` | 0.12 | 0.21 | **0.11** |
| `fac-m` | **0.54** | 1.27 | 1.76 |
| `cov-l` | **0.73** | 0.85 | 3.14 |
| `tr-l` | **0.43** | 1.56 | 1.66 |
| `tr-xl` | **1.15** | 1.28 | 1.70 |
| `cov-xl` | **9.27** | 10.50 | over 30 |

## Whole-number problems against cuOpt

Best answer after 8 seconds on the GB10, lower is better. One run each.

| Problem | `milp_cuda.solve_large` | cuOpt |
|---|---|---|
| `fac-s` | **10,725.75** | 11,300.57 |
| `fac-m` | **39,264.16** | 44,839.67 |
| `cov-l` | **961** | 1,144 |
| `cov-m` | 574 | **573**, proved best |

## Where others are better

- HiGHS, a free solver for ordinary processors, solved `tr-m` in 0.06 s and `tr-l` in 0.64 s on the M3 Ultra, exactly. The GPU engine there took 0.11 s and 0.35 s, to 1e-6. HiGHS didn't finish `cov-xl` in 75 seconds, by simplex or interior point.
- cuOpt proved the best answer to `cov-m`; `solve_large` didn't.
- Below about 40,000 coefficients, variables and constraints together, the processor beats the GPU, so `solve_large` in both GPU packages uses it.

These are a few problems of three kinds with short limits. They don't show how the solvers compare in general.
