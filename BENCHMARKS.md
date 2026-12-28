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
| `cov-m` | 0.36 | **0.21** | **0.21** | **0.21** |
| `tr-m` | 0.12 | **0.09** | 0.12 | 0.14 |
| `fac-m` | 0.68 | 0.42 | 0.43 | **0.40** |
| `cov-l` | 0.96 | 0.65 | 0.73 | **0.58** |
| `tr-l` | 0.42 | **0.35** | 0.57 | **0.35** |
| `tr-xl` | **0.46** | 0.47 | 1.18 | 0.58 |

None solved `cov-xl` in 5 seconds. The steps each managed show the speed on a problem limited by memory: RTX PRO 4500 49,428, M3 Ultra 45,691, M5 Max 35,793, GB10 14,541.

Each machine also had an idle language model loaded. On the M3 Ultra, unloading it made no measurable difference.

## Relaxation against cuOpt

NVIDIA cuOpt 26.10.1 on the same GB10. Seconds, median of three runs. cuOpt's are the times it reports itself. Tolerances were 1e-6 for both, though the two don't define error in quite the same way.

| Problem | `milp_cuda` | cuOpt, PDLP only | cuOpt, choosing its own method |
|---|---|---|---|
| `cov-m` | 0.21 | 0.48 | **0.15** |
| `tr-m` | 0.12 | 0.25 | **0.11** |
| `fac-m` | **0.43** | 1.27 | 1.76 |
| `cov-l` | **0.73** | 1.12 | 3.14 |
| `tr-l` | **0.57** | 1.56 | 1.66 |

## Whole-number problems against cuOpt

Best answer after 8 seconds on the GB10, lower is better. One run each, with the version just before preparation was made parallel.

| Problem | `milp_cuda.solve_large` | cuOpt |
|---|---|---|
| `fac-s` | **10,725.75** | 11,300.57 |
| `fac-m` | **39,407.53** | 44,839.67 |
| `cov-l` | **964** | 1,144 |
| `cov-m` | 575 | **573**, proved best |

## Where others are better

- HiGHS, a free solver for ordinary processors, solved `tr-m` in 0.06 s and `tr-l` in 0.64 s on the M3 Ultra, exactly. The GPU engines took 0.12 s and 0.42 s, to 1e-6.
- cuOpt proved the best answer to `cov-m`; `solve_large` didn't.
- Below about 40,000 coefficients, variables and constraints together, the processor beats the GPU, so `solve_large` in both GPU packages uses it.

These are a few problems of three kinds with short limits. They don't show how the solvers compare in general.
