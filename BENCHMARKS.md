# Benchmarks

Measured on 28 December 2026. The problems in this table are made up; [`pkg/milp/bench/large.py`](pkg/milp/bench/large.py) writes them. `fac` is choosing sites and assigning customers, `tr` is shipping from many places to many others, and `cov` is choosing sets that cover everything.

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
| `cov-m` | 0.43 | 0.23 | **0.20** | 0.21 |
| `tr-m` | 0.16 | **0.09** | 0.12 | 0.14 |
| `fac-m` | 1.38 | 0.79 | 0.70 | **0.62** |
| `cov-l` | 1.00 | 0.63 | 0.69 | **0.50** |
| `tr-l` | 0.36 | **0.30** | 0.38 | 0.31 |
| `tr-xl` | 0.46 | **0.41** | 1.03 | 0.60 |
| `cov-xl` | 3.57 | 3.48 | 5.87 | **3.28** |

How many steps a problem takes changed by up to half with small changes to the method, so don't read much into one problem.

Each machine also had an idle language model loaded. On the M3 Ultra, unloading it made no measurable difference.

## Public problems

Fourteen of the problems in Hans Mittelmann's [LP feasibility benchmark](https://plato.asu.edu/ftp/lpfeas.html). Seconds to a relative error of 1e-6, without reading the file. Ours are single runs. The others are from the logs published there on 18 December 2026: MOSEK on an i7-11700K processor, COPT and cuOpt on an NVIDIA B200, a far larger GPU than any of ours.

| Problem | M3 Ultra | M5 Max | GB10 | RTX PRO 4500 | MOSEK | COPT | cuOpt |
|---|---|---|---|---|---|---|---|
| `graph40-40` | 0.16 | 0.19 | 0.44 | 0.40 | 0.06 | 0.29 | 0.20 |
| `nug08-3rd` | 0.10 | 0.11 | 0.18 | 0.20 | 0.63 | 0.19 | 0.20 |
| `qap15` | 0.53 | 0.35 | 0.31 | 0.32 | 0.28 | 0.28 | 0.42 |
| `ex10` | 0.56 | 0.54 | 0.75 | 0.49 | 1.32 | 0.29 | 0.39 |
| `savsched1` | 0.95 | 0.97 | 2.35 | 0.72 | 8.69 | 0.50 | 0.52 |
| `datt256` | 1.04 | 1.02 | 2.05 | 0.61 | 1.72 | 0.41 | 0.34 |
| `fome13` | 0.75 | 0.53 | 0.68 | 0.45 | 0.60 | 0.46 | 1.02 |
| `pds-100` | 1.29 | 1.39 | 3.88 | 1.17 | 19.91 | 1.11 | 1.47 |
| `s250r10` | 2.97 | 2.79 | 4.25 | 1.50 | 2.93 | 1.55 | 1.30 |
| `s100` | 7.67 | 7.87 | 28.89 | 6.18 | 3.70 | 2.38 | 2.07 |
| `scpm1` | 10.69 | 12.35 | 41.44 | 13.95 | 14.70 | – | – |
| `rail4284` | 33.12 | 40.12 | 103.06 | 31.75 | 9.43 | 3.50 | 5.66 |
| `square41` | 50.41 | 46.05 | 38.78 | 24.18 | 1.75 | 2.82 | 5.52 |
| `set-cover-model` | 86.93 | 119.07 | 289.04 | 114.81 | 131.32 | 4.09 | 12.64 |

A dash means we don't have that log. The solvers don't define error in quite the same way, and MOSEK's answers are usually more exact. Six of these problems were used to improve the method: `s250r10`, `s100`, `scpm1`, `rail4284`, `square41` and `set-cover-model`.

## Relaxation against cuOpt

NVIDIA cuOpt 26.10.1 on the same GB10. Seconds, median of up to three runs. cuOpt's are the times it reports itself. Tolerances were 1e-6 for both, though the two don't define error in quite the same way. The PDLP column, the method closest to ours, takes the faster of cuOpt's 32-bit and default precision for each problem.

| Problem | `milp_cuda` | cuOpt, PDLP only | cuOpt, choosing its own method |
|---|---|---|---|
| `cov-m` | 0.20 | 0.48 | **0.15** |
| `tr-m` | 0.12 | 0.21 | **0.11** |
| `fac-m` | **0.70** | 1.27 | 1.76 |
| `cov-l` | **0.69** | 0.85 | 3.14 |
| `tr-l` | **0.38** | 1.56 | 1.66 |
| `tr-xl` | **1.03** | 1.28 | 1.70 |
| `cov-xl` | **5.87** | 10.50 | over 30 |

## Whole-number problems against cuOpt

Best answer after 8 seconds on the GB10, lower is better. One run each.

| Problem | `milp_cuda.solve_large` | cuOpt |
|---|---|---|
| `fac-s` | **10,725.75** | 11,300.57 |
| `fac-m` | **39,720.40** | 44,839.67 |
| `cov-l` | **959** | 1,144 |
| `cov-m` | 574 | **573**, proved best |

## Where others are better

- On the public problems, COPT on its B200 was 9 times faster than our best on `rail4284` and `square41`, and 21 times on `set-cover-model`. `square41` takes us about four times as many steps as it takes COPT.
- HiGHS, a free solver for ordinary processors, solved `tr-m` in 0.06 s and `tr-l` in 0.64 s on the M3 Ultra, exactly. The GPU engine there took 0.16 s and 0.36 s, to 1e-6. HiGHS didn't finish `cov-xl` in 75 seconds, by simplex or interior point.
- cuOpt proved the best answer to `cov-m`; `solve_large` didn't.
- Below about 40,000 coefficients, variables and constraints together, the processor beats the GPU, so `solve_large` in both GPU packages uses it.

These are a few problems of three kinds with short limits. They don't show how the solvers compare in general.
