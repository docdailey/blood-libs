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

Seconds to solve the problem without its whole-number rule to a relative error of 1e-6, with `milp_metal.relax` or `milp_cuda.relax` in 32 bits. This includes preparing the model and starting the GPU, but not reading the file. Median of three runs. The NVIDIA times are what [`lp-solve`](apps/lp-solve) reports, which opens the GPU twice, adding up to 0.1 s.

| Problem | M3 Ultra, 80 cores | M5 Max, 40 cores | GB10 (DGX Spark class) | RTX PRO 4500 Blackwell |
|---|---|---|---|---|
| `cov-m` | 0.46 | **0.27** | 0.28 | 0.31 |
| `tr-m` | 0.16 | **0.10** | 0.20 | 0.23 |
| `fac-m` | 1.24 | 0.72 | 0.69 | **0.65** |
| `cov-l` | 1.03 | 0.67 | 0.75 | **0.60** |
| `tr-l` | 0.38 | **0.33** | 0.44 | 0.41 |
| `tr-xl` | 0.50 | **0.47** | 1.08 | 0.69 |
| `cov-xl` | 3.63 | 3.53 | 5.84 | **3.33** |

How many steps a problem takes changed by up to half with small changes to the method, so don't read much into one problem.

Each machine also had an idle language model loaded. On the M3 Ultra, unloading it made no measurable difference.

## Public problems

Fourteen of the problems in Hans Mittelmann's [LP feasibility benchmark](https://plato.asu.edu/ftp/lpfeas.html). Seconds to a relative error of 1e-6, without reading the file. Ours are medians of three runs, except one run each for `set-cover-model`. The others are from the logs published there on 18 December 2026: MOSEK on an i7-11700K processor, COPT and cuOpt on an NVIDIA B200, a far larger GPU than any of ours.

| Problem | M3 Ultra | M5 Max | GB10 | RTX PRO 4500 | MOSEK | COPT | cuOpt |
|---|---|---|---|---|---|---|---|
| `graph40-40` | 0.17 | 0.17 | 0.35 | 0.31 | 0.06 | 0.29 | 0.20 |
| `nug08-3rd` | 0.10 | 0.08 | 0.18 | 0.21 | 0.63 | 0.19 | 0.20 |
| `qap15` | 0.53 | 0.33 | 0.31 | 0.33 | 0.28 | 0.28 | 0.42 |
| `ex10` | 0.18 | 0.17 | 0.34 | 0.31 | 1.32 | 0.29 | 0.39 |
| `savsched1` | 0.95 | 0.95 | 2.26 | 0.76 | 8.69 | 0.50 | 0.52 |
| `datt256` | 1.09 | 1.07 | 0.83 | 0.45 | 1.72 | 0.41 | 0.34 |
| `fome13` | 0.83 | 0.59 | 0.79 | 0.56 | 0.60 | 0.46 | 1.02 |
| `pds-100` | 1.54 | 1.63 | 4.20 | 1.30 | 19.91 | 1.11 | 1.47 |
| `s250r10` | 2.07 | 1.97 | 4.15 | 1.54 | 2.93 | 1.55 | 1.30 |
| `s100` | 10.06 | 10.41 | 28.18 | 6.37 | 3.70 | 2.38 | 2.07 |
| `scpm1` | 10.99 | 12.44 | 41.59 | 14.12 | 14.70 | – | – |
| `rail4284` | 32.60 | 38.99 | 100.54 | 31.19 | 9.43 | 3.50 | 5.66 |
| `square41` | 4.00 | 2.26 | 1.86 | 1.72 | 1.75 | 2.82 | 5.52 |
| `set-cover-model` | 87.30 | 117.38 | – | 115.79 | 131.32 | 4.09 | 12.64 |

A dash means we don't have that log. The solvers don't define error in quite the same way, and MOSEK's answers are usually more exact. Six of these problems were used to improve the method: `s250r10`, `s100`, `scpm1`, `rail4284`, `square41` and `set-cover-model`.

## Problems it hadn't seen

We improved the method while looking at some of the problems above, so here are 25 more from the same benchmark, chosen before running any and leaving out the largest downloads. It solved 12 of the first 21 we tried within a minute. `L1_sixm250obs` and `Linf_520c` then showed that rounding could stop progress for good, and fixing that also solved `physiciansched3-3`. Those three and any unsolved one we worked on no longer count as unseen.

It now solves 17 of the 25 within a minute on the RTX PRO 4500, and the same 17 on the M3 Ultra. One run each, in seconds. The other columns are the published times on a B200, rounded to whole seconds there, with a limit of 1,000 seconds.

| Problem | M3 Ultra | RTX PRO 4500 | cuOpt | cuPDLPx | COPT | HPR-LP |
|---|---|---|---|---|---|---|
| `rmine15` | 3.10 | 1.96 | 2 | 1 | 1 | 1 |
| `neos-5251015` | 1.08 | 0.93 | 1 | 1 | 1 | 1 |
| `neos-5052403-cygnet` | 4.95 | 3.14 | 2 | 1 | 1 | 1 |
| `supportcase10` | 2.19 | 1.20 | 2 | 1 | 1 | 1 |
| `woodlands09` | 1.04 | 1.20 | 1 | 1 | 1 | 1 |
| `neos3` | 0.29 | 0.43 | 1 | 1 | 1 | 1 |
| `ns1687037` | 2.54 | 2.22 | 1 | no | 1 | 1 |
| `L1_sixm250obs` | 1.23 | 1.61 | 2 | 2 | 1 | 1 |
| `stormG2_1000` | 3.07 | 2.97 | 2 | 3 | 1 | 1 |
| `a2864` | 4.31 | 4.88 | 1 | 1 | 1 | 1 |
| `cont1` | 14.63 | 5.19 | 2 | 22 | 1 | 5 |
| `Linf_520c` | 30.75 | 5.89 | 1 | 2 | 2 | 1 |
| `tpl-tub-ws1617` | 12.90 | 9.66 | 4 | 7 | 3 | 2 |
| `neos-3025225` | 11.43 | 10.72 | 3 | 2 | 2 | 1 |
| `neos` | 19.34 | 13.52 | 9 | 11 | 3 | 8 |
| `physiciansched3-3` | 58.74 | 17.56 | 2 | 25 | 1 | 2 |
| `thk_63` | 28.70 | 27.04 | 13 | 8 | 6 | 4 |
| `irish-electricity` | no | no | 2 | 24 | 1 | 3 |
| `cont11` | no | no | 1 | 60 | 1 | 6 |
| `Primal2_1000` | no | no | 5 | 3 | 5 | 2 |
| `fhnw-binschedule1` | no | no | 44 | 28 | 10 | 11 |
| `s82` | no | no | 37 | 611 | 8 | 7 |
| `ns1688926` | no | no | 3 | no | 7 | 119 |
| `dlr1` | no | no | 9 | 16 | 6 | 3 |
| `bdry2` | no | no | 8 | no | 8 | 191 |

"no" means not solved within the limit. With the 14 above, that is 31 of the 39 public problems we have tried.

## Relaxation against cuOpt

NVIDIA cuOpt 26.10.1 on the same GB10. Seconds, median of up to three runs. cuOpt's are the times it reports itself. Tolerances were 1e-6 for both, though the two don't define error in quite the same way. The PDLP column, the method closest to ours, takes the faster of cuOpt's 32-bit and default precision for each problem.

| Problem | `milp_cuda` | cuOpt, PDLP only | cuOpt, choosing its own method |
|---|---|---|---|
| `cov-m` | 0.28 | 0.48 | **0.15** |
| `tr-m` | 0.20 | 0.21 | **0.11** |
| `fac-m` | **0.69** | 1.27 | 1.76 |
| `cov-l` | **0.75** | 0.85 | 3.14 |
| `tr-l` | **0.44** | 1.56 | 1.66 |
| `tr-xl` | **1.08** | 1.28 | 1.70 |
| `cov-xl` | **5.84** | 10.50 | over 30 |

## Whole-number problems against cuOpt

Measured before the latest changes to the method. Best answer after 8 seconds on the GB10, lower is better. One run each.

| Problem | `milp_cuda.solve_large` | cuOpt |
|---|---|---|
| `fac-s` | **10,725.75** | 11,300.57 |
| `fac-m` | **39,720.40** | 44,839.67 |
| `cov-l` | **959** | 1,144 |
| `cov-m` | 574 | **573**, proved best |

## Where others are better

- COPT on its B200 was 9 times faster than our best on `rail4284` and 21 times on `set-cover-model`. `set-cover-model` takes us about 250,000 steps; COPT's log shows 12,900.
- Eight of the 25 problems above weren't solved in a minute. COPT on its B200 solved each of them in 10 seconds or less. Some of the others simplify models much more first: HPR-LP's log shows it cutting `cont11` to a ninth of its size.
- HiGHS, a free solver for ordinary processors, solved `tr-m` in 0.06 s and `tr-l` in 0.64 s on the M3 Ultra, exactly. The GPU engine there took 0.16 s and 0.36 s, to 1e-6. HiGHS didn't finish `cov-xl` in 75 seconds, by simplex or interior point.
- cuOpt proved the best answer to `cov-m`; `solve_large` didn't.
- Below about 40,000 coefficients, variables and constraints together, the processor beats the GPU, so `solve_large` in both GPU packages uses it.

These are a few problems of three kinds with short limits. They don't show how the solvers compare in general.
