# Benchmarks

Measured on 28 and 29 December 2026. The problems in this table are made up; [`pkg/milp/bench/large.py`](pkg/milp/bench/large.py) writes them. `fac` is choosing sites and assigning customers, `tr` is shipping from many places to many others, and `cov` is choosing sets that cover everything.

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

Seconds to solve the problem without its whole-number rule to a relative error of 1e-6, with `milp_metal.relax` or `milp_cuda.relax` in 32 bits. This includes preparing the model and starting the GPU, but not reading the file. Median of three runs. The NVIDIA times are what [`lp-solve`](apps/lp-solve) reports for starting and solving.

| Problem | M3 Ultra, 80 cores | M5 Max, 40 cores | GB10 (DGX Spark class) | RTX PRO 4500 Blackwell |
|---|---|---|---|---|
| `cov-m` | 0.45 | 0.27 | 0.20 | **0.19** |
| `tr-m` | 0.14 | **0.08** | 0.13 | 0.12 |
| `fac-m` | 1.21 | 0.68 | 0.62 | **0.53** |
| `cov-l` | 1.02 | 0.65 | 0.71 | **0.50** |
| `tr-l` | 0.42 | **0.35** | 0.45 | **0.35** |
| `tr-xl` | 0.65 | **0.58** | 1.30 | 0.77 |
| `cov-xl` | 1.30 | 1.05 | 1.50 | **1.02** |

[Simplifying first](#simplifying-first) changed the two largest most. It cuts `cov-xl` from 300,000 variables to 100,796, and the times fell from between 3.3 and 5.8 s to these. On `tr-xl` it finds nothing to remove and costs about 0.2 s.

How many steps a problem takes changed by up to half with small changes to the method, so don't read much into one problem.

Each machine also had an idle language model loaded. On the M3 Ultra, unloading it made no measurable difference.

## Public problems

Fourteen of the problems in Hans Mittelmann's [LP feasibility benchmark](https://plato.asu.edu/ftp/lpfeas.html). Seconds to a relative error of 1e-6, without reading the file. Our four columns are one run each, measured after [simplifying](#simplifying-first) was added. The others are from the logs published there on 18 December 2026: MOSEK on an i7-11700K processor, COPT and cuOpt on an NVIDIA B200, a far larger GPU than these four. [Our own runs on a B200](#the-same-b200-for-both) are below.

| Problem | M3 Ultra | M5 Max | GB10 | RTX PRO 4500 | MOSEK | COPT | cuOpt |
|---|---|---|---|---|---|---|---|
| `graph40-40` | 0.25 | 0.23 | 0.42 | 0.26 | 0.06 | 0.29 | 0.20 |
| `nug08-3rd` | 0.10 | 0.08 | 0.16 | 0.10 | 0.63 | 0.19 | 0.20 |
| `qap15` | 0.61 | 0.31 | 0.30 | 0.22 | 0.28 | 0.28 | 0.42 |
| `ex10` | 0.22 | 0.20 | 0.29 | 0.23 | 1.32 | 0.29 | 0.39 |
| `savsched1` | 1.05 | 1.01 | 2.45 | 0.76 | 8.69 | 0.50 | 0.52 |
| `datt256` | 0.55 | 0.51 | 0.69 | 0.42 | 1.72 | 0.41 | 0.34 |
| `fome13` | 0.66 | 0.46 | 0.66 | 0.44 | 0.60 | 0.46 | 1.02 |
| `pds-100` | 1.70 | 1.72 | 4.39 | 1.35 | 19.91 | 1.11 | 1.47 |
| `s250r10` | 3.40 | 3.08 | 4.57 | 2.25 | 2.93 | 1.55 | 1.30 |
| `s100` | 5.70 | 5.46 | 21.29 | 4.76 | 3.70 | 2.38 | 2.07 |
| `scpm1` | 11.34 | 12.55 | 41.70 | 14.30 | 14.70 | – | – |
| `rail4284` | 31.10 | 37.20 | 95.18 | 29.72 | 9.43 | 3.50 | 5.66 |
| `square41` | 3.37 | 2.15 | 2.31 | 1.94 | 1.75 | 2.82 | 5.52 |
| `set-cover-model` | 88.49 | 120.67 | 293.28 | 115.3 | 131.32 | 4.09 | 12.64 |

A dash means we don't have that log. The solvers don't define error in quite the same way, and MOSEK's answers are usually more exact. Six of these problems were used to improve the method: `s250r10`, `s100`, `scpm1`, `rail4284`, `square41` and `set-cover-model`.

## Problems it hadn't seen

We improved the method while looking at some of the problems above, so here are 25 more from the same benchmark, chosen before running any and leaving out the largest downloads. It solved 12 of the first 21 we tried within a minute. `L1_sixm250obs` and `Linf_520c` then showed that rounding could stop progress for good, and fixing that also solved `physiciansched3-3`. Those three and any unsolved one we worked on no longer count as unseen.

It now solves 18 of the 25 within a minute, the same 18 on each of the four GPUs. `Primal2_1000` is the new one; it took [simplifying first](#simplifying-first). One run each, in seconds. The other columns are the published times on a B200, rounded to whole seconds there, with a limit of 1,000 seconds.

| Problem | M3 Ultra | M5 Max | GB10 | RTX PRO 4500 | cuOpt | cuPDLPx | COPT | HPR-LP |
|---|---|---|---|---|---|---|---|---|
| `rmine15` | 3.08 | 3.03 | 5.44 | 1.79 | 2 | 1 | 1 | 1 |
| `neos-5251015` | 1.17 | 1.39 | 3.38 | 0.93 | 1 | 1 | 1 | 1 |
| `neos-5052403-cygnet` | 2.96 | 2.56 | 2.28 | 1.63 | 2 | 1 | 1 | 1 |
| `supportcase10` | 2.01 | 1.37 | 1.40 | 0.87 | 2 | 1 | 1 | 1 |
| `woodlands09` | 1.22 | 1.27 | 3.10 | 0.98 | 1 | 1 | 1 | 1 |
| `neos3` | 0.34 | 0.33 | 0.69 | 0.33 | 1 | 1 | 1 | 1 |
| `ns1687037` | 6.37 | 5.85 | 10.32 | 4.93 | 1 | no | 1 | 1 |
| `L1_sixm250obs` | 1.94 | 2.30 | 4.57 | 1.94 | 2 | 2 | 1 | 1 |
| `stormG2_1000` | 3.59 | 5.13 | 9.11 | 3.45 | 2 | 3 | 1 | 1 |
| `a2864` | 1.27 | 1.16 | 1.78 | 1.43 | 1 | 1 | 1 | 1 |
| `cont1` | 10.98 | 7.60 | 5.45 | 4.01 | 2 | 22 | 1 | 5 |
| `Linf_520c` | 8.73 | 6.62 | 4.81 | 3.17 | 1 | 2 | 2 | 1 |
| `tpl-tub-ws1617` | 5.29 | 5.96 | 10.55 | 4.01 | 4 | 7 | 3 | 2 |
| `neos-3025225` | 10.08 | 11.80 | 22.75 | 5.71 | 3 | 2 | 2 | 1 |
| `neos` | 30.31 | 29.36 | 36.76 | 14.86 | 9 | 11 | 3 | 8 |
| `physiciansched3-3` | 2.78 | 2.11 | 6.05 | 1.27 | 2 | 25 | 1 | 2 |
| `thk_63` | 19.72 | 25.69 | 53.54 | 20.25 | 13 | 8 | 6 | 4 |
| `irish-electricity` | no | no | no | no | 2 | 24 | 1 | 3 |
| `cont11` | no | no | no | no | 1 | 60 | 1 | 6 |
| `Primal2_1000` | 4.74 | 6.49 | 16.26 | 4.09 | 5 | 3 | 5 | 2 |
| `fhnw-binschedule1` | no | no | no | no | 44 | 28 | 10 | 11 |
| `s82` | no | no | no | no | 37 | 611 | 8 | 7 |
| `ns1688926` | no | no | no | no | 3 | no | 7 | 119 |
| `dlr1` | no | no | no | no | 9 | 16 | 6 | 3 |
| `bdry2` | no | no | no | no | 8 | no | 8 | 191 |

"no" means not solved within the limit. With the 14 above, that is 32 of the 39 public problems we have tried.

Given five minutes, three more finish: `s82` (84 s on the RTX PRO 4500, 139 s on the M3 Ultra), `fhnw-binschedule1` (181 s and 194 s) and, only just, `cont11` (300 s on the RTX PRO 4500). `dlr1` gets to an error of 4e-5 and stays there.

`irish-electricity` shows what an error of 1e-6 can hide. Our answer after a minute has every error below 2e-6, and its objective is 2,454,385. The true value is 2,546,254.56 (HiGHS, exactly), 3.7% higher. Many of its constraints are missed by about a thousandth, and its prices run to 100,000. We count it as not solved.

## The same B200 for both

The published times above come from an NVIDIA B200, a data-centre GPU with about nine times the memory speed of the RTX PRO 4500. To see how much of the gap is hardware, we rented one (1,000 W, Xeon Platinum 8559C) on 28 December and ran `lp-solve` and cuOpt 26.10.1 on it. That was before [simplifying](#simplifying-first) was added, and every column of ours in this section is from then, so the two GPUs are compared on the same code. Both had to reach 1e-6; cuOpt chose its own method, with crossover off. Medians of three runs, in seconds. Reading the file and opening the GPU are left out for both on the B200. Our RTX PRO 4500 times include opening the GPU, about 0.1 s.

| Problem | Ours, RTX PRO 4500 | Ours, B200 | cuOpt, B200 | cuOpt's winning method |
|---|---|---|---|---|
| `graph40-40` | 0.31 | **0.34** | 0.79 | first-order |
| `nug08-3rd` | 0.21 | **0.09** | 0.22 | first-order |
| `savsched1` | 0.76 | **0.87** | 1.10 | first-order |
| `qap15` | 0.33 | **0.33** | 0.43 | first-order |
| `ex10` | 0.31 | **0.26** | 0.39 | first-order |
| `datt256` | 0.45 | 0.50 | **0.46** | first-order |
| `fome13` | 0.56 | **0.62** | 0.88 | first-order |
| `pds-100` | 1.30 | 1.37 | **1.15** | first-order |
| `s250r10` | 1.54 | **1.56** | 1.77 | first-order |
| `s100` | 6.37 | 5.95 | **3.08** | barrier |
| `scpm1` | 14.12 | 7.98 | **3.49** | barrier |
| `rail4284` | 31.19 | 22.29 | **5.27** | barrier |
| `square41` | 1.72 | **3.33** | 5.57 | barrier |
| `set-cover-model` | 115.79 | 44.55 | **13.93** | barrier |

The other 25 problems, one run each, with a limit of 60 seconds:

| Problem | Ours, RTX PRO 4500 | Ours, B200 | cuOpt, B200 | cuOpt's winning method |
|---|---|---|---|---|
| `L1_sixm250obs` | 1.61 | **1.58** | 2.21 | first-order |
| `Linf_520c` | 5.89 | 9.33 | **1.12** | first-order |
| `Primal2_1000` | no | no | **5.95** | first-order |
| `a2864` | 4.88 | 5.58 | **1.62** | first-order |
| `bdry2` | no | no | **11.79** | barrier |
| `cont1` | 5.19 | 9.32 | **1.79** | barrier |
| `cont11` | no | no | **1.26** | barrier |
| `dlr1` | no | no | **9.71** | first-order |
| `fhnw-binschedule1` | no | 58.35 | **33.87** | first-order |
| `irish-electricity` | no | no | **2.27** | first-order |
| `neos` | 13.52 | 15.16 | **8.47** | first-order |
| `neos-3025225` | 10.72 | 7.10 | **3.06** | first-order |
| `neos-5052403-cygnet` | 3.14 | 3.57 | **1.95** | first-order |
| `neos-5251015` | 0.93 | **1.07** | 1.08 | first-order |
| `neos3` | 0.43 | **0.31** | 0.85 | first-order |
| `ns1687037` | 2.22 | **2.12** | 2.83 | first-order |
| `ns1688926` | no | no | **2.72** | barrier |
| `physiciansched3-3` | 17.56 | 24.82 | **1.62** | first-order |
| `rmine15` | 1.96 | 2.30 | **1.95** | first-order |
| `s82` | no | 58.03 | **36.40** | first-order |
| `stormG2_1000` | 2.97 | 2.78 | **2.52** | first-order |
| `supportcase10` | 1.20 | **1.63** | 1.65 | first-order |
| `thk_63` | 27.04 | 19.60 | **14.27** | first-order |
| `tpl-tub-ws1617` | 9.66 | 6.02 | **4.01** | first-order |
| `woodlands09` | 1.20 | 1.20 | **0.91** | first-order |

We solved 33 of the 39 and cuOpt solved all of them. We were faster on 8 of the first 14 and 5 of the other 25.

**The hardware makes little difference to us.** Over the 31 problems both GPUs solved, the B200 was 4% faster on average. Only the largest gain much: `set-cover-model` ran 2.6 times faster. On most of the others, something besides memory speed sets the pace.

**The method makes most of it.** On the five hardest of the first 14, and four of the rest, cuOpt wins with a barrier method, which takes a few dozen expensive steps. Ours is a first-order method, which takes many thousands of cheap ones. Here is cuOpt held to its own first-order method, with a limit of 100 seconds against our 200 for the first five and 60 for the rest:

| Problem | Ours | cuOpt, first-order only | Ours, µs a step | cuOpt, µs a step |
|---|---|---|---|---|
| `s100` | 5.95 | 3.43 | 45 | 46 |
| `scpm1` | 7.98 | 6.62 | 74 | 98 |
| `rail4284` | 22.29 | 29.82 | 154 | 126 |
| `square41` | 3.33 | 32.53 | 34 | 54 |
| `set-cover-model` | 44.55 | no | 179 | 217 |
| `cont1` | 9.32 | 7.01 | 26 | 26 |
| `bdry2` | no | no | 30 | 34 |
| `cont11` | no | no | 12 | 22 |
| `ns1688926` | no | no | 27 | 26 |

Step for step, the two are close. cuOpt's first-order method also solved three problems we couldn't: `Primal2_1000`, `dlr1` and `irish-electricity`. It simplified models more first, cutting `dlr1` from 18.4 million coefficients to 2.4 million. Our columns in this table are from before we did the same; see the next section.

On `set-cover-model`, cuOpt's barrier method reports 7.58297749e9 as optimal. Ours reports 7.5818434e9, and so does cuOpt's own first-order method when it runs out of time. Our prices prove the best value is at least 7,581,843,280, and scaling our answer up until every constraint holds exactly gives one that costs 7,581,932,733. So the barrier's value is at least 0.014% too high.

## Simplifying first

`Model.simplified` now takes out what a model settles by itself before any steps, and puts it back in the answer. It follows the rules of PSLP (Cederberg and Boyd, arXiv 2604.23951), which cuOpt uses. Coefficients left, against what cuOpt's logs show for the same file:

| Problem | In the file | Ours | cuOpt | Our seconds |
|---|---|---|---|---|
| `a2864` | 20,078,717 | 1,378,816 | 1,378,816 | 0.73 |
| `thk_63` | 21,592,414 | 17,512,730 | 20,262,195 | 2.56 |
| `Primal2_1000` | 5,498,140 | 2,970,000 | 2,978,278 | 0.48 |
| `physiciansched3-3` | 1,062,479 | 462,950 | 470,152 | 0.08 |
| `tpl-tub-ws1617` | 4,720,567 | 2,490,697 | 2,470,435 | 0.87 |
| `irish-electricity` | 523,257 | 457,443 | 412,742 | 0.04 |
| `dlr1` | 18,365,107 | 3,008,258 | 2,435,973 | 1.72 |

Ours is as small or smaller on 27 of the 39, and within 1% on seven more. `dlr1` is the widest gap.

On the RTX PRO 4500, the 30 problems solved both before and after take 25% less time (geometric mean). The largest gains: `physiciansched3-3` from 17.56 s to 1.27, `a2864` from 4.88 to 1.43, `tpl-tub-ws1617` from 9.66 to 4.01. Some got slower, because a smaller model isn't always an easier one for this method: `ns1687037` from 2.22 s to 4.93, `s250r10` from 1.54 to 2.25.

Two things we learned from it:

- Undoing a step can multiply errors. A constraint that can only just be met settles all its variables, and on the way back its price is a difference divided by a coefficient. Chains of those made the prices of `irish-electricity` meaningless, so a step is skipped if it could multiply errors more than 200 times, and an answer only counts once it is accurate for the model in the file.
- Some files write 2147483647 for "no limit". The last trace of a price times that limit swamped the objective gap of `tpl-tub-ws1617`. Prices just past the cost of such a variable are now moved back to it before measuring.

## Relaxation against cuOpt

NVIDIA cuOpt 26.10.1 on the same GB10. Seconds, median of up to three runs. cuOpt's are the times it reports itself, measured on 28 December; ours are from the first table. Tolerances were 1e-6 for both, though the two don't define error in quite the same way. The PDLP column, the method closest to ours, takes the faster of cuOpt's 32-bit and default precision for each problem.

| Problem | `milp_cuda` | cuOpt, PDLP only | cuOpt, choosing its own method |
|---|---|---|---|
| `cov-m` | 0.20 | 0.48 | **0.15** |
| `tr-m` | 0.13 | 0.21 | **0.11** |
| `fac-m` | **0.62** | 1.27 | 1.76 |
| `cov-l` | **0.71** | 0.85 | 3.14 |
| `tr-l` | **0.45** | 1.56 | 1.66 |
| `tr-xl` | 1.30 | **1.28** | 1.70 |
| `cov-xl` | **1.50** | 10.50 | over 30 |

## Whole-number problems against cuOpt

Best answer after 8 seconds on the GB10, lower is better. One run each; cuOpt's are from 28 December.

| Problem | `milp_cuda.solve_large` | cuOpt |
|---|---|---|
| `fac-s` | **10,725.75** | 11,300.57 |
| `fac-m` | **39,451.74** | 44,839.67 |
| `cov-l` | **965** | 1,144 |
| `cov-m` | 575 | **573**, proved best |

## Where others are better

- COPT on its B200 was over 8 times faster than our best on `rail4284` and over 21 times on `set-cover-model`. `set-cover-model` takes us about 250,000 steps; COPT's log shows 12,900.
- Seven of the 25 problems above weren't solved in a minute on our own GPUs, and six weren't on a B200 before simplifying was added. COPT on its B200 solved each of them in 10 seconds or less. Some of the others simplify models much more first: HPR-LP's log shows it cutting `cont11` to a ninth of its size.
- HiGHS, a free solver for ordinary processors, solved `tr-m` in 0.06 s and `tr-l` in 0.64 s on the M3 Ultra, exactly. The GPU engine there took 0.14 s and 0.42 s, to 1e-6. HiGHS didn't finish `cov-xl` in 75 seconds, by simplex or interior point.
- cuOpt proved the best answer to `cov-m`; `solve_large` didn't.
- Below about 40,000 coefficients, variables and constraints together, the processor beats the GPU, so `solve_large` in both GPU packages uses it.

These are a few problems of three kinds with short limits. They don't show how the solvers compare in general.
