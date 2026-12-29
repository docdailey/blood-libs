# milp

Linear and mixed-integer linear programs, solved in pure Blood: no C code and no host access.

```blood
let m = milp.Model.maximizing()
let trucks = m.int(0.0, 20.0, 450.0)?                  // bounds, then value per unit
let rail = m.real(0.0, 500.0, 12.5)?
let open = m.bin(-900.0)?
m.at_most([trucks.times(26.0), rail.times(1.0)], 600.0)?
m.at_most([rail.times(1.0), open.times(-500.0)], 0.0)? // rail only if open
let s = m.solve(milp.Options { time_ms: 10_000 })?
if s.status == .Optimal { dbg(s.value(trucks)) }
```

Also `at_least`, `exactly`, `range`, and `Model.from_mps(text)` for MPS files.
Try a file with `blood run milp_solve.main -- FILE.mps 10`.

## Large problems

`solve` keeps a dense tableau, so it suits up to a few thousand variables. For more, use `solve_large`. It needs `std.tasks.Tasks`, and its memory grows with the nonzeros:

```blood
let s = m.solve_large(milp.Options { time_ms: 8_000 })
if s.values.len() > 0 { dbg((s.objective, s.bound)) }
```

It solves the problem without its whole-number rule, then searches around that answer. It aims for a good answer and a bound that says how good, not a proof. `Model.relax` does only the first part. It simplifies the model first and undoes that in the answer, prices included, so what you get is always about your model. `Model.accuracy` measures the errors of any answer. [`milp-metal`](../milp-metal) and [`milp-cuda`](../milp-cuda) do it on a GPU; to add an engine of your own, see `milp.Run`.

### Simplifying

`Model.simplified` runs two passes in turn until neither helps:

- `Model.trimmed` takes out what settles itself: constraints and variables that repeat others, constraints that always hold or can only just be met, variables whose cost and constraints all push one way, slack variables, and one variable of each two-variable equality.
- `Model.thinned` subtracts long constraints that nearly repeat each other.

An answer counts as solved only when it is accurate enough for the model you gave. If undoing the steps made errors larger, the engine goes on. `trimmed` leaves a limit alone if undoing it could multiply errors more than 200 times (`MOST_DEBT`). Without that, a chain of settled variables in `irish-electricity` made prices meaningless.

## Reading the result

- `.Optimal`: proved best, within `gap`. `.Feasible`: valid, but a limit stopped the proof; `bound` says how much better an answer could be. `.Unknown`: a limit came before any answer.
- Every answer is checked against the original constraints (tolerance 0.000001) before it is returned.

## Threads

`solve` uses the calling thread. `solve_parallel` needs `std.tasks.Tasks` and uses every core, or `Options.threads`. Workers sync after a fixed amount of work, not time, so without a time limit a run repeats exactly for the same thread count.

## How it works

- One dense tableau serves a whole search, so each branch restarts from the last answer (dual simplex with long steps, then primal). Columns that can never change again are folded away.
- Root Gomory cuts, bound tightening, reduced-cost fixing and learned branching shrink the tree. Small restricted problems find good answers early.
- Nothing is discarded on trust. Before a branch is dropped, the tableau is tested against the original rows on a random point (`Lp.sound`), and the bound or infeasibility is worked out from every entry, however small. Each of these checks fixed a real wrong answer; don't remove them for speed.

## Limits

- Dense: memory is rows x variables x 8 bytes per thread. Best up to a few hundred rows and a few thousand variables. That is for `solve`; `solve_large` is sparse.
- No quadratic terms, no warm start from your own answer. `solve` simplifies little; `relax` and `solve_large` do more.

## Speed

[BENCHMARKS.md](../../BENCHMARKS.md) compares five GPUs, cuOpt and HiGHS. `blood bench apps/milp-bench/milp_bench.blood` times two small problems on your machine; add `--compare REF` to see what a change did.

## Checking against HiGHS

`bench/generate.py` writes test problems and `bench/compare.py` solves each with both. Run it on real MIPLIB files too, and with several `CUT_ROUNDS` (0, 1, 2, 3, 5, 8, 12) and thread counts: rare numerical bugs show up in only one or two of those combinations.
