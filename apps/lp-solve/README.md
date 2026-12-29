# lp-solve

Solves a linear program from an MPS file on an NVIDIA GPU, then reports how accurate the answer is.

```sh
./lp-solve problem.mps.bz2 --time 1000
```

```
problem           qap15.mps.bz2: 6330 rows, 22275 columns, 94950 entries
engine            NVIDIA RTX PRO 4500 Blackwell
status            optimal
objective         1040.9939951481097
constraint error  4.640356615892837e-7
limit error       0.0
price error       4.117588559183452e-8
objective gap     1.7827526843267195e-8
steps             17551
reading           0.030862558 s
starting          0.045 s
solving           0.398327752 s
```

| Option | Meaning |
|---|---|
| `--time SECONDS` | Stop after this long. Without it, there is no limit. |
| `--tolerance T` | Largest relative error allowed. The default is `0.000001`. |
| `--cpu` | Use the processor, in 64 bits. |
| `--json` | Print one line of JSON. |

Files may be plain, `.gz` or `.bz2`; the last two need `gzip` or `bzip2` installed. Whole-number rules are ignored.

It exits with 0 if solved, 3 if the time or steps ran out first, 1 if the file can't be used and 2 if the options are wrong. It can't tell that a problem has no solution: it runs until a limit.

## Build it

You need [Blood](https://blood-lang.org/) 0.0.25, `clang` and `lld`. From the top of this repository:

```sh
blood build lp_solve.main --release -o lp-solve
```

To use the GPU it needs the NVIDIA driver and `libnvrtc.so`, which comes with the CUDA toolkit. If either is missing it says so and uses the processor. It uses the first GPU; choose another with `CUDA_VISIBLE_DEVICES`.

## What the errors mean

They are measured in 64 bits on the problem as given, from the answer alone (`milp.Model.accuracy`), using Euclidean norms:

- **constraint error**: how far constraints are missed, over 1 plus the size of their sides.
- **limit error**: how far variables are outside their limits, over 1 plus the size of those limits.
- **price error**: how far reduced costs and prices point at limits that don't exist, over 1 plus the size of the costs.
- **objective gap**: how far apart the two objectives are, over 1 plus the size of both.

`starting` is the time to open the GPU, which can take a second on servers with several. `solving` covers simplifying the model, moving it to the GPU and solving. Neither includes reading the file or measuring these errors.
