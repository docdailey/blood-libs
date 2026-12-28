# blood-libs

Libraries written in [Blood](https://blood-lang.org/), with no C dependencies.

| Library | What it does |
|---|---|
| [`milp`](pkg/milp) | Solves linear and mixed-integer linear programs, on one thread or all cores |

Programs that use them live in `apps/`. [`milp-solve`](apps/milp-solve) solves a problem in MPS format and prints one line of JSON.

## Use a library

```sh
blood pkg add github:docdailey/blood-libs@v0.1.0 --path pkg/milp --name milp --caps Scheduler
```

## Work on this repository

It pins Blood 0.0.25.

```sh
blood check
blood test --release
blood build milp_solve.main --release -o milp-solve
```

These libraries are new, so expect the APIs to change.

## License

[MIT](LICENSE). This also covers `v0.1.0`, which was tagged before the license file was added.
