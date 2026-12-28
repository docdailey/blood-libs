# routing

Plans delivery routes in pure Blood: several depots, mixed trucks, time windows, and stops that may be skipped at a price. It uses [`milp`](../milp) to choose among routes.

```blood
let stops: Vec<routing.Stop> = [
    routing.Stop { load: [4.0], open: 60.0, close: 240.0, service: 15.0 }
    routing.Stop { load: [7.0], skip_cost: 180.0 } // may be left out, for 180
]
let trucks: Vec<routing.Truck> = [routing.Truck { capacity: [10.0], fixed_cost: 50.0, cost_per_distance: 1.2 }]
// One depot first, then the stops; speed 1.
let p = routing.Problem.from_points([(0.0, 0.0), (30.0, 40.0), (10.0, 5.0)], 1, 1.0, move stops, move trucks)
let plan = provide { std.tasks.PoolTasks } { p.solve(routing.Options { time_ms: 5000 })? }
for r in plan.routes { dbg(r.stops.clone()) }
```

For real roads, fill `Problem.distance` and `Problem.time` yourself. The two directions may differ.

## Strategies

Run one problem with several `Options.strategy` values to compare them.

- `.Exact`: lists every route and proves the cheapest plan. For small problems, or tight limits on stops per route.
- `.Blend`: a neighbourhood search on many threads finds good routes, then the solver recombines them.
- `.Search`: the search alone.
- `.Auto` (default): `.Exact` if it fits, otherwise `.Blend`.

`plan.proved` says whether the plan is known to be the cheapest. Without a time limit, the same problem and options give the same plan on any machine.

If you get `NoPlan`, `Problem.unreachable` lists stops that no truck can serve. `Problem.price` checks any plan against every rule and works out its cost from scratch.

## Limits

- Each truck drives one route, starting and ending at the same depot (or ending at its last stop).
- Each stop is visited once, by one truck. No pickups along the way, driver breaks or traffic by time of day.
- `.Search` and `.Blend` don't say how far a plan may be from the best.
- The full distance table is kept in memory: places x places x 16 bytes.

## Benchmarks

Cost after 8 seconds on public [CVRPLIB](http://vrp.atd-lab.inf.puc-rio.br/) problems, on a 32-core Mac with 16 searchers. OR-Tools 9.15 ran guided local search, which uses one thread.

| Problem | Best known | `.Search` | `.Blend` | OR-Tools |
|---|---|---|---|---|
| X-n101-k25 | 27591 | 27591 | 27591 | 29375 |
| X-n200-k36 | 58578 | 59196 | 59270 | 61394 |
| X-n502-k39 | 69226 | 69929 | 69974 | 70624 |
| X-n1001-k43 | 72355 | 73754 | 74122 | 81024 |

Try your own with `blood run vrp_solve.main -- FILE.vrp 8 compare`.

The search follows Christiaens and Vanden Berghe, "Slack Induction by String Removals for Vehicle Routing Problems" (2020).
