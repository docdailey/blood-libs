# cuda

Runs compute kernels on NVIDIA GPUs from Blood. The driver is found while the program runs, so this builds anywhere; `Gpu.open` says why if there is no GPU. Kernels compile at run time, which needs the CUDA toolkit's `libnvrtc`.

```blood
provide { cuda.Driver } {
    let g = cuda.Gpu.open()?
    defer cuda.Gpu.close(move g)
    let kit = cuda.Kit.new(g, false)?
    let a = kit.buffer_from(g, [3.0, 4.0])?
    let out = g.buffer_bytes(8)?
    let p = cuda.Plan.new()
    kit.add_fold(mut p, .Dot, a, a, 2, out)
    let _ = g.run(p, 1)?
    dbg(g.total(out, 2)?) // 25
}
```

- **Your own kernels:** `Gpu.compile`, then `Gpu.kernel`. The parameters are the buffers, the values, then always `unsigned threads, unsigned round, unsigned rounds`. With a recent driver, a call whose arguments don't add up to the kernel's is refused.
- **Plans and jobs:** as in [`metal`](../metal). `Gpu.run` waits; `Gpu.start` returns a `Job`.
- **`Kit`:** sums, dot products, scaled addition and sparse matrix products, in 32 or 64 bits. Smaller than `metal`'s: no sort, running totals, dense products or random numbers yet.

Limits: Linux, the first GPU only, and one thread at a time per `Gpu`. Tested on a GB10; tests pass without checking anything where there is no NVIDIA GPU.
