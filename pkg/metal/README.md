# metal

Runs compute shaders on Apple GPUs from Blood. macOS only. Shaders compile while the program runs, so Xcode isn't needed; the Command Line Tools are, to build the small Objective-C part.

```blood
provide { metal.Driver } {
    let g = metal.Gpu.open()?
    defer metal.Gpu.close(move g)
    let kit = metal.Kit.new(g)?
    let a = g.buffer_from([3.0f32, 4.0])?
    dbg(kit.fold(g, .Dot, a, a, 2)?) // 25
}
```

- **Your own shaders:** `Gpu.compile`, then `Gpu.kernel`. Buffers bind from index 0, `Pass.values` at 29, and `uint2(round, rounds)` at 30. Math follows IEEE rules unless you use `compile_relaxed_math`.
- **Plans:** a `Plan` lists passes, copies and fills, and can repeat many times in one call. `Plan.together` lets passes overlap, with `barrier` between them.
- **Jobs written out ahead:** `Gpu.ready` prepares a plan while another runs, and `Gpu.go` starts it at once.
- **Files as buffers:** `Gpu.map_file` hands the GPU a whole file without copying it, read-only. A pass can start any buffer at a byte offset (`Pass.offsets`), so one mapped file can serve many kernels. `Gpu.load_file` copies a file in from any byte on, for files whose numbers don't start at a multiple of 4.
- **Ready after a pause:** the system takes a program's buffers away from the GPU when it has been idle for a second or two, and the next job waits until they are back: about half a second for 20 GB on an M5 Max. `Gpu.hold` keeps them there, for servers.
- **Jobs:** `Gpu.run` waits; `Gpu.start` returns a `Job` to wait for later. Both report the GPU's time.
- **`Kit`:** sums, minimum, maximum, dot products, running totals, a stable sort, sparse and dense matrix products, and random numbers.

Sparse products cut very long rows into pieces, because one thread adds up one row and the rest would wait for it. If your own shader walks a sparse matrix, use `Kit.add_pieces` for the same effect.

Metal has no 64-bit floating point. `metal.join` finishes sums in 64 bits on the processor.

Limits: use a `Gpu` from one thread at a time. `add_matmul` is simple, not tuned. Buffers over 4 GiB can be made and a pass can start anywhere in one, but copies and fills only reach the first 4 GiB.
