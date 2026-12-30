# llm-metal

Runs a language model on an Apple GPU from Blood, through [`metal`](../metal), straight from the files [MLX](https://github.com/ml-explore/mlx) writes. macOS only.

The kernels read the packed 4-bit or 8-bit weights as they lie in the files. A weights file is mapped into GPU memory without copying it where its layout allows (a small model is then ready in about a tenth of a second), and read in where its numbers don't start at a multiple of 4 bytes, as in many large models' files (16 GB takes one to two seconds once the system has the file in memory). One token goes through the whole model in one job on the GPU.

It knows two families of model: Qwen3, where every layer does attention, and Qwen3.5 and later (`qwen3_5`, which includes Qwen 3.8), where three layers in four keep a running memory of fixed size instead of every position's keys and values.

```blood
provide { metal.Driver } {
    let g = metal.Gpu.open()?
    defer metal.Gpu.close(move g)
    let e = llm_metal.Engine.open(g, "models/Qwen3-0.6B-4bit", 4096)?
    for id in prompt { e.push(g, id, false)? }
    e.push(g, last, true)?
    let next = e.best(g)?
    e.close(g)
}
```

- `Engine.open(g, dir, room)` opens the model in a folder, with room for `room` tokens.
- `Engine.push(g, token, scores)` puts one token through. Ask for scores only when you will read them.
- `Engine.best(g)` is the best-scoring next token, which the GPU has already found. `Engine.scores(g)` is a score for every token.
- `Engine.rewind(keep)` forgets the tokens after the first `keep`, so a shared start is not worked out twice. A model with running layers can only go back to nothing.
- `Engine.pace(g, at, rounds)` is how long a token takes with `at` tokens before it, and `Engine.timings` splits that by kind of pass.

[`llm-run`](../../apps/llm-run) is a small program on top of this.

## Is it right

The tests build small made-up models of both families and compare the engine with the same arithmetic done plainly on the processor, for 4-bit and 8-bit weights and for each way the small numbers can be stored.

Against MLX itself (`llm-run check`), on 8 prompts each, after every token in:

| | tokens in | best next token differs | top-5 scores differ by at most | 64 tokens written per prompt |
|---|---|---|---|---|
| `mlx-community/Qwen3-0.6B-4bit` | 355 | never | 0.0002 | all 512 the same |
| `mlx-community/Qwen3.8-27B-4bit` | 401 | never | 0.005 | all 512 the same |

Scores run from about -20 to 30. The comparison is with MLX computing in 32-bit floats. MLX's default, 16-bit floats for the small numbers, disagrees with its own 32-bit run more than this engine does: it parts ways within 64 tokens on 4 of the 8 prompts with the small model and 3 of the 8 with the large one.

## How fast

Tokens written a second by the clock, one at a time, always taking the best. MLX is timed with `mlx-lm`'s own generator (`apps/llm-run/tools/mlx_speed.py`), and this engine at the same number of tokens in.

| Qwen3.8-27B, 4-bit | tokens in | MLX | this engine |
|---|---|---|---|
| M3 Ultra | 100 | 37.7 | 38.2 |
| M3 Ultra | 4,000 | 36.5 | 37.1 |
| M3 Ultra | 16,000 | 32.0 | 34.1 |
| M5 Max | 100 | 33.5 | 33.5 |
| M5 Max | 4,000 | 32.6 | 32.4 |

The rows past 100 tokens for this engine were timed with the earlier tokens pretended (`Engine.pace`), which costs the same.

| Qwen3-0.6B, 4-bit | tokens in | MLX | this engine |
|---|---|---|---|
| M3 Ultra | 100 | 434 | 393 |
| M5 Max | 100 | 616 | 561 |

The large model is held back mostly by memory: a token reads about 14.4 GB of weights. On the M5 Max a kernel that does nothing else read 575 GB a second, which would allow about 40 tokens a second, so this engine is at about 84% of what one token at a time can reach there. The small one is mostly overhead, and there MLX is still ahead. What was learned getting this far:

- A pass that reads 100 MB of weights loses 10 to 20 microseconds filling and draining the GPU. Letting passes that don't need each other overlap hides some of that.
- A GPU thread that reads many numbers in a row is slow, about 0.1 microseconds a read. Kernels are quick when many threads each read a little.
- Describing the job costs about a millisecond for a large model. Writing the next one out while the GPU works (`Gpu.ready`) hides nearly all of it.

## Limits

- **Prompts** go in a token at a time, at the speed of writing: about 27 a second for the 27B on the M5 Max, where MLX reads 600 to 1,000. Reading many tokens in one pass is the next large step, and until then this is not an engine to put long prompts through.
- **Models:** the two families above, text only, in MLX's standard packing at 4 or 8 bits. Files that mix widths within a layer's feed-forward step, other families and unpacked weights are refused with a reason.
- **Draft heads**, which let some builds write several tokens at a time, are not used.
- **Choosing by chance** (a temperature above 0) happens on the processor and costs about 2 ms a token. Always taking the best costs nothing extra.
- **Memory:** keys and values are kept as 32-bit floats: 229 KB a token for Qwen3-0.6B, 131 KB for the 27B, plus 159 MB for its running layers.
- One conversation at a time, and no server.
- Not yet in a tagged release, so expect the API to change.
