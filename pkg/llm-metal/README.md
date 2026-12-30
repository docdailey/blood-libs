# llm-metal

Runs a language model on an Apple GPU from Blood, through [`metal`](../metal), straight from the files [MLX](https://github.com/ml-explore/mlx) writes. macOS only.

The weights are never copied or unpacked. Each weights file is mapped into GPU memory as it is, so a model is ready in about a tenth of a second, and the kernels read the packed 4-bit or 8-bit weights where they lie. One token goes through the whole model in one job on the GPU.

```blood
provide { metal.Driver } {
    let g = metal.Gpu.open()?
    defer metal.Gpu.close(move g)
    let e = llm_metal.Engine.open(g, "models/Qwen3-0.6B-4bit", 4096)?
    for id in prompt { e.push(g, id, false)? }
    e.push(g, last, true)?
    let next = llm.best(e.scores(g)?)
    e.close(g)
}
```

- `Engine.open(g, dir, room)` opens the model in a folder, with room for `room` tokens.
- `Engine.push(g, token, scores)` puts one token through. Ask for scores only when you will read them.
- `Engine.scores(g)` is a score for every token that could come next.
- `Engine.rewind(keep)` forgets the tokens after the first `keep`, so a shared start is not worked out twice.
- `Engine.timings(g, rounds)` times each kind of pass on its own, for finding what is slow.

[`llm-run`](../../apps/llm-run) is a small program on top of this.

## Is it right

The tests build a small made-up model and compare the engine with the same arithmetic done plainly on the processor, for 4-bit and 8-bit weights and for each way the small numbers can be stored.

Against MLX itself, with `mlx-community/Qwen3-0.6B-4bit` (`llm-run check`): 8 prompts, 355 tokens in. After every one of them the best next token is the same as MLX's, the scores agree to about 0.0002 (they run from about -20 to 30), and letting each run on for 64 tokens gives the same 512 tokens. The comparison is with MLX computing in 32-bit floats. MLX's default, 16-bit floats for the small numbers, disagrees with its own 32-bit run more than this engine does: its output parts ways within 64 tokens on 4 of the 8 prompts.

## How fast

Qwen3-0.6B, 4-bit, one token at a time, 100 tokens already in:

| | by the clock | GPU time alone |
|---|---|---|
| M3 Ultra, MLX 0.31 | 324 tokens a second | |
| M3 Ultra, this engine | 317 | 424 |
| M5 Max, this engine | 449 | 667 |

A model this small is all overhead: its 335 MB of weights could be read in half a millisecond, and a token takes 2.4 ms on the M3 Ultra. What was learned getting there:

- An empty pass costs about 2 microseconds, so 339 passes a token are not the problem.
- A GPU thread that reads many numbers in a row is slow, about 0.1 microseconds a read. Kernels are quick when many threads each read a little. Recutting the norm and attention kernels that way took a token from 8.9 ms to 2.4 ms.
- Handing the GPU a job and waiting for it costs about 0.2 ms each time, and describing 339 passes costs more. Together they are the 0.7 ms between the two columns.

## Limits

This is an early engine. It does one thing correctly and is not yet what you would serve a large model with.

- **Models:** the `qwen3` family in MLX's standard packing at 4 or 8 bits, and so far run only with Qwen3-0.6B. Other families, other bit widths and unpacked weights are refused with a reason.
- **Prompts** go in a token at a time, at the same speed as writing. Reading many tokens in one pass is the next large step.
- **Long conversations:** the attention kernels suit short contexts. On the M3 Ultra a token takes 2.3 ms with nothing before it, 3.3 ms with 1,000 tokens and 5.1 ms with 3,000.
- **Memory:** keys and values are kept as 32-bit floats, 229 KB a token for Qwen3-0.6B.
- One conversation at a time, and no server.
- Not yet in a tagged release, so expect the API to change.
