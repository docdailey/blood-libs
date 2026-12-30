# llm-metal

Runs a language model on an Apple GPU from Blood, through [`metal`](../metal), straight from the files [MLX](https://github.com/ml-explore/mlx) writes. macOS only.

The kernels read the packed 4-bit or 8-bit weights as they lie in the files. A weights file is mapped into GPU memory without copying it where its layout allows (a small model is then ready in about a tenth of a second), and read in where its numbers don't start at a multiple of 4 bytes, as in many large models' files (16 GB takes one to two seconds once the system has the file in memory). One token, or a few, go through the whole model in one job on the GPU.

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
- `Engine.open_with(g, dir, room, Options { draft: "HEAD" })` opens a model to take several tokens at once (8 on GPUs with hardware for small matrices, from M5 on, and 4 on others), and with a draft head if a folder is given.
- `Engine.read(g, tokens)` puts a text through that many tokens at a time.
- `Engine.advance(g, next, most)` puts `next` through together with up to `most` guesses from the draft head, and returns the tokens that follow. They are always the ones that taking the best token each time would give: guesses only save time.
- `Engine.verify(g, next, guesses)` does the same with guesses from anywhere.
- `Engine.rewind(keep)` forgets the tokens after the first `keep`, so a shared start is not worked out twice. A model with running layers can only go back to nothing, or among the tokens the last `verify` kept.
- `Engine.pace(g, at, rounds)` is how long a token takes with `at` tokens before it, and `Engine.timings` splits that by kind of pass.

[`llm-run`](../../apps/llm-run) is a small program on top of this.

## Guessing ahead

A pass over several tokens reads the weights once, so it costs little more than a pass over one: on the M5 Max 38 ms for 8 tokens against 30 for one, on the M3 Ultra 45 ms for 4 against 26. Qwen 3.8 comes with a draft head, one extra layer that guesses the next token from what the model made of the last one, and can go on from its own guess. The model then checks all the guesses in one pass, and the first wrong one is replaced with the right token.

- **The multiply:** Metal's tensor operation reads packed 4-bit and 8-bit weights as they lie, but only next to 16-bit floats. Every number therefore goes in as a 16-bit float and as what that left out, which keeps the results close enough to one token at a time that the texts come out the same.
- **Undoing a wrong guess:** keys and values are simply written over. The memory of a running layer can't be, so it only ever takes in tokens that are certain. The layer keeps what it was told for its last 32 positions, and each pass first repeats the few that have been confirmed since.
- **When to stop guessing:** when the chance that all guesses so far are right falls below `Engine.worth`. Anything from 0.1 to 0.45 was within 3%.

`apps/llm-run/tools/draft_head.py` makes the head from the original weights, since MLX's builds leave it out.

## Is it right

The tests build small made-up models of both families and compare the engine with the same arithmetic done plainly on the processor, for 4-bit and 8-bit weights and for each way the small numbers can be stored.

Guessing is tested by writing random texts with random guesses, right and wrong, any number at a time, and comparing with the text worked out by hand. The draft head's guesses are compared with the same arithmetic too. With the real 27B model, `llm-run race` wrote seven texts of up to 300 tokens with and without guesses on both machines, one after a prompt of 4,024 tokens: all came out the same.

Against MLX itself (`llm-run check`), on 8 prompts each, after every token in:

| | tokens in | best next token differs | top-5 scores differ by at most | 64 tokens written per prompt |
|---|---|---|---|---|
| `mlx-community/Qwen3-0.6B-4bit` | 355 | never | 0.0002 | all 512 the same |
| `mlx-community/Qwen3.8-27B-4bit` | 401 | never | 0.007 | all 512 the same |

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

With guesses from the draft head, on the same seven texts (1,834 tokens written):

| Qwen3.8-27B, 4-bit | one at a time | with guesses | tokens a pass |
|---|---|---|---|
| **M5 Max** | 30.8 | **61.4** | |
| a story | 33.1 | 46.1 | 2.3 |
| explaining | 31.6 | 55.1 | 3.1 |
| after 4,024 tokens | 28.6 | 59.1 | 3.7 |
| a table | 30.2 | 62.8 | 3.7 |
| thinking | 30.9 | 72.5 | 4.3 |
| code | 31.0 | 79.9 | 4.6 |
| correcting given code | 30.2 | 108.5 | 6.6 |
| **M3 Ultra** | 37.3 | **54.8** | 2.2 to 4.0 |

The M5 Max slows by up to a tenth as it warms up, which is why its one-at-a-time figures here are below the table above. One token at a time, the large model is held back mostly by memory: a token reads about 14.4 GB of weights. On the M5 Max a kernel that does nothing else read 575 GB a second, which would allow about 40 tokens a second, so this engine is at about 84% of what one token at a time can reach there. The small one is mostly overhead, and there MLX is still ahead. What was learned getting this far:

- A pass that reads 100 MB of weights loses 10 to 20 microseconds filling and draining the GPU. Letting passes that don't need each other overlap hides some of that.
- A GPU thread that reads many numbers in a row is slow, about 0.1 microseconds a read. Kernels are quick when many threads each read a little.
- Describing the job costs about a millisecond for a large model. Writing the next one out while the GPU works (`Gpu.ready`) hides nearly all of it.

## Limits

- **Prompts** go in 8 tokens at a time at most: about 170 a second for the 27B on the M5 Max and 86 on the M3 Ultra, where MLX reads 600 to 1,000 and 260 to 440. Reading a hundred or more in one pass is the next large step.
- **Models:** the two families above, text only, in MLX's standard packing at 4 or 8 bits. Files that mix widths within a layer's feed-forward step, other families and unpacked weights are refused with a reason.
- **Guessing** only works with always taking the best token, not with a temperature.
- **Choosing by chance** (a temperature above 0) happens on the processor and costs about 2 ms a token. Always taking the best costs nothing extra.
- **Memory:** keys and values are kept as 32-bit floats: 229 KB a token for Qwen3-0.6B, 131 KB for the 27B, plus about 280 MB for its running layers.
- One conversation at a time, and no server.
- Not yet in a tagged release, so expect the API to change.
