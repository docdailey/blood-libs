# llm-metal

Runs a language model on an Apple GPU from Blood, through [`metal`](../metal), straight from the files [MLX](https://github.com/ml-explore/mlx) writes. macOS only.

The kernels read the packed 4-bit or 8-bit weights as they lie in the files. A weights file is mapped into GPU memory without copying it where its layout allows (a small model is then ready in about a tenth of a second), and read in where its numbers don't start at a multiple of 4 bytes, as in many large models' files (16 GB takes one to two seconds once the system has the file in memory). One token, or a few, go through the whole model in one job on the GPU.

It knows three families of model:

- **Qwen3**, where every layer does attention.
- **Qwen3.5 to 3.8** (`qwen3_5`), where three layers in four keep a running memory of fixed size instead of every position's keys and values.
- **Qwen 4** (`qwen4` and `qwen4_moe`), which adds to that four streams of numbers between layers instead of one, attention that first picks which blocks of earlier positions to look at, tables looked up by the last few tokens, and in `qwen4_moe` 256 small feed-forward steps ("experts") of which each token goes through 8.

```sh
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/llm --name llm
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/metal --name metal --allow-ffi
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/llm-metal --name llm_metal --caps Fs --allow-ffi
```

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
- `Engine.read(g, tokens)` puts a text through, up to 2,048 tokens at a time. `Engine.read_together(g, texts)` does that with texts of several conversations in one pass: any pass that long goes through nearly all experts of a Qwen 4 model, so a few short texts together take about as long as one.
- `Engine.advance(g, next, most)` puts `next` through together with up to `most` guesses from the draft head, and returns the tokens that follow. They are always the ones that taking the best token each time would give: guesses only save time.
- `Engine.verify(g, next, guesses)` does the same with guesses from anywhere.
- `Engine.copied(talk, next, most)` has free guesses for text that repeats what the conversation has seen, such as code given back with a small change: if the last 10 tokens were there before, what came after them. `advance` tries it before the draft head.
- `Options { talks: N, pool: TOKENS }` holds N conversations side by side, which share memory for that many tokens. `Engine.choose(talk)` picks the one that the calls above are about.
- `Engine.verify_all(g, turns)` takes several conversations further in one pass, and `Engine.guess_all(g, turns)` guesses for them. A pass holds 32 tokens, 8 at most of one conversation. On an M5 Max 32 take 62 ms, where 8 take 38 and one takes 30. `offer` and `accept` are the two halves of `verify_all`, for picking tokens some other way than by the best score.
- `Engine.likely(g, turn, i)` is for picking by chance: only the tokens near the best score, and what the chances of all others add up to, which the GPU has already sorted out. `llm.Sampler.pick_likely` makes the same choice from that as from every score, or says it can't.
- `Engine.rewind(keep)` forgets the tokens after the first `keep`, so a shared start is not worked out twice. A model with running layers can only go back to nothing, or among the tokens the last `verify` kept.
- `Engine.mark(g)` remembers the present point, and `Engine.back_to(g, keep)` returns to the last point it can reach with at most `keep` tokens in. A model with running layers needs marks for that, each a copy of its running memories (about 280 MB for the 27B); the last 4 are kept, and one more for every conversation after the first.
- `Engine.share(g, from, keep)` starts the conversation chosen with the first `keep` tokens of conversation `from`, without reading them again. The two share the memory for them, and get a copy of a piece of it (1,024 tokens) only when one is about to write there. A model with running layers can share up to a mark. `Engine.sharable` says how many tokens that would be.
- `Engine.pace(g, at, rounds)` is how long a token takes with `at` tokens before it, and `Engine.timings` splits that by kind of pass.

[`llm-run`](../../apps/llm-run) is a small program on top of this, and [`llm-serve`](../../apps/llm-serve) a server.

## Guessing ahead

A pass over several tokens reads the weights once, so it costs little more than a pass over one: on the M5 Max 38 ms for 8 tokens against 30 for one, on the M3 Ultra 45 ms for 4 against 26. Qwen 3.8 comes with a draft head, one extra layer that guesses the next token from what the model made of the last one, and can go on from its own guess. The model then checks all the guesses in one pass, and the first wrong one is replaced with the right token.

- **The multiply:** Metal's tensor operation reads packed 4-bit and 8-bit weights as they lie, but only next to 16-bit floats. Every number therefore goes in as a 16-bit float and as what that left out, which keeps the results close enough to one token at a time that the texts come out the same.
- **Undoing a wrong guess:** keys and values are simply written over. The memory of a running layer can't be, so it only ever takes in tokens that are certain. The layer keeps what it was told for its last 32 positions, and each pass first repeats the few that have been confirmed since.
- **Fewer trips to the GPU:** up to three guesses, each going on from the last, are one job. Every trip costs about 0.17 ms, whatever is done there.
- **Fewer words to guess from:** the head scores only the 98,304 most common tokens (`Options.common`), and all of them for a conversation where more than 3 in 100 are others, as in Chinese. What it leaves out can't be guessed, only written.
- **Picking by chance:** the dice add a number to every token's score, and the best sum wins. Given the same dice (`Turn.dice`), the head mostly comes to the same token, even where several are as likely. On six texts at temperatures of 0.7 and 1 that made writing 4% faster than guessing the likeliest token.
- **When to stop guessing:** when the chance that all guesses so far are right falls below `Engine.worth`. Anything from 0.1 to 0.45 was within 3%.

`apps/llm-run/tools/draft_head.py` makes the head from the original weights, since MLX's builds leave it out. Qwen 4 35B-A3B has one too.

## Reading a prompt

`Engine.read` puts up to 2,048 tokens through in one pass. There the arithmetic is the limit rather than memory, so a few things differ from the passes that write text:

- **Numbers go in as single 16-bit floats**, without the second one for what was left out. That halves the work, and moves the scores after the prompt a little: by 0.09 at most over the 8 prompts below.
- **From 512 tokens on, M5 GPUs get those numbers as 8-bit integers,** rounded 64 at a time with a scale of their own, since their hardware multiplies integers faster. This is for 4-bit weights in groups of 64. Over 40 places in each of two ordinary texts, against reading a token at a time:

  | | scores move by (root mean square) | chances move by | same best token |
  |---|---|---|---|
  | Qwen 4 35B-A3B, 16-bit floats | 0.23 and 0.44 | 0.010 and 0.004 | 37 and 39 of 40 |
  | Qwen 4 35B-A3B, rounded | 0.31 and 0.43 | 0.020 and 0.004 | 36 and 39 of 40 |
  | Qwen 3.8 27B, 16-bit floats | 0.003 and 0.006 | under 0.00001 | 40 and 40 of 40 |
  | Qwen 3.8 27B, rounded | 0.10 and 0.26 | 0.0007 and 0.0004 | 40 and 40 of 40 |

  `exact: true` in the engine's options leaves that out. What is written, a few tokens at a time, is never rounded this way.
- **Attention** uses the tensor operation too, for matching and for mixing. A group of GPU threads takes 16 tokens of one head past every earlier position. With an index, on M5 GPUs, each token goes only past the 2,048 positions picked for it, which 256 threads find from a sample of the scores.
- **Experts** take their tokens 32 at a time, and four SIMD groups that need the same weights work side by side. Both of an expert's first matrices are done in one step. Scales and offsets are brought together first: read one by one, they took longer than the multiplying.
- **The mixer's second matrix, its gates and the rounding** are one kernel, so that a table of four streams for every token never goes through memory.
- **Gates are worked out in 16-bit floats.** In 32 bits, `exp` alone took a third of that kernel's time.
- **The draft head** only keeps what later guesses need, until somebody asks for a guess.
- **Large lots** let the weights be unpacked a step ahead of the multiply that needs them.
- **Keys and values are kept as 16-bit floats**, as MLX does. That halves the memory for a conversation and reads faster, and takes the largest score difference of ordinary writing from 0.007 to 0.23 (see below).

When the model's two best tokens are nearly tied, a shift that small can choose the other one. After the 4,024-token prompt that happened once in 48 tokens on the M5 Max, at a gap of 0.03, and not on the M3 Ultra. To avoid it, open the engine with `together: 1`, which reads one token at a time and is many times slower.

## Pictures and videos

`Eye` is the picture encoder that comes with Qwen 3.5 and later. `sketch` turns a file into what it looks at, `Eye.look` turns that into rows of numbers, and `Engine.watch` tells the engine which tokens of a text those rows stand in for. Such tokens come from `llm.seen_token`, which makes them from the picture's contents, so two texts only look alike where their pictures are too, and pictures can be remembered and shared like any other text.

- The size is set by the rule the models were trained with, and pictures are brought to it on the GPU by the usual cubic rule.
- Against MLX in 32 bits, on a made-up page through the 35B's encoder: rows 0.5% off on an M3 Ultra and 0.4% on an M5 Max, next to their size. MLX's own run at 16 bits is 6% off.
- Three texts with pictures through two tiny models with random weights, against Transformers: the same 48 tokens after each, and scores within 0.0003.
- On chips without matrix hardware four SIMD groups share each block of keys and values. On those with it, the encoder uses that.

| pixels | M3 Ultra | M5 Max | MLX, M5 Max |
|---|---|---|---|
| 608 x 416 | 0.07 s | 0.03 s | 0.04 s |
| 1024 x 1024 | | 0.17 s | 0.18 s |
| 1536 x 2048 | | 0.97 s | 0.97 s |
| 1700 x 2339 | 2.3 s | | |

Only Qwen 4 35B-A3B's encoder was compared like this. Qwen 3.8 27B's has the same layout, and that model read the made-up page without a mistake.

## Is it right

The tests build small made-up models of all three families and compare the engine with the same arithmetic done plainly on the processor, for 4-bit and 8-bit weights and for each way the small numbers can be stored.

Guessing is tested by writing random texts with random guesses, right and wrong, any number at a time, and comparing with the text worked out by hand. The draft head's guesses are compared with the same arithmetic too. With the real 27B model, `llm-run race` wrote seven texts of up to 256 tokens with and without guesses on both machines, one after a prompt of 4,024 tokens: all came out the same. Both sides read the prompt in the same way.

The kernels that round only run on GPUs with tensor hardware, so run the tests on an M5 too. The tests only try the GPU they run on, and results of the tensor operation are spread over threads differently from M5 on. A mistake there passed every test on an M3 and gave nonsense on an M5, so run `llm-run check` on both kinds after changing a kernel.

Against MLX itself (`llm-run check`), on 8 prompts each, after every token in:

| | tokens in | best next token differs | top-5 scores differ by at most | 64 tokens written per prompt |
|---|---|---|---|---|
| `mlx-community/Qwen3-0.6B-4bit` | 355 | never | 0.053 | all 512 the same |
| `mlx-community/Qwen3.8-27B-4bit` | 401 | never | 0.23 | all 512 the same |

With the 27B prompts read in lots instead, the 64 tokens that follow were also the same for all 8, on both machines.

These were measured before a correction to the running layers: the constant that keeps a division from being by zero now follows Transformers rather than MLX. It moved the 27B's scores by 0.12 at most on two of the prompts, with the same tokens written.

Scores run from about -20 to 30. The comparison is with MLX computing in 32-bit floats. MLX's default, 16-bit floats for the small numbers, disagrees with its own 32-bit run more than this engine does: it parts ways within 64 tokens on 4 of the 8 prompts with the small model and 3 of the 8 with the large one.

### Qwen 4

The reference here is Transformers' own code in 32-bit floats (`apps/llm-run/tools/qwen4_reference.py`).

- **Tiny models** with random weights, one of each kind, 5 to 700 tokens: scores within 0.0003 up to 90 tokens and within 0.08 at 700. The best token differs only where two are nearly tied, at most 2 of the 700 positions.
- **Qwen 4 35B-A3B, 4-bit:** within 0.003 on texts of 5, 15 and 25 tokens, and within 1.5 on others up to 156, with the same best token after every one.
- **That model magnifies rounding.** After 3,674 tokens the best token was the same at 3,208 positions, on both machines, and scores differed by up to 19. Transformers differs from itself just as much, at 489 positions, when its input is nudged by one part in ten thousand. Which experts a token goes to can flip on a tiny difference, which is the likely reason.
- **So the way a text is cut into lots can change the reply's wording.** The same request gives the same reply, but a conversation that goes on from what the engine remembers can read differently from one read afresh. Going back to a remembered point is itself exact: 24 trials at 5,056 tokens gave the very same scores as never having left.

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

Qwen 4 35B-A3B at 4 bits is larger, but a token only goes through a small part of it:

| Qwen4-35B-A3B, 4-bit, tokens a second | M3 Ultra | M5 Max |
|---|---|---|
| one at a time | 128 | 151 |
| **with guesses** (3 at most, `worth` 0.25) | **170** | **226** |
| a story | 146 (before) | 192 |
| code | 180 (before) | 275 |
| code given back with one name changed | | 444 (before: 295) |
| after 4,024 tokens | 154 | 145 to 158 |
| 32 tokens in one pass | 556 | 769 |
| reading 8,192 tokens | 2,524 | 7,030 (before: 5,680) |
| reading 20,480 tokens | | 6,900 (before: 5,080) |

Seven texts of up to 150 tokens, 100 on the M3 Ultra. With guesses and without, all came out the same. "Before" marks figures from the version before this one, which wrote 113 and 157 on the M3 Ultra and 136 and 212 on the M5 Max. Two conversations at once gained less, 2%: 229 tokens a second together on the M5 Max, where it was 224.

Most of the gain is from small steps whose sizes are fixed when the kernels are compiled. An array looked up with a number known only at run time goes to slow memory; with fixed sizes and unrolled loops everything stays in registers, and the same step takes a third to two thirds of the time.

Tried on the M5 Max, and left out:
- **Guessing on the Neural Engine.** It takes 0.12 ms to start and reads weights at about 145 GB a second, also while the GPU is busy. The draft head picks among 256 experts, which doesn't suit it. A published dense drafter that guesses a block at once (DFlash) would, but got 2.4 tokens a check with 3 guesses and 2.6 with 7, where the draft head gets about 2.8 with 3. It would only draw level if its guesses cost nothing.
- **Reading partly on the Neural Engine.** The dense part is 10 ms of the 393 that 2,048 tokens take, and handing it over twice a layer costs about as much.
- **Reading 4,096 or 8,192 tokens in one pass.** The experts get 15% faster with 4,096, but everything else outgrows the GPU's cache: the pass as a whole is 2% slower, and 12% with 8,192.
- **Feeding one tensor multiply straight into the next.** What that saves is writing and reading the numbers in between, at most 1% of reading.
- **Up to 7 guesses from the draft head.** Slower over the seven texts, 202 against 224: they cost too much to make. Free ones are worth it, see `Engine.copied`.

Reading a prompt with the 27B, 512 tokens a pass:

| tokens a second | after 100 tokens | after 4,000 | after 16,000 | 4,024 tokens, start to end | 8,000 tokens, start to end |
|---|---|---|---|---|---|
| M3 Ultra | 410 | 390 | 336 | 408 | 399 |
| M5 Max | 900 | 838 | 662 | 893 | 860 |

MLX, by the length of its lots, reads 260 to 440 on the M3 Ultra and 650 to 1,170 on the M5 Max, so on the M5 Max it is still ahead. These are from before the M5 rounded to 8 bits: since then it reads 8,192 tokens at 950 a second, where the build before did 750 to 805 on the same day.

The M5 Max slows by up to a tenth as it warms up, which is why its one-at-a-time figures here are below the table above. One token at a time, the large model is held back mostly by memory: a token reads about 14.4 GB of weights. On the M5 Max a kernel that does nothing else read 575 GB a second, which would allow about 40 tokens a second, so this engine is at about 84% of what one token at a time can reach there. The small one is mostly overhead, and there MLX is still ahead. What was learned getting this far:

- A pass that reads 100 MB of weights loses 10 to 20 microseconds filling and draining the GPU. Letting passes that don't need each other overlap hides some of that.
- A GPU thread that reads many numbers in a row is slow, about 0.1 microseconds a read. Kernels are quick when many threads each read a little.
- Describing the job costs about a millisecond for a large model. Writing the next one out while the GPU works (`Gpu.ready`) hides nearly all of it.

## Limits

- **Long prompts** are read a little slower than by oMLX 0.8.10rc1, a server built on MLX that rounds to 8 bits too. Seconds to the first text on an M5 Max, both servers by turns:

  | tokens | 1,000 | 2,000 | 4,000 | 8,000 | 32,000 | 110,000 |
  |---|---|---|---|---|---|---|
  | this engine | 0.19 | 0.33 | 0.59 | 1.20 | 5.2 | 18.2 |
  | oMLX | 0.20 | 0.32 | 0.59 | 1.11 to 1.13 | 4.6 to 4.9 | 16.8 |
- **Lots of 128 far into a text are slow on GPUs before the M5.** After 14,000 tokens an M3 Ultra reads 237 tokens a second that way, since attention gives its many cores too little to do side by side. Lots of 512 read about 340.
- **Guessing right after a long read:** the draft head has nothing to go on until one more token is through, so the first token after a prompt is never guessed.
- **Models:** the three families above, text only, in MLX's standard packing at 4 or 8 bits. Files that mix widths within a layer's feed-forward step, other families and unpacked weights are refused with a reason.
- **Guessing** with `advance` and `verify` only works with always taking the best token. With a temperature, use `offer` and `accept`, as `llm-serve` does.
- **Choosing by chance** costs next to nothing with `Engine.likely`, about 2 microseconds a token. When too many tokens are likely, or it is too close to call, every score is read instead, which takes some tenths of a millisecond.
- **Qwen 4's experts** are read from memory for each token apart, so several tokens at once gain less than with the 27B.
- **Memory:** keys and values are kept as 16-bit floats: 115 KB a token for Qwen3-0.6B, 66 KB for the 27B, plus about 280 MB for its running layers.
- New, so expect the API to change.
