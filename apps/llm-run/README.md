# llm-run

Answers a prompt with a language model on an Apple GPU, and checks the engine ([`llm-metal`](../../pkg/llm-metal)) against reference answers.

```sh
blood build llm_run.main --release -o llm-run
./llm-run run MODEL "Why is the sky blue?"
```

`MODEL` is a folder in MLX's format, such as [`mlx-community/Qwen3-0.6B-4bit`](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit), holding `config.json`, `tokenizer.json` and `model.safetensors`.

- `run MODEL PROMPT` writes the answer as it comes, then how fast it went. `--max N` limits the tokens written (256). `--temp`, `--top-p`, `--top-k` and `--seed` choose how the next token is picked; without them the best one is always taken. `--think` lets a Qwen 3 model think first. `--raw` continues the text as given instead of treating it as a question. `--room N` sets how many tokens fit (4096). `--draft HEAD` guesses ahead with the draft head in folder HEAD, which writes the same text sooner, and `--guesses N` limits how many at a time (7).
- `run MODEL --see FILE PROMPT` shows the model a picture, a PDF or a video first; give `--see` once for each. `--pixels N` limits a picture's or page's pixels (2,359,296).
- `check MODEL FORWARD.json` puts each case's tokens through the model and compares, after every token, the best next tokens and their scores with the reference, then the tokens that follow when the best is always taken. Then it reads the same text in lots, as a prompt is read, and compares the tokens that follow again.
- `drift MODEL FORWARD.json KEPT` measures how far reading in lots moves the scores: 40 beginnings of the longest text there, against the same text a token at a time and against the reference. It keeps the scores of the slow way in the file `KEPT`, and uses them from there the next time: name a new file after changing how single tokens go through.
- `crowd MODEL TOKENS TALKS EACH` times a pass that serves several conversations, and each kind of step in it. `profile` does that for one.
- `read MODEL TOKENS [HEAD] [FILE]` times reading a long text, a real one if there is a `FILE`.
- `check-tokens MODEL CASES.jsonl` compares text-to-token results with a reference.
- `race MODEL HEAD CASES.json [TOKENS] [GUESSES] [WORTH...]` writes the same texts with and without guessing, compares them and times both. Each case holds a `name` and the prompt's `ids`.
- `profile MODEL [TOKENS] [TOGETHER]` shows how long a token, or TOGETHER tokens at once, take with that many before them, and what each kind of GPU pass costs.
- `read MODEL [TOKENS] [HEAD]` times reading a text of that length, piece by piece.

The reference files for `check` and `check-tokens` come from MLX and the `tokenizers` library: `python3 tools/reference.py MODEL OUT` writes them. They are made from a downloaded model, so they are not kept in this repository. `tools/mlx_speed.py MODEL` times MLX itself for comparison.

For Qwen 4 the reference is Transformers: `python3 tools/qwen4_reference.py answers MODEL OUT` writes the same files, and `make OUT dense` or `make OUT experts` first makes a tiny model with random weights to try. A real model is unpacked in full for this, at 4 bytes a weight.

`tools/draft_head.py ORIGINAL.safetensors... HEAD` makes a draft head from the original weights of a model that comes with one. For Qwen 3.8 27B that is the last of the files in [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B), and for Qwen 4 35B-A3B the last three.
