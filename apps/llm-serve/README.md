# llm-serve

Serves a language model over HTTP from an Apple GPU, in the form of OpenAI's chat completions, on top of [`llm-metal`](../../pkg/llm-metal). It answers programs on the same machine only.

```sh
blood build llm_serve.main --release -o llm-serve
./llm-serve models/Qwen3.8-27B-4bit --draft models/Qwen3.8-27B-head
curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

- `--port N` (8080), `--room N` tokens for a conversation with its reply (32768), `--name NAME` for the model (its folder's name).
- `--draft HEAD` guesses ahead with a draft head, and `--guesses N` limits how many tokens at a time. A guess only stands if it is the token that would have been picked anyway, so replies stay what they would be, at any temperature.
- `--talks N` conversations kept in the model at once (8), and `--memory N` tokens for all of them together (as many as `--room`).

## What it answers

- `POST /v1/chat/completions`, with `stream` or without. It reads `messages`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`, and `chat_template_kwargs.enable_thinking`. Thinking comes apart from the reply, as `reasoning_content`.
- `GET /v1/models` and `GET /health`.

Without a `temperature` it always takes the best token, where OpenAI's would use 1. Tools, images, JSON mode and more than one reply are refused rather than ignored. The `model` in a request is not looked at.

## How it works

- **Replies are written side by side.** One task owns the GPU. Each pass takes every reply a token further, up to 32 tokens in all, and places left over go to guesses.
- **Prompts are read in between,** 128 tokens at a time, so a long one doesn't hold up the replies being written. The shortest goes first, mostly.
- **Conversations stay in the model.** A request that goes on from one of them only has its new part read. After a 2,900-token conversation on an M3 Ultra, the first text came after 0.29 seconds instead of 7.6. When places or memory run out, the one unused the longest makes way.
- **A client that hangs up** stops its reply if it was streaming. Otherwise the reply is still written to its end, so set `max_tokens`.

## Limits

- More requests than `--talks` wait in line. A reply that finds no memory left ends early, with `length` as its reason.
- Two conversations that only start alike, with the same instructions say, don't share that part: each reads it.
- With several replies at once the numbers round a little differently, so where two tokens score the same to three decimals a reply may take the other one.
- No keys and no encryption, so it only listens on this machine, and refuses requests under another host name, which a web page could otherwise make a browser send.
- One request for each connection.
