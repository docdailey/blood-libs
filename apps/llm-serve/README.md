# llm-serve

Serves a language model over HTTP from an Apple GPU, in the form of OpenAI's chat completions, on top of [`llm-metal`](../../pkg/llm-metal). It answers programs on the same machine only.

```sh
blood build llm_serve.main --release -o llm-serve
./llm-serve models/Qwen3.8-27B-4bit --draft models/Qwen3.8-27B-head
curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

- `--port N` (8080), `--room N` tokens for a conversation with its reply (32768), `--name NAME` for the model (its folder's name).
- `--draft HEAD` guesses ahead with a draft head, and `--guesses N` limits how many tokens at a time. It speeds up requests with temperature 0 and never changes their text.

## What it answers

- `POST /v1/chat/completions`, with `stream` or without. It reads `messages`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`, and `chat_template_kwargs.enable_thinking`. Thinking comes apart from the reply, as `reasoning_content`.
- `GET /v1/models` and `GET /health`.

Without a `temperature` it always takes the best token, where OpenAI's would use 1. Tools, images, JSON mode and more than one reply are refused rather than ignored. The `model` in a request is not looked at.

## How it works

- **One task owns the GPU** and answers requests in the order they came. Up to 64 connections are looked after meanwhile, each by a task of its own.
- **The last conversation stays in the model.** A request that starts the same way only has its new part read. After a 2,900-token conversation on an M3 Ultra, the first text came after 0.26 seconds instead of 7.6. Another conversation in between takes that place.
- **A client that hangs up** stops its reply if it was streaming. Otherwise the reply is still written to its end, so set `max_tokens`.

## Limits

- One reply is written at a time; the others wait.
- No keys and no encryption, so it only listens on this machine, and refuses requests under another host name, which a web page could otherwise make a browser send.
- One request for each connection.
