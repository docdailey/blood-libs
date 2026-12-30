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

- `POST /v1/chat/completions`, with `stream` or without. It reads `messages`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`, `tools`, `tool_choice`, `parallel_tool_calls`, `reasoning_effort`, and `chat_template_kwargs.enable_thinking`. Thinking comes apart from the reply, as `reasoning_content`.
- `GET /v1/models` and `GET /health`.

Without a `temperature` it always takes the best token, where OpenAI's would use 1. Images, JSON mode and more than one reply are refused rather than ignored. The `model` in a request is not looked at.

## Tools

A request can offer `tools` of type `function`. Calls come back as `tool_calls`, each as soon as it is complete when streaming, with the reason `tool_calls`; send the results as messages of role `tool`. An input is sent on as a number, an object and so on unless the tool's description calls it a string.

- It works with models trained to write calls between `<function=` marks, as Qwen 3.5 and later do, and refuses tools for others.
- `tool_choice` may be `auto`, `none`, `required` or one of the tools. For the last two the start of the call is written for the model, which then can't think first.
- Nothing forces a call to fit its description, so check the inputs before use.
- Conversations are written out as the models' own templates do it. On 1,500 made-up conversations with tools, calls, results and thinking, the text was the same as from the templates of Qwen 3.5 and 3.8.

## How it works

- **Replies are written side by side.** One task owns the GPU. Each pass takes every reply a token further, up to 32 tokens in all, and places left over go to guesses.
- **Prompts are read in between,** 128 tokens at a time (512 while nobody is writing), so a long one doesn't hold up the replies being written. The shortest goes first, mostly.
- **Conversations stay in the model.** A request that goes on from one of them only has its new part read. After a 2,900-token conversation on an M3 Ultra, the first text came after 0.29 seconds instead of 7.6. When places or memory run out, the one unused the longest makes way.
- **Conversations share how they start.** One that begins with the same tools and instructions as another takes that part over from it. With 5,000 tokens of instructions on an M3 Ultra, the first text of a second conversation came after 0.25 seconds instead of 12.9.
- **A client that hangs up** stops its reply if it was streaming. Otherwise the reply is still written to its end, so set `max_tokens`.

## Limits

- More requests than `--talks` wait in line. A reply that finds no memory left ends early, with `length` as its reason.
- Conversations only share the tools and the system message, from 128 tokens on, and only while one that has them is still in the model.
- Marks such as `<|im_end|>` inside a message or a tool's result count as marks. Take them out of text you don't trust, or it can pass itself off as another message.
- With several replies at once the numbers round a little differently, so where two tokens score the same to three decimals a reply may take the other one.
- No keys and no encryption, so it only listens on this machine, and refuses requests under another host name, which a web page could otherwise make a browser send.
- One request for each connection.
