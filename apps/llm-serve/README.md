# llm-serve

Serves a language model over HTTP from an Apple GPU, in the form of OpenAI's chat completions, on top of [`llm-metal`](../../pkg/llm-metal). It answers programs on the same machine only.

```sh
blood build llm_serve.main --release -o llm-serve
./llm-serve models/Qwen3.8-27B-4bit --draft models/Qwen3.8-27B-head
curl localhost:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'
```

- `--port N` (8080), `--room N` tokens for a conversation with its reply (32768), `--name NAME` for the model (its folder's name).
- `--draft HEAD` guesses ahead with a draft head, and `--guesses N` limits how many tokens at a time. A guess only stands if it is the token that would have been picked anyway, so replies stay what they would be, at any temperature.
- `--also HOST` also answers requests that name this host, for when something on this machine passes them on from elsewhere. Give it once for each name or address. The server itself still only listens on this machine.
- `--idle keep` (the usual) keeps the model ready for the GPU, so that the first text after a pause comes after 0.1 seconds rather than 0.7. That memory is then never free for other programs. `--idle free` leaves it to the system.
- `--reading quick` (the usual) rounds more while a long prompt is read on an M5, as [`llm-metal`](../../pkg/llm-metal) describes, and `--reading exact` doesn't.
- `--readers DIR` adds two more readers for documents, see below.
- `--sight off` leaves out the picture encoder, for a model that has one (0.9 GB for Qwen 4 35B-A3B).
- `--talks N` conversations kept in the model at once (8), and `--memory N` tokens for all of them together (as many as `--room`).

## What it answers

- `POST /v1/chat/completions`, with `stream` or without. It reads `messages`, `max_tokens` or `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop`, `stream_options.include_usage`, `tools`, `tool_choice`, `parallel_tool_calls`, `response_format`, `reasoning_effort`, and `chat_template_kwargs.enable_thinking`. Thinking comes apart from the reply, as `reasoning_content`. `reasoning_effort` may be `low`, `medium`, `high` or `xhigh`; a model that knows fewer steps takes the nearest.
- `POST /v1/ocr` reads documents, see below.
- `GET /v1/models` and `GET /health`.

Without a `temperature` it always takes the best token, where OpenAI's would use 1. More than one reply, sound, and files by web address are refused rather than ignored. The `model` in a request is not looked at.

## Pictures, PDFs and videos

Messages from the user or a tool can have parts besides `text`, for models with a picture encoder that [`llm-metal`](../../pkg/llm-metal) knows:

- `image_url`, with a `detail` of `low` (at most 0.26 million pixels), `auto` (2.4) or `high` (4.2). JPEG, PNG, WebP, HEIC, GIF, TIFF and whatever else the system reads; photos are turned the way up they were taken, and see-through parts are white.
- `video_url`: two frames a second, at most 128 in all, each pair with its time before it. There is no sound.
- `file` with `file_data`: a PDF, every page as a picture.

Files come along in the request as `data:` URLs in base64, up to 128 MB in all. The server never fetches an address. Every 1,024 pixels are a token (a video's pair of frames counts once), so a picture takes 64 to 4,096. A follow-up doesn't look at its pictures again, and neither does another conversation that starts with the same ones.

## Reading documents

`POST /v1/ocr` turns pictures and PDFs into Markdown, in the form of Mistral's OCR interface:

```sh
echo "{\"document\":{\"type\":\"document_url\",\"document_url\":\"data:application/pdf;base64,$(base64 -i letter.pdf)\"}}" > ask.json
curl localhost:8080/v1/ocr -d @ask.json
```

- `document` is a `document_url` or an `image_url`. `pages` picks pages, from 0. `prompt` replaces the built-in instructions, `max_pixels` a page's 4.2 million, and `max_tokens` its 8,192. Annotations and cut-out images are refused.
- Each page is a short conversation of its own, and four go through the model side by side, always with the best-scoring token. Empty margins are left out, and small pictures enlarged.
- **Proofreading:** macOS's own text recognition, through [`vision`](../../pkg/vision), reads each page too. If the model left out much of what that found, went round in circles, or wrote something else entirely, it looks again at another size. Lines still missing are put in where they belong, never inside a table. `proof` in the reply has the lines `added`, and as `unsure` the numbers only the model saw. Words only the model saw aren't pointed out. `"proofread": false` turns it all off.
- **More readers:** with `--readers DIR`, PaddleOCR's small networks and Tesseract's read each page as well, on the processor while the model is at work, through [`ppocr`](../../pkg/ppocr) and [`tesseract`](../../pkg/tesseract). Neither program is needed, only the files `ch_PP-OCRv4_det_infer.onnx`, `ch_PP-OCRv4_rec_infer.onnx` and, if wanted, `eng.traineddata` in that folder. All readers start at the same time as the model, and then vote on the numbers. A line that only macOS found is put in only if its numbers are confirmed. One that any reader has too is no longer `unsure`. One that two readers have and the text doesn't is in `missed`; but if it differs in a single digit from one that only the model has, it takes that one's place, and `mended` has both.
- `pages` in the reply has each one's `markdown`, and a `finish_reason`: `stop`, `length`, or `repetition` for a page where the model kept going round in circles, which is then cut there.
- The reply comes when all pages are done. In a new build, the first document may wait half a minute for the system's recognition to get ready.

Numbers found, and how many of those given were right, on public forms, statements and bills at 150 dots an inch. The second set was not looked at while this was made:

| | 63 pages | 63 other pages |
|---|---|---|
| Qwen 4 35B-A3B alone | 88.9%, 98.8% right | not measured |
| macOS alone | 93.6%, 96.8% right | 92.7%, 94.4% right |
| PaddleOCR's networks alone | 83.5%, 96.1% right | 87.8%, 94.7% right |
| Tesseract's network alone, on PaddleOCR's lines | 93.0%, 96.8% right | 95.6%, 95.0% right |
| the model with all readers, M5 Max, macOS 27.3 | 96.2%, 98.7% right | 98.9%, 96.8% right |

The 126 pages took 11 minutes, six at a time; half were done within 27 seconds, and the slowest, a page of tables, took two minutes. Of the numbers of two digits and more, 17 were left `unsure`, and 9 of those aren't in the answers.

On that machine macOS's recognizer ends some numbers in stray letters, which it doesn't on an M3 Ultra with macOS 27.2, whatever languages it is told to expect. Before lines had to be confirmed, that brought wrong numbers into the text. Without `--readers` it still can.

Rows of dots that lead to a box or a page number can keep the model going without end. After about a hundred the row is cut and the next line begun; the picture isn't read again for that. Six readings at once of a form with some forty such rows took 77 seconds instead of 181, and found 95% of its words instead of 88%. A table begun as LaTeX is begun again as HTML, unless `prompt` is given. Some readings still draw a form's blank lines in LaTeX.

Without proofreading, a trial with made-up pages of random dictionary words and numbers, so that nothing can be guessed from what is around it. Qwen 4 35B-A3B at 4 bits on an M5 Max with its draft head; characters wrong, of all:

| page | 1.6 million pixels | 4.2 million (the usual) |
|---|---|---|
| prose, 11 point | 1.5% | 0.3% |
| two columns, 7.5 point | 5.6% | 1.1% |
| table of 28 rows | 0.2% | 0.1% |
| scan at 150 dots an inch, noisy and a degree off | 0.8% | 0.6% |
| seconds for the first three together | 15 | 21 |

Mistakes look plausible: a rare word becomes a commoner one, or a name loses a letter. Check what matters.

## Tools

A request can offer `tools` of type `function`. Calls come back as `tool_calls`, each as soon as it is complete when streaming, with the reason `tool_calls`; send the results as messages of role `tool`. An input is sent on as a number, an object and so on unless the tool's description calls it a string.

- It works with models trained to write calls between `<function=` marks, as Qwen 3.5 and later do, and refuses tools for others.
- `tool_choice` may be `auto`, `none`, `required` or one of the tools. For the last two the start of the call is written for the model, which then can't think first.
- Nothing forces a call to fit its description, so check the inputs before use.
- Conversations are written out as the models' own templates do it. On 1,500 made-up conversations with tools, calls, results and thinking, the text was the same as from the templates of Qwen 3.5 and 3.8. For Qwen 4, 80 conversations came to the same number of tokens as with its own template.

## JSON

`response_format` holds a reply to JSON: `{"type":"json_object"}` to any object, and `{"type":"json_schema","json_schema":{"name":"...","schema":{...}}}` to what a schema describes.

- The model can only pick tokens that fit, so a reply that ends by itself always parses and always follows the schema. One cut short, by `max_tokens` or by a text in `stop`, ends in the middle, with the reason `length` for the first. Whether what it says is true is another matter.
- It follows `type`, `properties`, `required`, `additionalProperties`, `items`, `minItems`, `maxItems`, `minLength`, `maxLength`, `minimum`, `maximum`, their exclusive forms, `enum`, `const`, `anyOf`, `oneOf` and `$ref` within the schema. Anything it can't hold a reply to, such as `pattern`, is refused by name. `format` and `description` are only remarks to the model.
- It is stricter than a schema in places: fields come in the order they are listed, none are added to those, `oneOf` is read as `anyOf`, and a number with bounds has at most 15 digits.
- The schema is also put into the instructions, so the model knows what is wanted.
- Thinking comes first, as ever. With `tools`, the model may call one instead. If it starts a block of code, that counts as having chosen JSON. Models still make needless calls here: over 6 questions that needed no tool, asked 8 times each, Qwen 4 35B-A3B made 3 in 48 and Qwen 3.8 27B 25. Leave out tools a question can't need.
- It costs no speed worth measuring: 70 tokens a second for a table of 25 rows on an M3 Ultra, the same as without. In a trial with 4,500 made-up schemas, all 26,784 texts written at random within the rules were valid by an independent checker.

## How it works

- **Replies are written side by side.** One task owns the GPU. Each pass takes every reply a token further, up to 32 tokens in all, guesses included. How many guesses are worth their time depends on the text and on how many replies share the pass, so the server learns that as it goes: with many replies it soon stops guessing.
- **Prompts are read in between,** 1,024 tokens at a time (2,048 while nobody is writing), so a long one doesn't hold up the replies being written for long: 0.22 seconds at most with Qwen 4 35B-A3B on an M5 Max. The shortest goes first, mostly, and others that fit go along in the same pass.
- **Conversations stay in the model.** A request that goes on from one of them only has its new part read. After a 2,900-token conversation on an M3 Ultra, the first text came after 0.29 seconds instead of 7.6. When places or memory run out, the one unused the longest makes way.
- **Conversations share how they start.** One that begins with the same tools and instructions as another takes that part over from it. With 5,000 tokens of instructions on an M3 Ultra, the first text of a second conversation came after 0.25 seconds instead of 12.9.
- **A client that hangs up** stops its reply if it was streaming. Otherwise the reply is still written to its end, so set `max_tokens`.

## How fast

Qwen 4 35B-A3B at 4 bits on an M5 Max, with its draft head, `--guesses 3` and a temperature of 0.7. Everyone asks for about 600 words at the same moment, and the reading of the questions counts too. Two rounds, with pauses to let the chip cool: a warm one is up to 15% slower.

| replies at once | tokens a second in all | first text after |
|---|---|---|
| 1 | 174 to 182 | 0.07 s |
| 1, writing code | 233 to 239 | |
| 2 | 253 to 255 | 0.1 s |
| 4 | 365 to 373 | 0.2 s |
| 8 | 412 to 440 | 0.2 s |
| 16 | 481 to 491 | 0.2 to 0.4 s |

The first text after a prompt of 8,000 tokens comes in 1.2 seconds, and after one of 110,000 in 18. While another reply is being written those 8,000 take 2.0 seconds, and the other reply goes on at 120 to 145 tokens a second over its whole length.

## Limits

- More requests than `--talks` wait in line. A reply that finds no memory left ends early, with `length` as its reason.
- Conversations only share the tools and the system message, from 128 tokens on, and only while one that has them is still in the model.
- A mark such as `<|im_end|>` inside a message, a tool's description or a tool's result is only text, and a reply can quote a tool call without making it. That makes forged messages work less often, not never: with Qwen 3.8 27B, 10 of 15 forged questions in a tool's result were still followed (15 of 15 when the marks counted), and so were all 15 that asked without any marks. Treat a reply that has read text you don't trust as untrusted too, and check what a call would do before you let it.
- With several replies at once the numbers round a little differently, so where two tokens score the same to three decimals a reply may take the other one.
- Qwen 4 35B-A3B magnifies such rounding, so with it a conversation that goes on from what is remembered may be worded differently from the same one read afresh. `--reading exact` makes that rarer.
- A picture is encoded in one go, which takes up to about 3 seconds for the largest, and replies being written wait for it.
- A video or a long PDF is turned into pixels before its request gets in line, in memory of its own.
- No keys and no encryption, so it only listens on this machine, and refuses requests under another host name, which a web page could otherwise make a browser send.
- One request for each connection.
