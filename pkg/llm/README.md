# llm

Reads the files a language model comes in, in pure Blood: no C, and no access to files or anything else. You hand it bytes.

- **Weights:** `llm.header_len` and `llm.tensors` read a safetensors header: every tensor's name, number type, shape and where its bytes are in the file. Nothing is copied.
- **Settings:** `llm.Settings.from_json` reads a model's `config.json`.
- **Vocabulary:** `llm.Tokenizer.from_json` reads a `tokenizer.json`. `encode` turns text into tokens, `decode` turns them back, and `feed` gives text a token at a time, holding back a character until all its bytes are in.
- **N-gram tables:** `llm.Grams` works out which rows of a Qwen 4 model's n-gram tables belong to the last few tokens.
- **Pictures:** `llm.Sight` is the shape of a model's picture encoder, `llm.fit` the size a picture should have for it, and `llm.seen_token` makes tokens that stand for a picture's rows. The encoder itself is in `llm-metal`.
- **Choosing the next token:** `llm.Sampler` picks from a model's scores by temperature, top-k and top-p, repeatably from a seed. `Sampler.dice` and `llm.luck` tell whoever guesses along what the dice will add to each token's score. `llm.best` is the plain maximum.
- **Conversations:** `llm.Style.of` finds out how a model wants to be talked to. Its `prompt` writes messages out in ChatML, with tools, calls and results, in the way of Qwen 3, of 3.5 to 3.8, or of 4, and `opening` is how the reply starts. `llm.Calls` finds the tool calls in a reply that comes in pieces.
- **JSON:** `llm.Form` is what a reply has to be, any object or what a JSON Schema describes, and `llm.Filling` picks only tokens that fit it.

```sh
blood pkg add github:docdailey/blood-libs@v0.10.0 --path pkg/llm --name llm
```

```blood
let t = llm.Tokenizer.from_json(std.sys.Fs.read("tokenizer.json")?)?
let ids = t.encode("Hello, world!")
dbg(t.decode(ids))
```

To run a model, see [`llm-metal`](../llm-metal).

## What the vocabulary reader covers

Byte-level BPE vocabularies that cut text by either of the two rules Qwen uses (they differ in whether a combining mark counts as a letter), with or without Unicode composition (NFC) first. Other schemes are refused with a reason rather than read wrongly. The cutting rule is written out by hand rather than run through a regular-expression engine, and the Unicode tables (letters, numbers, marks, white space, composition) are generated from Unicode 16 by `tools/unicode_tables.py`.

Checked against the `tokenizers` library on Qwen3's vocabulary of 151,669, Qwen 3.8's of 248,077 and that of Qwen 4 35B-A3B: 3,070 texts in a dozen scripts, with emoji, combining marks, odd white space and the model's own marks, all became the same tokens and turned back into the same text. On an M3 Ultra the vocabulary loads in 60 ms and text is cut at about 7.8 million tokens a second on one thread.

## Limits

- Two cutting rules and one kind of vocabulary, as above.
- `encode` turns every mark written in the text (such as `<|im_end|>`) into its token. For text from someone else use `Written`, which keeps apart what is yours and what isn't, and `encode_written`. `Style.prompt` does so for a conversation.
- New, so expect the API to change.
