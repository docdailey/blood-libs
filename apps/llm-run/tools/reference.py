"""Reference answers from MLX and the tokenizers library, for `llm-run check` and `llm-run check-tokens`.

usage: python3 reference.py MODEL_DIR OUT_DIR     (needs mlx-lm)
Writes OUT_DIR/tokens.jsonl (text -> ids, and the text those ids turn back into) and
OUT_DIR/forward.json (per prompt: ids, top-5 next-token scores at every position for exact float32 math
and for MLX's default precision, and a greedy continuation), plus last-position scores as raw float32.
"""
import json, random, sys, os
import numpy as np
import mlx.core as mx
from mlx_lm import load

model_dir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
model, tok = load(model_dir)
hf = tok._tokenizer if hasattr(tok, "_tokenizer") else tok
back = hf.backend_tokenizer

# ---- tokenizer cases: hand-written, then random mixes of character classes ----
fixed = [
    "Hello, world!", "hello", " hello", "  hello  ", "Hello World", "don't stop", "I'M HERE, he'll go; they've gone. it's 'quoted'",
    "The quick brown fox jumps over the lazy dog.", "12345 67890", "3.14159 and 2,718", "x=1+2*3/4-5", "a\nb", "a\n\nb", "a \n b", "a\r\nb", "  \n  \n  x",
    "tab\tseparated\tvalues", "trailing space ", "trailing newline\n", "\n\nleading", "    indented code\n        more", "",
    " ", "  ", "\n", "\t", "...", "!!!???", "@user #tag $5.00 50% a&b (c) [d] {e} <f>", "https://example.com/path?q=1&r=2#frag", "email@example.com",
    "snake_case camelCase PascalCase kebab-case", "CONSTANT_VALUE = 0xFF", "def f(x):\n    return x ** 2\n", "naïve café résumé", "Ångström ñandú",
    "日本語のテキスト", "中文文本测试", "한국어 텍스트", "Привет, мир!", "مرحبا بالعالم", "שלום עולם", "ไทย ภาษา", "हिन्दी भाषा", "emoji 😀🎉👍🏽 text", "mixed 日本 and English 123",
    "①②③ Ⅷ ½ ²", "a\u0301 e\u0301 (combining)", "zero\u200bwidth", "non\u00a0breaking", "em\u2003space", "line\u2028sep", "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
    "<think>\n\n</think>\n\nAnswer", "<|endoftext|>", "text<|im_end|>more", "<tool_call>{\"name\": \"f\"}</tool_call>", "a<b>c</b>", "< think >", "It's 9:30am; I'd say 'ok'.",
    "A" * 200, "ab " * 100, " " * 50, "\n" * 20, "word" + " " * 9 + "word", "x  y   z    w", "End.\n\n\nNew para.", "'s 't 're 've 'm 'll 'd", "'S 'T 'RE 'VE 'M 'LL 'D", "can't won't I'll",
]
pools = [
    "abcdefghijklmnopqrstuvwxyz", "ABCDEFGHIJKLMNOPQRSTUVWXYZ", "0123456789", " ", "  ", "\n", "\t", "\r\n", ".,;:!?'\"-_()[]{}<>/\\|@#$%^&*+=~`",
    "àéîõüçñßøåæœ", "αβγδεζηθλμπσω", "абвгдежзиклмн", "日本語中文漢字仮名かなカナ", "한글조선", "אבגדה", "ابتثج", "กขคง", "अआइईक", "😀🎉👍🔥💯", "\u0301\u0308\u200b\u00a0\u2003", "①②③½²³¼Ⅷ",
]
rng = random.Random(7)
rand = []
for _ in range(3000):
    parts = []
    for _ in range(rng.randint(1, 12)):
        p = rng.choice(pools if rng.random() < 0.5 else pools[:9])
        parts.append("".join(rng.choice(p) if len(p) > 2 else p for _ in range(rng.randint(1, 6))))
    rand.append("".join(parts))
with open(out + "/tokens.jsonl", "w") as f:
    for text in fixed + rand:
        ids = hf.encode(text, add_special_tokens=False)
        f.write(json.dumps({"text": text, "ids": ids, "back": hf.decode(ids)}, ensure_ascii=False) + "\n")
print("tokenizer cases", len(fixed) + len(rand))

# ---- forward cases ----
def chat(user, think=False):
    return hf.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True, enable_thinking=think)
prompts = [
    "The capital of France is",
    "Once upon a time, in a small village by the sea, there lived",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    chat("What is 2 + 2? Answer with one word."),
    chat("Write one sentence about the moon."),
    chat("List three colors.", think=True),
    "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,",
    " ".join(["The sun rose over the hills and the birds began to sing."] * 12),
]
def run(dtype_name):
    rows = []
    for text in prompts:
        ids = hf.encode(text, add_special_tokens=False)
        logits = model(mx.array([ids]))[0].astype(mx.float32)
        mx.eval(logits)
        a = np.array(logits)
        top = np.argsort(-a, axis=-1)[:, :5]
        rows.append({"ids": ids, "top_ids": top.tolist(), "top_vals": np.take_along_axis(a, top, axis=-1).tolist(), "last": a[-1]})
    return rows
def greedy(ids, n):
    from mlx_lm.models.cache import make_prompt_cache
    cache = make_prompt_cache(model); outs = []
    logits = model(mx.array([ids]), cache=cache)[0, -1]
    for _ in range(n):
        t = int(mx.argmax(logits).item()); outs.append(t)
        logits = model(mx.array([[t]]), cache=cache)[0, -1]
    return outs
res = {"model": os.path.basename(model_dir.rstrip("/")), "prompts": prompts, "cases": []}
default_rows = run("default"); default_gen = [greedy(r["ids"], 64) for r in default_rows]
param_dtypes = sorted({str(v.dtype) for _, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters())})
model.set_dtype(mx.float32)
exact_rows = run("float32"); exact_gen = [greedy(r["ids"], 64) for r in exact_rows]
for i, text in enumerate(prompts):
    exact_rows[i]["last"].astype("<f4").tofile(out + "/last-%d.f32" % i)
    res["cases"].append({"text": text, "ids": exact_rows[i]["ids"],
                         "exact": {"top_ids": exact_rows[i]["top_ids"], "top_vals": exact_rows[i]["top_vals"], "greedy": exact_gen[i]},
                         "default": {"top_ids": default_rows[i]["top_ids"], "top_vals": default_rows[i]["top_vals"], "greedy": default_gen[i]}})
res["param_dtypes"] = param_dtypes
json.dump(res, open(out + "/forward.json", "w"))
for i, c in enumerate(res["cases"]):
    same = sum(1 for a, b in zip(c["exact"]["greedy"], c["default"]["greedy"]) if a == b)
    agree = sum(1 for a, b in zip(c["exact"]["top_ids"], c["default"]["top_ids"]) if a[0] == b[0])
    print("case %d: %3d tokens | default vs exact: next-token choice agrees at %d/%d positions, greedy first %d/64 the same | exact greedy text: %r" % (i, len(c["ids"]), agree, len(c["ids"]), next((k for k, (a, b) in enumerate(zip(c["exact"]["greedy"], c["default"]["greedy"])) if a != b), 64), hf.decode(c["exact"]["greedy"])[:70]))
print("parameter dtypes as loaded:", param_dtypes)
