"""How fast MLX itself runs a model, one token at a time.

usage: python3 mlx_speed.py MODEL_DIR     (needs mlx-lm)
"""
import sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
model, tok = load(sys.argv[1])
hf = tok._tokenizer
ids = hf.encode(hf.apply_chat_template([{"role": "user", "content": "Write a long story about a lighthouse keeper."}], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False)
for label in ("default precision", "float32"):
    if label == "float32": model.set_dtype(mx.float32)
    for rep in range(3):
        cache = make_prompt_cache(model)
        logits = model(mx.array([ids]), cache=cache)[0, -1]
        mx.eval(logits)
        t0 = time.perf_counter(); n = 300
        for _ in range(n):
            t = int(mx.argmax(logits).item())
            logits = model(mx.array([[t]]), cache=cache)[0, -1]
        mx.eval(logits)
        dt = time.perf_counter() - t0
        print("%s: %d tokens, %.1f a second (%.2f ms each)" % (label, n, n / dt, dt / n * 1000))
