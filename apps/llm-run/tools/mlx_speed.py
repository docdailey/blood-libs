"""How fast MLX itself writes, with mlx-lm's own generator, which prepares each token while the one before it runs.

usage: python3 mlx_speed.py MODEL_DIR [TOKENS_IN ...]     (needs mlx-lm)
"""
import sys
from mlx_lm import load, stream_generate
model, tok = load(sys.argv[1])
hf = tok._tokenizer
text = " ".join("Lamp %d was lit at dusk and the keeper wrote its number in the book." % i for i in range(20000))
every = hf.encode(text, add_special_tokens=False)
for n in [int(x) for x in sys.argv[2:]] or [100]:
    for rep in range(3):
        last = None
        for last in stream_generate(model, tok, every[:n], max_tokens=200): pass
        print("%d in: read at %.1f a second, %d written at %.1f a second (%.2f ms each), peak %.1f GB" % (n, last.prompt_tps, last.generation_tokens, last.generation_tps, 1000 / last.generation_tps, last.peak_memory), flush=True)
