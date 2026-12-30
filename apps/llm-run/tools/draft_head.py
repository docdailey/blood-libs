"""Makes a draft head for `llm-run --draft` from the original weights of a Qwen model that comes with one.

usage: python3 draft_head.py ORIGINAL.safetensors OUT_FOLDER

ORIGINAL is the file, of those the model is published in, whose tensors start with `mtp.`. The head is packed to 4
bits with a scale for every 64 weights, as MLX packs models. Needs `mlx`.
"""
import os
import sys

import mlx.core as mx

source, out = sys.argv[1:]
head = {}
for name, w in mx.load(source).items():
    if not name.startswith("mtp."):
        continue
    if w.ndim == 1:
        # The originals keep norm weights as their distance from 1.
        head[name] = (w.astype(mx.float32) + 1).astype(mx.bfloat16)
    else:
        packed, scales, offsets = mx.quantize(w.astype(mx.float32), group_size=64, bits=4)
        base = name.removesuffix(".weight")
        head[name] = packed
        head[base + ".scales"] = scales.astype(mx.bfloat16)
        head[base + ".biases"] = offsets.astype(mx.bfloat16)
if not head:
    sys.exit("there is no draft head in " + source)
os.makedirs(out, exist_ok=True)
mx.save_safetensors(os.path.join(out, "head.safetensors"), head)
print(f"{len(head)} tensors, {sum(v.nbytes for v in head.values()) / 1e6:.0f} MB")
