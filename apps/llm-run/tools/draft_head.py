"""Makes a draft head for `llm-run --draft` from the original weights of a Qwen model that comes with one.

usage: python3 draft_head.py ORIGINAL.safetensors... OUT_FOLDER

The ORIGINALs are the files, of those the model is published in, with tensors whose names start with `mtp.`. The head
is packed to 4 bits with a scale for every 64 weights, as MLX packs models. Needs `mlx`.
"""
import os
import sys

import mlx.core as mx

*sources, out = sys.argv[1:]
if not sources:
    sys.exit(__doc__)
found = {}
for source in sources:
    found |= {name: w for name, w in mx.load(source).items() if name.startswith("mtp.")}
if not found:
    sys.exit("there is no draft head in " + " or ".join(sources))

# Qwen 4 keeps some matrices apart that belong together here, and the other way around.
for name in list(found):
    if name.endswith(".block_inject_weight.weight"):
        mix = name.replace("block_inject_weight", "input_mix_weight_down")
        found[mix] = mx.concatenate([found[mix], found.pop(name)])
    elif name.endswith(".experts.gate_up_proj"):
        at = name.replace("experts.gate_up_proj", "switch_mlp.")
        found[at + "gate_proj.weight"], found[at + "up_proj.weight"] = mx.split(found.pop(name), 2, axis=1)
    elif name.endswith(".experts.down_proj"):
        found[name.replace("experts", "switch_mlp") + ".weight"] = found.pop(name)

head = {}
for name, w in found.items():
    if w.ndim == 1:
        # The originals keep norm weights as their distance from 1.
        head[name] = (w.astype(mx.float32) + 1).astype(mx.bfloat16)
    elif name.endswith(".mlp.gate.weight"):
        # What sends tokens to experts stays as it is.
        head[name] = w.astype(mx.bfloat16)
    else:
        packed, scales, offsets = mx.quantize(w.astype(mx.float32), group_size=64, bits=4)
        base = name.removesuffix(".weight")
        head[name] = packed
        head[base + ".scales"] = scales.astype(mx.bfloat16)
        head[base + ".biases"] = offsets.astype(mx.bfloat16)
os.makedirs(out, exist_ok=True)
mx.save_safetensors(os.path.join(out, "head.safetensors"), head)
print(f"{len(head)} tensors, {sum(v.nbytes for v in head.values()) / 1e6:.0f} MB")
