"""Reference answers for Qwen 4 models from Transformers, for `llm-run check`.

usage: python3 qwen4_reference.py make OUT_FOLDER dense|experts [SEED]
       python3 qwen4_reference.py answers MODEL_FOLDER OUT_FOLDER [CASES.json]

`make` writes a tiny model with random weights, packed to 4 bits and laid out as MLX lays such models out. `answers`
unpacks a model of that layout, tiny or not, into Transformers' own code, and writes OUT_FOLDER/forward.json and
last-N.f32 as `reference.py` does. CASES.json: a list of prompts, each a text or a list of token numbers; otherwise
random tokens, and a few prompts with pictures: made-up rows in rows-N.f32 that take the place of tokens, where
`scenes` says, as [first token, rows across, rows down]. Needs `torch`, `mlx`, and a `transformers` that knows Qwen 4. The model is unpacked in full, at 4 bytes
a weight.
"""
import json
import os
import random
import sys

import mlx.core as mx
import numpy as np
import torch
from transformers.initialization import no_init_weights
from transformers.models.qwen4 import Qwen4ForCausalLM, Qwen4TextConfig
from transformers.models.qwen4_moe import Qwen4MoeForCausalLM, Qwen4MoeTextConfig


def first_of_equals(scores, k, dim=-1, largest=True, sorted=True):
    """`topk`, but where several are equal, the first ones. Block scores are often exactly 0, and which of those
    PyTorch takes is up to chance, so without this no two programs would agree."""
    values, at = torch.sort(scores, dim=dim, descending=True, stable=True)
    return torch.return_types.topk((values.narrow(dim, 0, k), at.narrow(dim, 0, k)))


torch.topk = first_of_equals
torch.Tensor.topk = first_of_equals


def build(text):
    moe = text["model_type"] == "qwen4_moe_text"
    config = (Qwen4MoeTextConfig if moe else Qwen4TextConfig)(**{k: v for k, v in text.items() if k != "model_type"})
    config._attn_implementation = "eager"
    with no_init_weights():
        return (Qwen4MoeForCausalLM if moe else Qwen4ForCausalLM)(config).eval(), config


def heads(model):
    """How many rows each part of the n-gram table has, by the table's name."""
    return {n + ".ngram_embedding": m.head_vocab_sizes for n, m in model.named_modules() if hasattr(m, "head_vocab_sizes")}


def is_far_from_one(name):
    """Whether Transformers keeps this norm's weights as their distance from 1."""
    return name.endswith("norm.weight") and not name.endswith("linear_attn.norm.weight") or ".norm_" in name or name.endswith("_norm.weight")


def make(out, kind, seed):
    text = dict(vocab_size=512, hidden_size=128, num_hidden_layers=8, num_attention_heads=4, num_key_value_heads=2, head_dim=64,
                linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
                hc_count=4, hc_lowrank=64, indexer_n_heads=3, indexer_kv_heads=1, indexer_head_dim=32, indexer_budget=64, indexer_compress_ratio=4,
                full_attention_interval=4, output_gate_type="sigmoid", rms_norm_eps=1e-6, max_position_embeddings=8192, bos_token_id=1, eos_token_id=3,
                rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25, mrope_section=[3, 3, 2], mrope_interleaved=True))
    if kind == "experts":
        text |= dict(model_type="qwen4_moe_text", num_experts=16, num_experts_per_tok=4, moe_intermediate_size=64, shared_expert_intermediate_size=64,
                     ple_layer_ids=[2], ple_embed_dim=256, ple_conv_kernel_size=4, ngram_size=3, heads_per_ngram=2, ngram_vocab_size_base=1000,
                     make_ngram_vocab_size_divisible_by=128)
    else:
        text |= dict(model_type="qwen4_text", intermediate_size=192)
    sees = dict(image_token_id=5, video_token_id=6, vision_start_token_id=7, vision_end_token_id=8,
                vision_config=dict(depth=1, hidden_size=64, num_heads=4, intermediate_size=64, patch_size=16, num_position_embeddings=16, out_hidden_size=128))
    model, _ = build(text)
    text.setdefault("layer_types", ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(8)])
    rng, tables, w = np.random.default_rng(seed), heads(model), {}

    def pack(name, a):
        packed, scales, offsets = mx.quantize(mx.array(a.astype(np.float32)), group_size=64, bits=4)
        w[name + ".weight"], w[name + ".scales"], w[name + ".biases"] = packed, scales.astype(mx.bfloat16), offsets.astype(mx.bfloat16)

    def small(name, a):
        w[name] = mx.array(a.astype(np.float32)).astype(mx.bfloat16)

    state = {n: tuple(p.shape) for n, p in model.named_parameters()}
    for name, shape in state.items():
        base = name.removesuffix(".weight")
        noise = rng.normal(size=shape)
        if name.endswith(("block_inject_weight.weight", "experts.down_proj")):
            continue
        if name.endswith("input_mix_weight_down.weight"):
            other = name.replace("input_mix_weight_down", "block_inject_weight")
            if other in state:
                noise = np.concatenate([noise, rng.normal(size=state[other])])
            pack(base, noise * 0.05)
        elif base in tables:
            at = 0
            for i, n in enumerate(tables[base]):
                pack(f"{base}.{i}", noise[at:at + n])
                at += n
        elif name.endswith("experts.gate_up_proj"):
            at, inner = base.replace("experts.gate_up_proj", "switch_mlp"), shape[1] // 2
            pack(at + ".gate_proj", noise[:, :inner] * 0.1)
            pack(at + ".up_proj", noise[:, inner:] * 0.1)
            pack(at + ".down_proj", rng.normal(size=(shape[0], shape[2], inner)) * 0.1)
        elif name.endswith("conv1d.weight"):
            small(name, np.moveaxis(noise * 0.5, 1, 2))
        elif name.endswith("A_log"):
            small(name, noise * 0.5)
        elif len(shape) == 1 or name.endswith("mlp.gate.weight"):
            small(name, noise * 0.1 + (0 if name.endswith("gate.weight") or name.endswith("dt_bias") else 1))
        else:
            pack(base, noise * (1 if "embed" in name else 0.1))
    os.makedirs(out, exist_ok=True)
    mx.save_safetensors(os.path.join(out, "model.safetensors"), w)
    json.dump(dict(model_type=text["model_type"].removesuffix("_text"), eos_token_id=[3], tie_word_embeddings=False, text_config=text, quantization=dict(group_size=64, bits=4)) | sees,
              open(os.path.join(out, "config.json"), "w"), indent=1)
    print(len(w), "tensors")


def load(folder):
    settings = json.load(open(os.path.join(folder, "config.json")))
    group, bits = settings["quantization"]["group_size"], settings["quantization"]["bits"]
    model, config = build(settings["text_config"])
    files = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".safetensors"):
            files |= mx.load(os.path.join(folder, name))
    files = {k.removeprefix("language_model."): v for k, v in files.items()}
    tables = heads(model)

    def read(name):
        a = files.pop(name)
        base = name.removesuffix(".weight")
        if base + ".scales" in files:
            a = mx.dequantize(a, files.pop(base + ".scales").astype(mx.float32), files.pop(base + ".biases").astype(mx.float32), group_size=group, bits=bits)
        a = np.array(a.astype(mx.float32))
        mx.clear_cache()
        return torch.from_numpy(a)

    state = {}
    for name, p in model.named_parameters():
        base = name.removesuffix(".weight")
        if name.endswith("input_mix_weight_down.weight"):
            both = read(name)
            state[name] = both[:config.hc_lowrank]
            if both.shape[0] > config.hc_lowrank:
                state[name.replace("input_mix_weight_down", "block_inject_weight")] = both[config.hc_lowrank:]
        elif name.endswith("block_inject_weight.weight"):
            continue
        elif base in tables:
            whole, at = torch.zeros(p.shape), 0
            for i, n in enumerate(tables[base]):
                whole[at:at + n] = read(f"{base}.{i}.weight")
                at += n
            state[name] = whole
        elif name.endswith("experts.gate_up_proj"):
            at = base.replace("experts.gate_up_proj", "switch_mlp")
            state[name] = torch.cat([read(at + ".gate_proj.weight"), read(at + ".up_proj.weight")], 1)
        elif name.endswith("experts.down_proj"):
            state[name] = read(base.replace("experts", "switch_mlp") + ".weight")
        elif name.endswith("conv1d.weight"):
            state[name] = read(name).movedim(1, 2)
        else:
            state[name] = read(name) - (1 if is_far_from_one(name) else 0)
    missing, extra = model.load_state_dict(state, assign=True, strict=False)
    left = [k for k in files if not k.startswith(("vision_tower", "model.vision_tower", "model.visual", "mtp."))]
    if extra or left or [m for m in missing if m in state]:
        sys.exit(f"tensors that don't fit: {extra[:5]} {left[:5]} {missing[:5]}")
    return model, config, settings


def places(n, scenes):
    """Where each token is for its turning, as frame, row and column: what `get_rope_index` in Transformers comes to."""
    out, at, now = [], 0, 0
    for first, wide, high in scenes + [[n, 0, 0]]:
        out += [(now + i,) * 3 for i in range(first - at)]
        now += first - at
        out += [(now, now + y, now + x) for y in range(high) for x in range(wide)]
        now, at = now + max(wide, high), first + wide * high
    return out, now


def answers(folder, out, cases):
    model, config, settings = load(folder)
    rng, pictures = random.Random(5), {}
    rows = {}

    def inlay(module, given, out):
        for at, x in rows.items():
            if out.shape[1] > at:
                out[0, at:at + len(x)] = x
        return out

    model.get_input_embeddings().register_forward_hook(inlay)
    if cases:
        cases = json.load(open(cases))
        if any(isinstance(c, str) for c in cases):
            from tokenizers import Tokenizer
            tokens = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
            cases = [tokens.encode(c, add_special_tokens=False).ids if isinstance(c, str) else c for c in cases]
    else:
        # The end mark now and then: n-grams don't reach back over it.
        cases = [[config.eos_token_id if rng.random() < 0.05 else rng.randrange(config.vocab_size) for _ in range(n)] for n in (5, 40, 90, 300, 700)]
        for n, scenes in ((60, [[3, 5, 4]]), (420, [[1, 6, 9], [56, 7, 2], [150, 3, 11]]), (800, [[10, 20, 9], [300, 8, 30]])):
            cases.append([rng.randrange(config.vocab_size) for _ in range(n)])
            pictures[len(cases) - 1] = scenes
    os.makedirs(out, exist_ok=True)
    done = []
    with torch.no_grad():
        for i, ids in enumerate(cases):
            scenes, now, made = pictures.get(i, []), 0, []
            for at, wide, high in scenes:
                ids[at:at + wide * high] = [settings["image_token_id"]] * (wide * high)
                made.append(torch.randn(wide * high, config.hidden_size, generator=torch.Generator().manual_seed(at)))
            rows = {s[0]: x for s, x in zip(scenes, made)}
            if scenes:
                torch.cat(made).numpy().astype("<f4").tofile(os.path.join(out, f"rows-{i}.f32"))
            where, now = places(len(ids), scenes)
            r = model(input_ids=torch.tensor([ids]), position_ids=torch.tensor(where).T[:, None], use_cache=True)
            rows = {}
            scores = r.logits[0].float()
            top = scores.topk(5, dim=-1)
            scores[-1].numpy().astype("<f4").tofile(os.path.join(out, f"last-{i}.f32"))
            cache = r.get("cache") if r.get("cache") is not None else r.past_key_values
            key = "cache" if r.get("cache") is not None else "past_key_values"
            greedy, last = [], scores[-1]
            for j in range(48):
                greedy.append(int(last.argmax()))
                last = model(input_ids=torch.tensor([[greedy[-1]]]), position_ids=torch.full((3, 1, 1), now + j), use_cache=True, **{key: cache}).logits[0, -1]
            done.append(dict(name=f"case {i}", ids=ids, scenes=scenes, exact=dict(top_ids=top.indices.tolist(), top_vals=top.values.tolist(), greedy=greedy)))
            print(f"case {i}: {len(ids)} tokens, then {greedy[:8]}", flush=True)
    json.dump(dict(cases=done), open(os.path.join(out, "forward.json"), "w"))


if sys.argv[1:2] == ["make"] and len(sys.argv) in (4, 5):
    make(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 1)
elif sys.argv[1:2] == ["answers"] and len(sys.argv) in (4, 5):
    answers(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
else:
    sys.exit(__doc__)
