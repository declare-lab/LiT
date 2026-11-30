"""Canonical HF projections of a decoder layer, shared by the trainer (Delta-RL, LoRA, LoGRA) and SGLang plugins.

Qwen2 / Qwen3: every layer has self_attn.{q,k,v,o}_proj and mlp.{gate,up,down}_proj.
Qwen3.5 / Qwen3.8 (hybrid): full-attention layers have self_attn.{q,k,v,o}_proj with a gated q_proj
(2 * heads * head_dim rows, [q; gate] per head, when attn_output_gate); Gated DeltaNet layers have
linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}; every layer has the MLP. As in the LoGRA
reference code (Molt), every linear of the language model is a projection; embeddings, lm_head, the vision tower,
the DeltaNet conv1d / A_log / dt_bias and the norms are not.

Projection names are 'model.layers.{L}.{section}.{target}' (the text-model naming SGLang uses after it strips
'language_model.'); they key coordinate allocation and the random-selection seed, so trainer and rollout engine
must build them identically.
"""

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

ATTENTION = ("q_proj", "k_proj", "v_proj", "o_proj")
MLP = ("gate_proj", "up_proj", "down_proj")
DELTANET = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
TARGETS = ATTENTION + MLP + DELTANET


def section(target):
    return "self_attn" if target in ATTENTION else "linear_attn" if target in DELTANET else "mlp"


def text_config(config):
    """The language-model config of a (possibly vision-language) HF config object or dict."""
    if isinstance(config, dict):
        config = SimpleNamespace(**config)
    inner = getattr(config, "text_config", None)
    if inner is None:
        return config
    return SimpleNamespace(**inner) if isinstance(inner, dict) else inner


@lru_cache
def load_text_config(path):
    return text_config(json.loads((Path(path) / "config.json").read_text()))


def is_hybrid(config):
    """Qwen3.5-style layout with Gated DeltaNet layers."""
    return getattr(text_config(config), "linear_num_value_heads", None) is not None


def layer_types(config):
    cfg = text_config(config)
    n = cfg.num_hidden_layers
    if not is_hybrid(cfg):
        return ["full_attention"] * n
    types = getattr(cfg, "layer_types", None)
    if types is None:
        interval = getattr(cfg, "full_attention_interval", 4)
        types = ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(n)]
    return list(types)


def layer_targets(config, layer):
    """Targets present in a layer, in canonical order (mixer first, then MLP)."""
    hybrid = is_hybrid(config) and layer_types(config)[layer] == "linear_attention"
    mixer = DELTANET if hybrid else ATTENTION
    return mixer + MLP


def projection_shapes(config, targets=TARGETS, layers=None):
    """{name: (out_features, in_features)} for the targeted projections of the given layers, in canonical order
    (layer-major). Targets a layer does not have are skipped."""
    cfg = text_config(config)
    hidden, ffn = cfg.hidden_size, cfg.intermediate_size
    head_dim = getattr(cfg, "head_dim", None) or hidden // cfg.num_attention_heads
    q = cfg.num_attention_heads * head_dim
    kv = cfg.num_key_value_heads * head_dim
    shapes = {
        "q_proj": (q * (2 if getattr(cfg, "attn_output_gate", False) else 1), hidden),
        "k_proj": (kv, hidden),
        "v_proj": (kv, hidden),
        "o_proj": (hidden, q),
        "gate_proj": (ffn, hidden),
        "up_proj": (ffn, hidden),
        "down_proj": (hidden, ffn),
    }
    if is_hybrid(cfg):
        key_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
        value_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
        shapes.update(
            in_proj_qkv=(2 * key_dim + value_dim, hidden),
            in_proj_z=(value_dim, hidden),
            in_proj_b=(cfg.linear_num_value_heads, hidden),
            in_proj_a=(cfg.linear_num_value_heads, hidden),
            out_proj=(hidden, value_dim),
        )
    result = {}
    for layer in sorted(layers) if layers is not None else range(cfg.num_hidden_layers):
        for target in layer_targets(cfg, layer):
            if target in targets:
                result[f"model.layers.{layer}.{section(target)}.{target}"] = shapes[target]
    return result


def sglang_fused(config, target):
    """(SGLang module path below model.layers.{L}, shard index) of a projection: SGLang stacks q/k/v into
    qkv_proj, gate/up into gate_up_proj, in_proj_qkv/in_proj_z into in_proj_qkvz and in_proj_b/in_proj_a into
    in_proj_ba, in HF row order. Qwen3.5 attention layers hold qkv_proj / o_proj directly (no self_attn)."""
    attn = "" if is_hybrid(config) else "self_attn."
    return {
        "q_proj": (f"{attn}qkv_proj", 0),
        "k_proj": (f"{attn}qkv_proj", 1),
        "v_proj": (f"{attn}qkv_proj", 2),
        "o_proj": (f"{attn}o_proj", 0),
        "gate_proj": ("mlp.gate_up_proj", 0),
        "up_proj": ("mlp.gate_up_proj", 1),
        "down_proj": ("mlp.down_proj", 0),
        "in_proj_qkv": ("linear_attn.in_proj_qkvz", 0),
        "in_proj_z": ("linear_attn.in_proj_qkvz", 1),
        "in_proj_b": ("linear_attn.in_proj_ba", 0),
        "in_proj_a": ("linear_attn.in_proj_ba", 1),
        "out_proj": ("linear_attn.out_proj", 0),
    }[target]
