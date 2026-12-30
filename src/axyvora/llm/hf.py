"""Load and save Hugging Face checkpoints (``config.json`` + safetensors).

Supported ``model_type``: ``gpt2``, ``llama``, ``mistral``, ``qwen2``. Weights are
read from ``model.safetensors`` or a sharded ``model.safetensors.index.json``;
bfloat16 / float16 tensors are converted to ``dtype`` (float32 by default).
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Optional, Union

import numpy as np

from ..serialization import _atomic_write, load_safetensors, save_safetensors
from .config import LLMConfig
from .model import CausalLM

__all__ = ["from_pretrained", "save_pretrained", "load_hf_state_dict", "hf_to_axyvora", "axyvora_to_hf"]


def load_hf_state_dict(path: Union[str, os.PathLike]) -> dict[str, np.ndarray]:
    """All tensors of a checkpoint directory (single file or sharded)."""
    path = os.fspath(path)
    index = os.path.join(path, "model.safetensors.index.json")
    single = os.path.join(path, "model.safetensors")
    if os.path.exists(index):
        with open(index, encoding="utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        out: dict[str, np.ndarray] = {}
        for fname in files:
            out.update(load_safetensors(os.path.join(path, fname)))
        return out
    if os.path.exists(single):
        return load_safetensors(single)
    if os.path.isfile(path) and path.endswith(".safetensors"):
        return load_safetensors(path)
    if any(f.endswith(".bin") for f in os.listdir(path)):
        raise FileNotFoundError(f"{path} only has PyTorch .bin weights; convert them to safetensors "
                                "(pickle files are never loaded)")
    raise FileNotFoundError(f"no model.safetensors(.index.json) in {path}")


# --------------------------------------------------------------------------- #
# name mapping
# --------------------------------------------------------------------------- #
_LLAMA = [
    (r"model\.embed_tokens\.weight", "embed_tokens.weight"),
    (r"model\.norm\.weight", "norm.weight"),
    (r"lm_head\.weight", "lm_head.weight"),
    (r"model\.layers\.(\d+)\.input_layernorm\.weight", r"layers.\1.norm1.weight"),
    (r"model\.layers\.(\d+)\.post_attention_layernorm\.weight", r"layers.\1.norm2.weight"),
    (r"model\.layers\.(\d+)\.self_attn\.(q|k|v|o)_proj\.(weight|bias)", r"layers.\1.attn.\2_proj.\3"),
    (r"model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj\.(weight|bias)", r"layers.\1.mlp.\2_proj.\3"),
]
_LLAMA_IGNORE = re.compile(r".*rotary_emb\.inv_freq$")

_GPT2 = [
    (r"wte\.weight", "embed_tokens.weight"),
    (r"wpe\.weight", "pos_embed.weight"),
    (r"ln_f\.(weight|bias)", r"norm.\1"),
    (r"h\.(\d+)\.ln_1\.(weight|bias)", r"layers.\1.norm1.\2"),
    (r"h\.(\d+)\.ln_2\.(weight|bias)", r"layers.\1.norm2.\2"),
    (r"h\.(\d+)\.attn\.c_proj\.(weight|bias)", r"layers.\1.attn.o_proj.\2"),
    (r"h\.(\d+)\.mlp\.c_fc\.(weight|bias)", r"layers.\1.mlp.fc.\2"),
    (r"h\.(\d+)\.mlp\.c_proj\.(weight|bias)", r"layers.\1.mlp.proj.\2"),
]
_GPT2_IGNORE = re.compile(r"(h\.\d+\.attn\.(bias|masked_bias))$")


def hf_to_axyvora(state: dict[str, np.ndarray], config: LLMConfig) -> dict[str, np.ndarray]:
    """Rename / reshape Hugging Face tensors to :class:`CausalLM` parameter names."""
    out: dict[str, np.ndarray] = {}
    unknown = []
    if config.arch == "llama":
        for name, arr in state.items():
            if _LLAMA_IGNORE.match(name):
                continue
            for pat, rep in _LLAMA:
                if re.fullmatch(pat, name):
                    out[re.sub(pat, rep, name)] = arr
                    break
            else:
                unknown.append(name)
    else:
        e = config.hidden_size
        for name, arr in state.items():
            key = name[len("transformer."):] if name.startswith("transformer.") else name
            if _GPT2_IGNORE.search(key):
                continue
            if key == "lm_head.weight":
                if not config.tie_word_embeddings:
                    out[key] = arr
                continue
            m = re.fullmatch(r"h\.(\d+)\.attn\.c_attn\.(weight|bias)", key)
            if m:  # fused Conv1D (in, 3*out) -> separate (out, in) Linear weights
                i, kind = m.groups()
                parts = np.split(arr, [e, 2 * e], axis=-1)
                for proj, part in zip("qkv", parts):
                    out[f"layers.{i}.attn.{proj}_proj.{kind}"] = part.T if kind == "weight" else part
                continue
            for pat, rep in _GPT2:
                if re.fullmatch(pat, key):
                    new = re.sub(pat, rep, key)
                    conv1d = re.fullmatch(r"h\.\d+\.(attn\.c_proj|mlp\.c_fc|mlp\.c_proj)\.weight", key)
                    out[new] = arr.T if conv1d else arr
                    break
            else:
                unknown.append(name)
    if unknown:
        raise KeyError(f"unexpected tensors in checkpoint: {unknown[:8]}{' ...' if len(unknown) > 8 else ''}")
    return out


def axyvora_to_hf(state: dict[str, np.ndarray], config: LLMConfig) -> dict[str, np.ndarray]:
    """Inverse of :func:`hf_to_axyvora` (writes names Hugging Face ``transformers`` can load)."""
    out: dict[str, np.ndarray] = {}
    if config.arch == "llama":
        inv = [
            (r"embed_tokens\.weight", "model.embed_tokens.weight"), (r"norm\.weight", "model.norm.weight"),
            (r"lm_head\.weight", "lm_head.weight"),
            (r"layers\.(\d+)\.norm1\.weight", r"model.layers.\1.input_layernorm.weight"),
            (r"layers\.(\d+)\.norm2\.weight", r"model.layers.\1.post_attention_layernorm.weight"),
            (r"layers\.(\d+)\.attn\.(q|k|v|o)_proj\.(weight|bias)", r"model.layers.\1.self_attn.\2_proj.\3"),
            (r"layers\.(\d+)\.mlp\.(gate|up|down)_proj\.(weight|bias)", r"model.layers.\1.mlp.\2_proj.\3"),
        ]
        for name, arr in state.items():
            for pat, rep in inv:
                if re.fullmatch(pat, name):
                    out[re.sub(pat, rep, name)] = arr
                    break
            else:
                raise KeyError(f"cannot map parameter {name!r} to a Hugging Face name")
        return out
    for i in range(config.num_layers):
        p = f"layers.{i}."
        h = f"transformer.h.{i}."
        out[h + "attn.c_attn.weight"] = np.concatenate([state[p + f"attn.{x}_proj.weight"].T for x in "qkv"], axis=1)
        out[h + "attn.c_attn.bias"] = np.concatenate([state[p + f"attn.{x}_proj.bias"] for x in "qkv"])
        out[h + "attn.c_proj.weight"] = state[p + "attn.o_proj.weight"].T
        out[h + "attn.c_proj.bias"] = state[p + "attn.o_proj.bias"]
        out[h + "mlp.c_fc.weight"] = state[p + "mlp.fc.weight"].T
        out[h + "mlp.c_fc.bias"] = state[p + "mlp.fc.bias"]
        out[h + "mlp.c_proj.weight"] = state[p + "mlp.proj.weight"].T
        out[h + "mlp.c_proj.bias"] = state[p + "mlp.proj.bias"]
        for k in ("weight", "bias"):
            out[h + f"ln_1.{k}"] = state[p + f"norm1.{k}"]
            out[h + f"ln_2.{k}"] = state[p + f"norm2.{k}"]
    out["transformer.wte.weight"] = state["embed_tokens.weight"]
    out["transformer.wpe.weight"] = state["pos_embed.weight"]
    out["transformer.ln_f.weight"] = state["norm.weight"]
    out["transformer.ln_f.bias"] = state["norm.bias"]
    if "lm_head.weight" in state:
        out["lm_head.weight"] = state["lm_head.weight"]
    return out


def from_pretrained(path: Union[str, os.PathLike], dtype: Any = np.float32,
                    config: Optional[LLMConfig] = None) -> CausalLM:
    """Load a Hugging Face checkpoint directory into a :class:`CausalLM` (in eval mode)."""
    path = os.fspath(path)
    cfg = config or LLMConfig.from_hf(path)
    model = CausalLM(cfg)
    state = hf_to_axyvora(load_hf_state_dict(path), cfg)
    if cfg.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    elif "lm_head.weight" not in state and "embed_tokens.weight" in state:
        raise KeyError("checkpoint has no lm_head.weight but tie_word_embeddings is false")
    expected = dict(model.named_parameters())
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    if missing or extra:
        raise KeyError(f"checkpoint does not match the config: missing={missing[:6]} unexpected={extra[:6]}")
    for name, p in expected.items():
        arr = np.asarray(state[name])
        if arr.shape != p.shape:
            raise ValueError(f"{name}: checkpoint shape {arr.shape} != model shape {p.shape}")
        p.data = np.ascontiguousarray(arr.astype(dtype, copy=False))
    return model.eval()


def save_pretrained(model: CausalLM, path: Union[str, os.PathLike]) -> None:
    """Write ``config.json`` + ``model.safetensors`` with Hugging Face names."""
    path = os.fspath(path)
    os.makedirs(path, exist_ok=True)
    state = {n: p.numpy() for n, p in model.named_parameters()}
    hf = axyvora_to_hf(state, model.config)
    if model.config.arch == "gpt2" and model.config.tie_word_embeddings:
        hf.pop("lm_head.weight", None)
    save_safetensors({k: np.ascontiguousarray(v) for k, v in hf.items()}, os.path.join(path, "model.safetensors"),
                     metadata={"format": "pt"})
    _atomic_write(os.path.join(path, "config.json"), json.dumps(model.config.to_hf(), indent=2).encode("utf-8"))
