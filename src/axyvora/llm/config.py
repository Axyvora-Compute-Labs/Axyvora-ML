"""Model configuration shared by every decoder-only architecture Axyvora supports.

Two families cover most open checkpoints:

* ``"gpt2"`` — learned absolute positions, LayerNorm, GELU MLP, biases everywhere;
* ``"llama"`` — rotary positions (RoPE), RMSNorm, SwiGLU MLP, optional grouped-query
  attention. Mistral and Qwen2 checkpoints are LLaMA-architecture models
  (Qwen2 adds biases to the q/k/v projections).
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from typing import Optional, Union

import numpy as np

__all__ = ["LLMConfig"]

_HF_ARCH = {"gpt2": "gpt2", "llama": "llama", "mistral": "llama", "qwen2": "llama"}


@dataclass
class LLMConfig:
    arch: str = "llama"
    vocab_size: int = 32000
    hidden_size: int = 512
    num_layers: int = 8
    num_heads: int = 8
    num_kv_heads: Optional[int] = None
    head_dim: Optional[int] = None
    intermediate_size: Optional[int] = None
    max_position_embeddings: int = 2048
    norm_eps: float = 1e-5
    activation: str = "silu"
    rope_theta: float = 10000.0
    rope_scaling: Optional[dict] = None
    tie_word_embeddings: bool = False
    attention_bias: bool = False  # q/k/v/o biases (llama family); gpt2 always has biases
    qkv_bias: bool = False  # q/k/v biases only (Qwen2)
    mlp_bias: bool = False
    bos_token_id: Optional[int] = None
    eos_token_id: Optional[Union[int, list]] = None
    pad_token_id: Optional[int] = None
    model_type: str = ""
    #: rarer options: ``sliding_window`` (tokens a position may attend to, itself included) and
    #: ``sliding_layers`` (the layers it applies to; default all); for gpt2 ``scale_attn_weights`` and
    #: ``scale_attn_by_inverse_layer_idx``
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.arch not in ("gpt2", "llama"):
            raise ValueError(f"arch must be 'gpt2' or 'llama', got {self.arch!r}")
        if self.num_kv_heads is None:
            self.num_kv_heads = self.num_heads
        if self.head_dim is None:
            if self.hidden_size % self.num_heads:
                raise ValueError("hidden_size must be divisible by num_heads (or set head_dim)")
            self.head_dim = self.hidden_size // self.num_heads
        if self.arch == "llama" and self.head_dim % 2:
            raise ValueError(f"rotary positions need an even head_dim, got {self.head_dim}")
        if self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        if self.intermediate_size is None:
            self.intermediate_size = 4 * self.hidden_size
        if not self.model_type:
            self.model_type = self.arch

    # -- Hugging Face ------------------------------------------------------- #
    @classmethod
    def from_hf(cls, config: Union[str, os.PathLike, dict]) -> "LLMConfig":
        """Build from a Hugging Face ``config.json`` (path, directory or dict)."""
        if not isinstance(config, dict):
            path = os.fspath(config)
            if os.path.isdir(path):
                path = os.path.join(path, "config.json")
            with open(path, encoding="utf-8") as f:
                config = json.load(f)
        c = dict(config)
        model_type = c.get("model_type", "")
        arch = _HF_ARCH.get(model_type)
        if arch is None:
            raise ValueError(f"unsupported model_type {model_type!r}; supported: {sorted(_HF_ARCH)}")
        if arch == "gpt2":
            act = c.get("activation_function", "gelu_new")
            return cls(
                arch="gpt2", vocab_size=c["vocab_size"], hidden_size=c["n_embd"], num_layers=c["n_layer"],
                num_heads=c["n_head"], intermediate_size=c.get("n_inner") or 4 * c["n_embd"],
                max_position_embeddings=c.get("n_positions", 1024), norm_eps=c.get("layer_norm_epsilon", 1e-5),
                activation=act, tie_word_embeddings=c.get("tie_word_embeddings", True),
                bos_token_id=c.get("bos_token_id"), eos_token_id=c.get("eos_token_id"),
                pad_token_id=c.get("pad_token_id"), model_type=model_type,
                extra={"scale_attn_by_inverse_layer_idx": c.get("scale_attn_by_inverse_layer_idx", False),
                       "scale_attn_weights": c.get("scale_attn_weights", True)},
            )
        if c.get("scale_attn_by_inverse_layer_idx"):
            raise ValueError("scale_attn_by_inverse_layer_idx is not supported")
        # transformers < 5 writes `rope_theta` + `rope_scaling`; >= 5 writes `rope_parameters`
        rope_params = dict(c.get("rope_parameters") or {})
        rope_theta = float(c.get("rope_theta", rope_params.pop("rope_theta", 10000.0)))
        rope_params.pop("rope_theta", None)
        rope_scaling = c.get("rope_scaling")
        if rope_scaling is None and rope_params.get("rope_type", "default") != "default":
            rope_scaling = rope_params
        if rope_scaling is not None:
            kind = rope_scaling.get("rope_type", rope_scaling.get("type"))
            if kind not in ("linear", "llama3", "default"):
                raise ValueError(f"unsupported rope_scaling type {kind!r} (supported: linear, llama3)")
        return cls(
            arch="llama", vocab_size=c["vocab_size"], hidden_size=c["hidden_size"],
            num_layers=c["num_hidden_layers"], num_heads=c["num_attention_heads"],
            num_kv_heads=c.get("num_key_value_heads") or c["num_attention_heads"], head_dim=c.get("head_dim"),
            intermediate_size=c["intermediate_size"], max_position_embeddings=c.get("max_position_embeddings", 2048),
            norm_eps=c.get("rms_norm_eps", 1e-6), activation=c.get("hidden_act", "silu"),
            rope_theta=rope_theta, rope_scaling=rope_scaling,
            tie_word_embeddings=c.get("tie_word_embeddings", False), attention_bias=c.get("attention_bias", False),
            qkv_bias=model_type == "qwen2", mlp_bias=c.get("mlp_bias", False), bos_token_id=c.get("bos_token_id"),
            eos_token_id=c.get("eos_token_id"), pad_token_id=c.get("pad_token_id"), model_type=model_type,
            extra=cls._hf_window(c, model_type),
        )

    @staticmethod
    def _hf_window(c: dict, model_type: str) -> dict:
        """``extra`` entries for the sliding-window attention of Mistral and Qwen2 checkpoints."""
        n = c["num_hidden_layers"]
        if model_type == "mistral":
            window, layers = c.get("sliding_window", 4096), list(range(n))  # (4096: the default of transformers)
        elif model_type == "qwen2" and c.get("use_sliding_window"):
            window = c.get("sliding_window", 4096)
            types = c.get("layer_types")
            layers = [i for i in range(n) if (types[i] == "sliding_attention" if types
                                              else i >= c.get("max_window_layers", 28))]
        else:
            return {}
        return {"sliding_window": int(window), "sliding_layers": layers} if window and layers else {}

    def sliding_window(self, layer: int) -> Optional[int]:
        """How many positions ``layer`` may attend to (itself included), or ``None`` for all of them."""
        layers = self.extra.get("sliding_layers")
        return self.extra.get("sliding_window") if layers is None or layer in layers else None

    def to_hf(self) -> dict:
        """A Hugging Face ``config.json`` dict describing this model."""
        if self.arch == "gpt2":
            return {
                "model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "vocab_size": self.vocab_size,
                "n_embd": self.hidden_size, "n_layer": self.num_layers, "n_head": self.num_heads,
                "n_inner": self.intermediate_size, "n_positions": self.max_position_embeddings,
                "layer_norm_epsilon": self.norm_eps, "activation_function": self.activation,
                "tie_word_embeddings": self.tie_word_embeddings, "bos_token_id": self.bos_token_id,
                "eos_token_id": self.eos_token_id, "pad_token_id": self.pad_token_id,
                "scale_attn_weights": self.extra.get("scale_attn_weights", True),
                "scale_attn_by_inverse_layer_idx": self.extra.get("scale_attn_by_inverse_layer_idx", False),
            }
        model_type = self.model_type if self.model_type in ("llama", "mistral", "qwen2") else "llama"
        arch = {"llama": "LlamaForCausalLM", "mistral": "MistralForCausalLM", "qwen2": "Qwen2ForCausalLM"}[model_type]
        out = {
            "model_type": model_type, "architectures": [arch], "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size, "num_hidden_layers": self.num_layers,
            "num_attention_heads": self.num_heads, "num_key_value_heads": self.num_kv_heads,
            "head_dim": self.head_dim, "intermediate_size": self.intermediate_size,
            "max_position_embeddings": self.max_position_embeddings, "rms_norm_eps": self.norm_eps,
            "hidden_act": self.activation, "rope_theta": self.rope_theta, "rope_scaling": self.rope_scaling,
            "tie_word_embeddings": self.tie_word_embeddings, "attention_bias": self.attention_bias,
            "mlp_bias": self.mlp_bias, "bos_token_id": self.bos_token_id, "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
        }
        windows = [self.sliding_window(i) for i in range(self.num_layers)]
        window = next((w for w in windows if w), None)
        if model_type == "mistral":
            out["sliding_window"] = window  # always written: without it transformers assumes 4096
        elif model_type == "qwen2" and window:
            out.update(use_sliding_window=True, sliding_window=window, max_window_layers=windows.index(window),
                       layer_types=["sliding_attention" if w else "full_attention" for w in windows])
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    # -- rotary embeddings ------------------------------------------------- #
    def rope_inv_freq(self) -> np.ndarray:
        """Inverse frequencies of the rotary embedding (with ``rope_scaling`` applied)."""
        d = self.head_dim
        inv = 1.0 / (self.rope_theta ** (np.arange(0, d, 2, dtype=np.float64) / d))
        rs = self.rope_scaling or {}
        kind = rs.get("rope_type", rs.get("type"))
        if kind == "linear":
            inv = inv / float(rs["factor"])
        elif kind == "llama3":
            factor = float(rs["factor"])
            low, high = float(rs.get("low_freq_factor", 1.0)), float(rs.get("high_freq_factor", 4.0))
            old = float(rs.get("original_max_position_embeddings", 8192))
            low_wl, high_wl = old / low, old / high
            wavelen = 2 * math.pi / inv
            scaled = np.where(wavelen > low_wl, inv / factor, inv)
            smooth = (old / wavelen - low) / (high - low)
            smoothed = (1 - smooth) * scaled / factor + smooth * scaled
            medium = (wavelen >= high_wl) & (wavelen <= low_wl)
            inv = np.where(medium, smoothed, scaled)
        return inv
