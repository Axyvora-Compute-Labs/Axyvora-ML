"""Autoregressive generation: sampling, logits processors, streaming.

The processors follow the semantics of Hugging Face ``transformers`` so the
same settings give the same distributions:

* repetition penalty — divides positive / multiplies negative logits of tokens
  already in the sequence (Keskar et al., 2019);
* temperature — ``logits / T``;
* top-k — keep the ``k`` highest logits;
* top-p (nucleus) — keep the smallest set of tokens whose probability mass
  reaches ``p`` (always at least one token).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterator, Optional, Sequence, Union

import numpy as np

from .._state import no_grad
from .model import CausalLM

__all__ = ["GenerationConfig", "generate", "stream_generate", "stream_text", "apply_repetition_penalty",
           "apply_top_k", "apply_top_p", "sample_next"]


@dataclass
class GenerationConfig:
    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repetition_penalty: float = 1.0
    eos_token_id: Optional[Union[int, Sequence[int]]] = None
    pad_token_id: int = 0
    seed: Optional[int] = None
    cache_dtype: Any = None
    #: extra ``fn(logits, sequences) -> logits`` hooks applied after the repetition penalty and before
    #: temperature / top-k / top-p (e.g. ``axyvora.watermark.TextWatermark``)
    logits_processors: Optional[Sequence[Any]] = None

    def validate(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError("max_new_tokens must be >= 0")
        if self.do_sample and self.temperature <= 0:
            raise ValueError("temperature must be > 0 when sampling")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError("top_k must be >= 1")
        if self.top_p is not None and not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be > 0")


# --------------------------------------------------------------------------- #
# logits processors (NumPy, (batch, vocab) float arrays)
# --------------------------------------------------------------------------- #
def apply_repetition_penalty(logits: np.ndarray, sequences: np.ndarray, penalty: float) -> np.ndarray:
    if penalty == 1.0:
        return logits
    out = logits.copy()
    for row in range(out.shape[0]):
        seen = np.unique(sequences[row])
        vals = out[row, seen]
        out[row, seen] = np.where(vals < 0, vals * penalty, vals / penalty)
    return out


def apply_top_k(logits: np.ndarray, k: int) -> np.ndarray:
    k = min(int(k), logits.shape[-1])
    kth = np.partition(logits, -k, axis=-1)[:, -k][:, None]
    return np.where(logits < kth, -np.inf, logits)


def apply_top_p(logits: np.ndarray, p: float) -> np.ndarray:
    if p >= 1.0:
        return logits
    order = np.argsort(logits, axis=-1, kind="stable")  # ascending
    sorted_logits = np.take_along_axis(logits, order, axis=-1)
    probs = _softmax(sorted_logits)
    cum = np.cumsum(probs, axis=-1)
    remove_sorted = cum <= (1.0 - p)
    remove_sorted[:, -1] = False  # always keep the most likely token
    remove = np.zeros_like(remove_sorted)
    np.put_along_axis(remove, order, remove_sorted, axis=-1)
    return np.where(remove, -np.inf, logits)


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def sample_next(logits: np.ndarray, sequences: np.ndarray, cfg: GenerationConfig,
                rng: np.random.Generator) -> np.ndarray:
    """Next token ids (``(batch,)``) from the last-position ``logits`` (``(batch, vocab)``)."""
    logits = np.asarray(logits, dtype=np.float64)
    logits = apply_repetition_penalty(logits, sequences, cfg.repetition_penalty)
    for proc in cfg.logits_processors or ():
        logits = np.asarray(proc(logits, sequences), dtype=np.float64)
    if not cfg.do_sample:
        return logits.argmax(-1)
    if cfg.temperature != 1.0:
        logits = logits / cfg.temperature
    if cfg.top_k is not None:
        logits = apply_top_k(logits, cfg.top_k)
    if cfg.top_p is not None:
        logits = apply_top_p(logits, cfg.top_p)
    probs = _softmax(logits)
    u = rng.random((probs.shape[0], 1))
    return np.minimum((np.cumsum(probs, axis=-1) < u).sum(-1), probs.shape[-1] - 1)


# --------------------------------------------------------------------------- #
# generation loops
# --------------------------------------------------------------------------- #
def _eos_set(eos: Any) -> set[int]:
    if eos is None:
        return set()
    return {int(eos)} if isinstance(eos, (int, np.integer)) else {int(e) for e in eos}


def _config(model: CausalLM, config: Optional[GenerationConfig], kwargs: dict) -> GenerationConfig:
    cfg = replace(config or GenerationConfig(), **kwargs)
    if "do_sample" not in kwargs and config is None and (cfg.top_k or cfg.top_p or cfg.temperature != 1.0):
        cfg.do_sample = True
    if cfg.eos_token_id is None and "eos_token_id" not in kwargs:  # explicit None disables stopping
        cfg.eos_token_id = model.config.eos_token_id
    cfg.validate()
    return cfg


@no_grad()
def stream_generate(model: CausalLM, input_ids: Any, config: Optional[GenerationConfig] = None,
                    attention_mask: Any = None, **kwargs: Any) -> Iterator[np.ndarray]:
    """Yield the next token of every sequence (``(batch,)`` int64) as soon as it is decided.

    ``input_ids`` is ``(seq,)`` or ``(batch, seq)``; batches of different prompt
    lengths must be **left**-padded and passed with ``attention_mask``. Sequences
    that produced ``eos_token_id`` keep yielding ``pad_token_id``. Generation stops
    when every sequence is finished or after ``max_new_tokens``.
    """
    cfg = _config(model, config, kwargs)
    ids = np.atleast_2d(np.asarray(input_ids, dtype=np.int64))
    b, t = ids.shape
    if t == 0:
        raise ValueError("input_ids must contain at least one token")
    mask = None if attention_mask is None else np.atleast_2d(np.asarray(attention_mask, dtype=np.int64))
    if mask is not None and mask.shape != ids.shape:
        raise ValueError("attention_mask must have the same shape as input_ids")
    if mask is not None and np.any(mask[:, -1] == 0):
        raise ValueError("prompts must be left-padded (the last position of every row must be a real token)")
    model.eval()
    cache = model.new_cache(b, t + cfg.max_new_tokens, cfg.cache_dtype)
    rng = np.random.default_rng(cfg.seed)
    eos = _eos_set(cfg.eos_token_id)
    finished = np.zeros(b, dtype=bool)
    seqs = ids
    logits = model(ids, cache=cache, attention_mask=mask, last_only=True).numpy()[:, -1]
    for step in range(cfg.max_new_tokens):
        nxt = sample_next(logits, seqs, cfg, rng)  # (like transformers, padding counts for the penalty)
        nxt = np.where(finished, cfg.pad_token_id, nxt).astype(np.int64)
        yield nxt
        finished |= np.isin(nxt, list(eos)) if eos else False
        if finished.all() or step + 1 == cfg.max_new_tokens:  # the last token need not be fed back
            return
        nxt = np.where((nxt < 0) | (nxt >= model.config.vocab_size), 0, nxt)  # a pad id such as -1 has no embedding
        seqs = np.concatenate([seqs, nxt[:, None]], axis=1)
        if mask is not None:
            mask = np.concatenate([mask, np.ones((b, 1), dtype=np.int64)], axis=1)
        logits = model(nxt[:, None], cache=cache, attention_mask=mask, last_only=True).numpy()[:, -1]


def generate(model: CausalLM, input_ids: Any, config: Optional[GenerationConfig] = None,
             attention_mask: Any = None, **kwargs: Any) -> np.ndarray:
    """Prompt + generated tokens, ``(batch, seq + new)`` (``(seq + new,)`` for a 1-D prompt).

    Keyword arguments override :class:`GenerationConfig` fields (``max_new_tokens``,
    ``do_sample``, ``temperature``, ``top_k``, ``top_p``, ``repetition_penalty``,
    ``eos_token_id``, ``seed`` ...). Passing ``temperature``/``top_k``/``top_p``
    without a config turns sampling on. ``eos_token_id`` defaults to the model's;
    pass ``eos_token_id=None`` explicitly to never stop early.
    """
    ids = np.asarray(input_ids, dtype=np.int64)
    squeeze = ids.ndim == 1
    ids2 = np.atleast_2d(ids)
    steps = list(stream_generate(model, ids2, config, attention_mask=attention_mask, **kwargs))
    out = np.concatenate([ids2] + [s[:, None] for s in steps], axis=1) if steps else ids2
    return out[0] if squeeze else out


def stream_text(model: CausalLM, tokenizer: Any, prompt: str, config: Optional[GenerationConfig] = None,
                **kwargs: Any) -> Iterator[str]:
    """Yield decoded text increments for a single prompt (handles multi-byte characters split across tokens)."""
    ids = tokenizer.encode(prompt)
    generated: list[int] = []
    emitted = ""
    for tok in stream_generate(model, np.asarray([ids]), config, **kwargs):
        generated.append(int(tok[0]))
        text = tokenizer.decode(generated)
        if text.endswith("�"):  # incomplete UTF-8 sequence: wait for the next token
            continue
        if len(text) > len(emitted):
            yield text[len(emitted):]
            emitted = text
    text = tokenizer.decode(generated)
    if len(text) > len(emitted):  # the output ended inside a character
        yield text[len(emitted):]
