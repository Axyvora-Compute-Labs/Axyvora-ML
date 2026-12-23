"""Speculative decoding: a small *draft* model proposes tokens, the *target* model verifies them.

::

    from axyvora.llm import speculative_generate

    out, stats = speculative_generate(target, draft, prompt_ids, max_new_tokens=128, num_speculative_tokens=4)
    stats["acceptance_rate"], stats["tokens_per_target_call"]

Each round the draft model generates ``k`` tokens autoregressively; the target model scores
all of them in **one** forward pass. Tokens are accepted left to right:

* greedy (``do_sample=False``): a draft token is accepted while it equals the target's argmax,
  so the output is **identical** to greedy decoding with the target alone;
* sampling: token ``x`` drafted with probability ``q(x)`` is accepted with probability
  ``min(1, p(x) / q(x))``; at the first rejection a token is drawn from ``norm(max(0, p - q))``,
  and when all ``k`` are accepted a bonus token is drawn from the target. The output is
  distributed **exactly** as sampling from the target (Leviathan et al. 2023; Chen et al. 2023).

Temperature, top-k and top-p apply to both models' distributions. A round costs ``k`` draft
steps plus one target step that verifies ``k + 1`` positions, so the speed-up depends on the
acceptance rate and on how much cheaper the draft is. Batch size 1. Draft and target must
share the tokenizer (vocabulary).
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from .._state import no_grad
from .generation import GenerationConfig, _config, _eos_set, _softmax, apply_top_k, apply_top_p
from .model import CausalLM

__all__ = ["speculative_generate"]


def _probs(logits: np.ndarray, cfg: GenerationConfig) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    if cfg.temperature != 1.0:
        logits = logits / cfg.temperature
    if cfg.top_k is not None:
        logits = apply_top_k(logits, cfg.top_k)
    if cfg.top_p is not None:
        logits = apply_top_p(logits, cfg.top_p)
    return _softmax(logits)


def _draw(p: np.ndarray, rng: np.random.Generator) -> int:
    return int(min(np.searchsorted(np.cumsum(p), rng.random() * p.sum(), side="right"), p.size - 1))


@no_grad()
def speculative_generate(target: CausalLM, draft: CausalLM, input_ids: Any, max_new_tokens: int = 32,
                         num_speculative_tokens: int = 4, config: Optional[GenerationConfig] = None,
                         **kwargs: Any) -> tuple[np.ndarray, dict]:
    """Generate with speculative decoding. Returns ``(prompt + new tokens, stats)``.

    Keyword arguments override :class:`GenerationConfig` fields (``do_sample``, ``temperature``,
    ``top_k``, ``top_p``, ``eos_token_id``, ``seed``). ``repetition_penalty`` and
    ``logits_processors`` are not supported.
    """
    cfg = _config(config, {"max_new_tokens": max_new_tokens, **kwargs})
    if cfg.repetition_penalty != 1.0:
        raise ValueError("speculative_generate does not support repetition_penalty")
    if cfg.logits_processors:
        raise ValueError("speculative_generate does not support logits_processors")
    if target.config.vocab_size != draft.config.vocab_size:
        raise ValueError("draft and target models must share the vocabulary")
    if cfg.eos_token_id is None and "eos_token_id" not in kwargs:
        cfg.eos_token_id = target.config.eos_token_id
    eos = _eos_set(cfg.eos_token_id)
    k = max(1, int(num_speculative_tokens))
    ids = [int(t) for t in np.asarray(input_ids).reshape(-1)]
    if not ids:
        raise ValueError("input_ids must contain at least one token")
    target.eval(), draft.eval()
    rng = np.random.default_rng(cfg.seed)
    cap = len(ids) + cfg.max_new_tokens + k + 1
    tc, dc = target.new_cache(1, cap), draft.new_cache(1, cap)
    # prefill everything except the last prompt token; each round feeds from the last accepted token
    if len(ids) > 1:
        target(np.asarray([ids[:-1]]), cache=tc)
        draft(np.asarray([ids[:-1]]), cache=dc)
    out = list(ids)
    stats = {"rounds": 0, "drafted": 0, "accepted": 0, "target_calls": 0, "draft_calls": 0}
    while len(out) - len(ids) < cfg.max_new_tokens:
        n_left = cfg.max_new_tokens - (len(out) - len(ids))
        kk = min(k, n_left)
        base = len(out) - 1  # position of the last accepted token (not yet in either cache)
        # 1. draft kk tokens
        drafted, qs = [], []
        tok = out[-1]
        for _ in range(kk):
            logits = draft(np.asarray([[tok]]), cache=dc, last_only=True).numpy()[0, -1]
            stats["draft_calls"] += 1
            if cfg.do_sample:
                q = _probs(logits[None], cfg)[0]
                tok = _draw(q, rng)
                qs.append(q)
            else:
                tok = int(np.argmax(logits))
            drafted.append(tok)
        # 2. verify: target scores [last accepted] + drafted in one pass -> kk + 1 next-token distributions
        tl = target(np.asarray([[out[-1]] + drafted]), cache=tc).numpy()[0]
        stats["target_calls"] += 1
        stats["rounds"] += 1
        stats["drafted"] += kk
        accepted: list[int] = []
        nxt: Optional[int] = None
        for i, x in enumerate(drafted):
            if cfg.do_sample:
                p = _probs(tl[i][None], cfg)[0]
                q = qs[i]
                if rng.random() < min(1.0, p[x] / max(q[x], 1e-300)):
                    accepted.append(x)
                    continue
                resid = np.maximum(p - q, 0.0)
                nxt = _draw(resid if resid.sum() > 0 else p, rng)
            else:
                best = int(np.argmax(tl[i]))
                if best == x:
                    accepted.append(x)
                    continue
                nxt = best
            break
        if nxt is None:  # all drafted tokens accepted: bonus token from the target's last distribution
            nxt = _draw(_probs(tl[kk][None], cfg)[0], rng) if cfg.do_sample else int(np.argmax(tl[kk]))
        stats["accepted"] += len(accepted)
        new = accepted + [nxt]
        # 3. roll both caches back to the accepted prefix (the new last token is fed next round)
        tc.truncate(base + 1 + len(accepted))
        dc.truncate(min(dc.length, base + 1 + len(accepted)))
        for t in new:
            out.append(t)
            if t in eos or len(out) - len(ids) >= cfg.max_new_tokens:
                break
        if out[-1] in eos:
            break
        if dc.length < len(out) - 1:  # draft cache misses accepted tokens it did not see (all accepted case)
            missing = out[dc.length:len(out) - 1]
            draft(np.asarray([missing]), cache=dc)
            stats["draft_calls"] += 1
    produced = len(out) - len(ids)
    stats["acceptance_rate"] = stats["accepted"] / max(stats["drafted"], 1)
    stats["tokens_per_target_call"] = produced / max(stats["target_calls"], 1)
    return np.asarray(out, dtype=np.int64), stats
