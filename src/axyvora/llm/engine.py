"""LLM serving engine: PagedAttention KV cache, prefix caching, continuous batching, multi-LoRA.

::

    from axyvora.llm import LLMEngine, SamplingParams

    engine = LLMEngine(model, block_size=16, num_blocks=512, max_num_seqs=32)
    engine.add_request(prompt_ids, SamplingParams(max_new_tokens=64, temperature=0.8, top_p=0.95))
    engine.add_request(other_ids, SamplingParams(max_new_tokens=16), adapter="customer-a")   # LoRA per request
    while engine.has_unfinished():
        for out in engine.step():          # one iteration: every running sequence advances one token
            print(out.request_id, out.new_token, out.finished)

    engine.generate([p1, p2, p3], SamplingParams(max_new_tokens=32))   # convenience: run to completion

**Paged KV cache** (Kwon et al. 2023, vLLM). Keys and values live in fixed-size *blocks* of a
shared pool (``(num_blocks, kv_heads, block_size, head_dim)`` per layer). Each sequence owns a
*block table*; memory is allocated one block at a time as the sequence grows, so there is no
per-sequence reservation of ``max_length`` and no fragmentation beyond the last block.

**Prefix caching.** Every full block is identified by a hash chained over the token ids (and
LoRA adapter) of all blocks before it. A new request whose prompt starts with cached blocks
reuses them (reference counted) and only computes the rest. Blocks that no sequence uses stay
cached until the pool needs the space (least recently used first).

**Continuous batching** (Yu et al. 2022, Orca). Scheduling happens every iteration: running
sequences each decode one token, new requests are admitted as soon as there are free slots,
tokens in the budget and blocks for their prompts, and finished sequences leave immediately.
When the pool runs out during decoding, the most recently admitted sequence is *preempted*
(its blocks are freed) and recomputed later — outputs are unaffected.

**Multi-LoRA.** Requests may name a LoRA adapter of the model (``apply_lora`` / ``add_adapter``);
sequences with different adapters run in the same batch (see ``finetune.multi_adapter_batch``).

Greedy outputs are identical to :func:`~axyvora.llm.generate` (tested). This engine runs on
the NumPy backend; attention gathers each sequence's blocks (no custom paged kernel), so the
gains are memory capacity, prefix reuse and batching, not a faster attention kernel.
"""

from __future__ import annotations

import itertools
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence, Union

import numpy as np

from .._state import no_grad
from .._tensor import _make
from ..ops.attention import attention_forward
from .generation import GenerationConfig, sample_next
from .model import CausalLM, _rotate_half

__all__ = ["LLMEngine", "SamplingParams", "RequestOutput", "PagedKVCache", "BlockAllocator", "CompletedRequest"]


# --------------------------------------------------------------------------- #
# sampling parameters / outputs
# --------------------------------------------------------------------------- #
@dataclass
class SamplingParams:
    max_new_tokens: int = 32
    do_sample: bool = False
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    repetition_penalty: float = 1.0
    eos_token_id: Any = "model"  # "model" = the model config's eos; None = never stop early
    seed: Optional[int] = None

    def generation_config(self) -> GenerationConfig:
        sample = self.do_sample or self.temperature != 1.0 or self.top_k is not None or self.top_p is not None
        cfg = GenerationConfig(max_new_tokens=self.max_new_tokens, do_sample=sample, temperature=self.temperature,
                               top_k=self.top_k, top_p=self.top_p, repetition_penalty=self.repetition_penalty)
        cfg.validate()
        return cfg


@dataclass
class RequestOutput:
    request_id: Any
    new_token: int
    finished: bool
    finish_reason: Optional[str] = None


@dataclass
class CompletedRequest:
    request_id: Any
    prompt_ids: list
    output_ids: list
    finish_reason: str
    adapter: Optional[str]
    num_cached_tokens: int
    time_to_first_token: float
    latency: float


@dataclass
class _Seq:
    request_id: Any
    prompt: list
    params: SamplingParams
    cfg: GenerationConfig
    adapter: Optional[str]
    eos: set
    rng: np.random.Generator
    arrival: float
    output: list = field(default_factory=list)
    blocks: list = field(default_factory=list)
    num_computed: int = 0
    num_cached: int = 0
    first_token_time: Optional[float] = None
    preemptions: int = 0

    @property
    def tokens(self) -> list:
        return self.prompt + self.output


# --------------------------------------------------------------------------- #
# block allocator with prefix caching
# --------------------------------------------------------------------------- #
class BlockAllocator:
    """Reference-counted block pool with a content-addressed prefix cache (LRU eviction)."""

    def __init__(self, num_blocks: int, enable_prefix_caching: bool = True) -> None:
        if num_blocks < 1:
            raise ValueError("num_blocks must be >= 1")
        self.num_blocks = int(num_blocks)
        self.refcount = np.zeros(self.num_blocks, dtype=np.int64)
        self.free: deque = deque(range(self.num_blocks))
        self.enable_prefix_caching = enable_prefix_caching
        self.cached: dict[int, int] = {}  # hash -> block
        self.block_hash: dict[int, int] = {}  # block -> hash
        self.evictable: "OrderedDict[int, None]" = OrderedDict()  # cached blocks with refcount 0 (LRU order)
        self.hits = self.queries = 0

    @property
    def num_free(self) -> int:
        """Blocks that can be handed out (free or evictable cached ones)."""
        return len(self.free) + len(self.evictable)

    def allocate(self) -> int:
        if self.free:
            b = self.free.popleft()
        elif self.evictable:
            b, _ = self.evictable.popitem(last=False)
            del self.cached[self.block_hash.pop(b)]
        else:
            raise MemoryError("KV-cache block pool exhausted")
        self.refcount[b] = 1
        return b

    def release(self, block: int) -> None:
        self.refcount[block] -= 1
        if self.refcount[block] == 0:
            if block in self.block_hash:
                self.evictable[block] = None
            else:
                self.free.append(block)

    def lookup(self, h: int) -> Optional[int]:
        self.queries += 1
        b = self.cached.get(h)
        if b is None:
            return None
        self.hits += 1
        if self.refcount[b] == 0:
            self.evictable.pop(b, None)
        self.refcount[b] += 1
        return b

    def register(self, block: int, h: int) -> None:
        if not self.enable_prefix_caching or block in self.block_hash or h in self.cached:
            return
        self.cached[h] = block
        self.block_hash[block] = h


def _block_hashes(tokens: Sequence[int], block_size: int, adapter: Optional[str]) -> list:
    out, parent = [], hash(("axyvora-prefix", adapter))
    for i in range(len(tokens) // block_size):
        parent = hash((parent, tuple(tokens[i * block_size:(i + 1) * block_size])))
        out.append(parent)
    return out


class PagedKVCache:
    """Per-layer key/value pools of shape ``(num_blocks, kv_heads, block_size, head_dim)``."""

    def __init__(self, config: Any, num_blocks: int, block_size: int, dtype: Any = np.float32,
                 enable_prefix_caching: bool = True) -> None:
        self.block_size = int(block_size)
        self.num_blocks = int(num_blocks)
        shape = (self.num_blocks, config.num_kv_heads, self.block_size, config.head_dim)
        self.keys = [np.zeros(shape, dtype=dtype) for _ in range(config.num_layers)]
        self.values = [np.zeros(shape, dtype=dtype) for _ in range(config.num_layers)]
        self.allocator = BlockAllocator(num_blocks, enable_prefix_caching)

    def nbytes(self) -> int:
        return sum(k.nbytes + v.nbytes for k, v in zip(self.keys, self.values))

    def write(self, layer: int, blocks: Sequence[int], start: int, k: np.ndarray, v: np.ndarray) -> None:
        """Store ``k``/``v`` (``(n, kv_heads, head_dim)``) for positions ``start .. start + n``."""
        pos = np.arange(start, start + k.shape[0])
        blk = np.asarray(blocks, dtype=np.int64)[pos // self.block_size]
        off = pos % self.block_size
        self.keys[layer][blk, :, off] = k
        self.values[layer][blk, :, off] = v

    def gather(self, layer: int, tables: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Keys/values of block tables ``(B, max_blocks)`` as ``(B, kv_heads, max_blocks * block_size, D)``."""
        k = self.keys[layer][tables]  # (B, nb, H, bs, D)
        v = self.values[layer][tables]
        b, nb, h, bs, d = k.shape
        k = k.transpose(0, 2, 1, 3, 4).reshape(b, h, nb * bs, d)
        v = v.transpose(0, 2, 1, 3, 4).reshape(b, h, nb * bs, d)
        return k, v


# --------------------------------------------------------------------------- #
# engine
# --------------------------------------------------------------------------- #
class LLMEngine:
    """Continuous-batching inference engine over a :class:`~axyvora.llm.CausalLM` (see module docstring).

    Args:
        model: the language model (LoRA adapters, if any, are selected per request).
        block_size: tokens per KV block.
        num_blocks: size of the block pool. Default: enough for ``max_num_seqs`` sequences of
            ``max_model_len`` tokens.
        max_num_seqs: maximum sequences decoding at once.
        max_num_batched_tokens: token budget per iteration (prefill tokens + one per decoding sequence).
        max_model_len: longest sequence (prompt + output); default ``config.max_position_embeddings``.
        enable_prefix_caching: reuse KV blocks of shared prompt prefixes.
    """

    def __init__(self, model: CausalLM, block_size: int = 16, num_blocks: Optional[int] = None,
                 max_num_seqs: int = 32, max_num_batched_tokens: int = 2048, max_model_len: Optional[int] = None,
                 enable_prefix_caching: bool = True, cache_dtype: Any = None) -> None:
        self.model = model.eval()
        self.config = model.config
        self.block_size = int(block_size)
        self.max_model_len = int(max_model_len or self.config.max_position_embeddings)
        self.max_num_seqs = int(max_num_seqs)
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        if num_blocks is None:
            num_blocks = self.max_num_seqs * -(-self.max_model_len // self.block_size)
        dtype = cache_dtype or model.embed_tokens.weight.dtype
        self.cache = PagedKVCache(self.config, num_blocks, self.block_size, dtype, enable_prefix_caching)
        self.waiting: deque = deque()
        self.running: list[_Seq] = []
        self.completed: dict[Any, CompletedRequest] = {}
        self._ids = itertools.count()
        self.stats = {"steps": 0, "prefill_tokens": 0, "decode_tokens": 0, "cached_tokens": 0, "preemptions": 0,
                      "max_batch": 0}
        self._lora = any(type(m).__name__ == "LoRALinear" for m in model.modules())

    # -- requests ----------------------------------------------------------------------------- #
    def add_request(self, prompt_ids: Iterable[int], params: Optional[SamplingParams] = None,
                    adapter: Optional[str] = None, request_id: Any = None) -> Any:
        prompt = [int(t) for t in np.asarray(list(prompt_ids)).reshape(-1)]
        if not prompt:
            raise ValueError("prompt must contain at least one token")
        params = params or SamplingParams()
        if len(prompt) + params.max_new_tokens > self.max_model_len:
            raise ValueError(f"prompt ({len(prompt)}) + max_new_tokens ({params.max_new_tokens}) exceeds "
                             f"max_model_len ({self.max_model_len})")
        need = -(-(len(prompt) + params.max_new_tokens) // self.block_size)
        if need > self.cache.num_blocks:
            raise ValueError(f"the request needs {need} KV blocks but the pool has {self.cache.num_blocks}")
        if adapter is not None and not self._lora:
            raise ValueError("adapter given but the model has no LoRA layers")
        eos = params.eos_token_id if params.eos_token_id != "model" else self.config.eos_token_id
        from .generation import _eos_set

        eos_set = _eos_set(eos)
        rid = request_id if request_id is not None else next(self._ids)
        self.waiting.append(_Seq(rid, prompt, params, params.generation_config(), adapter, eos_set,
                                 np.random.default_rng(params.seed), time.perf_counter()))
        return rid

    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.running)

    # -- scheduling --------------------------------------------------------------------------- #
    def _free(self, seq: _Seq) -> None:
        for b in seq.blocks:
            self.cache.allocator.release(b)
        seq.blocks = []
        seq.num_computed = 0

    def _ensure_blocks(self, seq: _Seq, n_tokens: int) -> bool:
        need = -(-n_tokens // self.block_size) - len(seq.blocks)
        if need > self.cache.allocator.num_free:
            return False
        for _ in range(need):
            seq.blocks.append(self.cache.allocator.allocate())
        return True

    def _admit(self, seq: _Seq) -> bool:
        tokens = seq.tokens
        alloc = self.cache.allocator
        matched: list[int] = []
        if alloc.enable_prefix_caching:
            for h in _block_hashes(tokens, self.block_size, seq.adapter):
                b = alloc.lookup(h)
                if b is None:
                    break
                matched.append(b)
            if matched and len(matched) * self.block_size >= len(tokens):  # keep >= 1 token to compute
                alloc.release(matched.pop())
        seq.blocks = matched
        seq.num_computed = seq.num_cached = len(matched) * self.block_size
        if not self._ensure_blocks(seq, len(tokens)):
            self._free(seq)
            seq.num_cached = 0
            return False
        return True

    def _schedule(self) -> tuple[list, list]:
        """Pick this iteration's work: (prefill sequences, decode sequences)."""
        decodes = []
        for seq in list(self.running):  # every running sequence needs room for one more token
            if seq not in self.running:  # preempted below
                continue
            while not self._ensure_blocks(seq, len(seq.tokens)):
                victim = self.running[-1]  # most recently admitted
                self.running.remove(victim)
                self._free(victim)
                victim.preemptions += 1
                self.stats["preemptions"] += 1
                self.waiting.appendleft(victim)
                if victim is seq:
                    break
            if seq in self.running:
                decodes.append(seq)
        budget = self.max_num_batched_tokens - len(decodes)
        prefills = []
        while self.waiting and len(self.running) < self.max_num_seqs:
            seq = self.waiting[0]
            if not self._admit(seq):
                break
            n = len(seq.tokens) - seq.num_computed
            if n > budget and (prefills or decodes):  # too long for this iteration's budget
                self._free(seq)
                break
            self.waiting.popleft()
            self.running.append(seq)
            prefills.append(seq)
            budget -= n
            self.stats["cached_tokens"] += seq.num_cached
        return prefills, decodes

    # -- model execution ---------------------------------------------------------------------- #
    def _rope(self, x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        return x * cos + _rotate_half(_make(x)).data * sin

    @no_grad()
    def _forward(self, items: list[tuple[_Seq, list, int]]) -> np.ndarray:
        """Run new tokens of several sequences; return last-position logits ``(len(items), vocab)``."""
        m, c = self.model, self.config
        tokens = np.concatenate([np.asarray(t, dtype=np.int64) for _, t, _ in items])
        positions = np.concatenate([np.arange(s, s + len(t)) for _, t, s in items])
        lens = [len(t) for _, t, _ in items]
        offsets = np.r_[0, np.cumsum(lens)]
        x = m.embed_tokens(_make(tokens))  # (T, hidden)
        cos = sin = None
        if c.arch == "gpt2":
            x = x + m.pos_embed(_make(positions))
        else:
            cos_t, sin_t = m._rope.tables(positions[None], x.dtype)  # (1, 1, T, D)
            cos, sin = cos_t.data[0, 0][:, None, :], sin_t.data[0, 0][:, None, :]
        rows = None
        if self._lora:
            rows = np.asarray([seq.adapter for (seq, t, _) in items for _ in t], dtype=object)
        nh, nkv, hd = c.num_heads, c.num_kv_heads, c.head_dim
        decode_idx = [i for i, n in enumerate(lens) if n == 1]
        prefill_idx = [i for i, n in enumerate(lens) if n > 1]
        for li, layer in enumerate(m.layers):
            attn = layer.attn
            h = layer.norm1(x)
            if rows is not None:
                from ..finetune.lora import multi_adapter_batch

                with multi_adapter_batch(attn, rows):
                    q, k, v = attn.q_proj(h).data, attn.k_proj(h).data, attn.v_proj(h).data
            else:
                q, k, v = attn.q_proj(h).data, attn.k_proj(h).data, attn.v_proj(h).data
            q, k, v = q.reshape(-1, nh, hd), k.reshape(-1, nkv, hd), v.reshape(-1, nkv, hd)
            if cos is not None:
                q, k = self._rope(q, cos, sin), self._rope(k, cos, sin)
            out = np.empty_like(q)
            for i, (seq, _, start) in enumerate(items):
                a, b = offsets[i], offsets[i + 1]
                self.cache.write(li, seq.blocks, start, k[a:b], v[a:b])
            for i in prefill_idx:
                seq, _, start = items[i]
                a, b = offsets[i], offsets[i + 1]
                ctx = start + lens[i]
                kk, vv = self.cache.gather(li, np.asarray([seq.blocks[:-(-ctx // self.block_size)]]))
                o = attention_forward(q[a:b].transpose(1, 0, 2)[None], kk[:, :, :ctx], vv[:, :, :ctx], None,
                                      attn.scale, True)
                out[a:b] = o[0].transpose(1, 0, 2)
            if decode_idx:  # one query per sequence: batch them with padded block tables and a mask
                ctxs = np.asarray([items[i][2] + 1 for i in decode_idx])
                nb = int(-(-ctxs.max() // self.block_size))
                tables = np.zeros((len(decode_idx), nb), dtype=np.int64)
                for r, i in enumerate(decode_idx):
                    blocks = items[i][0].blocks[:nb]
                    tables[r, :len(blocks)] = blocks
                kk, vv = self.cache.gather(li, tables)
                valid = np.arange(nb * self.block_size)[None, :] < ctxs[:, None]
                mask = valid[:, None, None, :]
                qd = q[offsets[decode_idx]][:, :, None, :]  # (B, nh, 1, D)
                o = attention_forward(qd, kk, vv, mask, attn.scale, False)
                out[offsets[decode_idx]] = o[:, :, 0, :]
            o_in = _make(out.reshape(-1, nh * hd))
            if rows is not None:
                from ..finetune.lora import multi_adapter_batch

                with multi_adapter_batch(attn, rows):
                    x = x + attn.o_proj(o_in)
                with multi_adapter_batch(layer.mlp, rows):
                    x = x + layer.mlp(layer.norm2(x))
            else:
                x = x + attn.o_proj(o_in)
                x = x + layer.mlp(layer.norm2(x))
        last = x[_make(offsets[1:] - 1)]
        from ..nn import functional as F

        return F.linear(m.norm(last), m.lm_weight).data

    # -- one iteration ------------------------------------------------------------------------ #
    def step(self) -> list[RequestOutput]:
        """Schedule, run one forward pass over all scheduled sequences and sample one token each."""
        prefills, decodes = self._schedule()
        if not prefills and not decodes:
            if self.waiting:
                raise RuntimeError("cannot schedule any request: the KV block pool is too small")
            return []
        items = [(s, s.tokens[s.num_computed:], s.num_computed) for s in prefills]
        items += [(s, s.tokens[-1:], len(s.tokens) - 1) for s in decodes]
        logits = self._forward(items)
        self.stats["steps"] += 1
        self.stats["prefill_tokens"] += sum(len(t) for _, t, _ in items[:len(prefills)])
        self.stats["decode_tokens"] += len(decodes)
        self.stats["max_batch"] = max(self.stats["max_batch"], len(items))
        outputs = []
        now = time.perf_counter()
        for row, (seq, _, _) in enumerate(items):
            seq.num_computed = len(seq.tokens)
            if self.cache.allocator.enable_prefix_caching:  # newly completed full blocks become reusable
                for bi, h in enumerate(_block_hashes(seq.tokens, self.block_size, seq.adapter)):
                    self.cache.allocator.register(seq.blocks[bi], h)
            seqs = np.asarray([seq.tokens], dtype=np.int64)
            tok = int(sample_next(logits[row:row + 1], seqs, seq.cfg, seq.rng)[0])
            if seq.first_token_time is None:
                seq.first_token_time = now
            seq.output.append(tok)
            reason = None
            if tok in seq.eos:
                reason = "stop"
            elif len(seq.output) >= seq.params.max_new_tokens:
                reason = "length"
            if reason is not None:
                self.running.remove(seq)
                self._free(seq)
                self.completed[seq.request_id] = CompletedRequest(
                    seq.request_id, seq.prompt, list(seq.output), reason, seq.adapter, seq.num_cached,
                    seq.first_token_time - seq.arrival, now - seq.arrival)
            outputs.append(RequestOutput(seq.request_id, tok, reason is not None, reason))
        return outputs

    # -- convenience -------------------------------------------------------------------------- #
    def generate(self, prompts: Sequence[Iterable[int]], params: Union[SamplingParams, Sequence[SamplingParams],
                                                                        None] = None,
                 adapters: Optional[Sequence[Optional[str]]] = None) -> list[CompletedRequest]:
        """Add every prompt, run until all finish, and return the results in prompt order."""
        plist = params if isinstance(params, (list, tuple)) else [params] * len(prompts)
        alist = adapters if adapters is not None else [None] * len(prompts)
        ids = [self.add_request(p, sp, a) for p, sp, a in zip(prompts, plist, alist)]
        while self.has_unfinished():
            self.step()
        return [self.completed.pop(i) for i in ids]

    def cache_usage(self) -> dict:
        a = self.cache.allocator
        used = int((a.refcount > 0).sum())
        return {"blocks_total": a.num_blocks, "blocks_used": used, "blocks_cached_idle": len(a.evictable),
                "prefix_hit_rate": a.hits / a.queries if a.queries else 0.0, "pool_bytes": self.cache.nbytes()}
