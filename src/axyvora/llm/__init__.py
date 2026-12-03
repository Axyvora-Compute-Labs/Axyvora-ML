"""LLM inference: decoder-only transformers, KV-cache, sampling, streaming, Hugging Face loading.

Example::

    from axyvora import llm

    model = llm.from_pretrained("path/to/hf-checkpoint")          # gpt2 / llama / mistral / qwen2
    tok = llm.ByteLevelBPETokenizer.from_pretrained("path/to/hf-checkpoint")
    ids = llm.generate(model, tok.encode("Once upon a time"), max_new_tokens=50,
                       temperature=0.8, top_p=0.95, repetition_penalty=1.1, seed=0)
    for piece in llm.stream_text(model, tok, "Hello", max_new_tokens=20):
        print(piece, end="", flush=True)
"""

from .config import LLMConfig
from .engine import BlockAllocator, CompletedRequest, LLMEngine, PagedKVCache, RequestOutput, SamplingParams
from .generation import (
    GenerationConfig,
    apply_repetition_penalty,
    apply_top_k,
    apply_top_p,
    generate,
    sample_next,
    stream_generate,
    stream_text,
)
from .hf import axyvora_to_hf, from_pretrained, hf_to_axyvora, load_hf_state_dict, save_pretrained
from .model import CausalLM, DecoderBlock, KVCache, SelfAttention
from .speculative import speculative_generate
from .tokenizer import ByteLevelBPETokenizer

__all__ = [
    "LLMEngine", "SamplingParams", "RequestOutput", "CompletedRequest", "PagedKVCache", "BlockAllocator",
    "speculative_generate",
    "LLMConfig", "CausalLM", "DecoderBlock", "SelfAttention", "KVCache", "GenerationConfig", "generate",
    "stream_generate", "stream_text", "sample_next", "apply_repetition_penalty", "apply_top_k", "apply_top_p",
    "from_pretrained", "save_pretrained", "load_hf_state_dict", "hf_to_axyvora", "axyvora_to_hf",
    "ByteLevelBPETokenizer",
]
