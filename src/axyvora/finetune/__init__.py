"""Fine-tuning: LoRA adapters, parameter freezing, pretrained-weight loading.

Example::

    from axyvora import finetune, llm

    model = llm.from_pretrained("path/to/checkpoint")
    finetune.apply_lora(model, targets=["q_proj", "v_proj"], r=8, alpha=16)
    opt = ax.optim.AdamW(finetune.trainable_parameters(model), lr=2e-4)
    ...                                   # train as usual: only adapter weights change
    finetune.save_adapter(model, "my-adapter")          # a few hundred KB
    finetune.merge_and_unload(model)                    # plain Linear layers again, e.g. for export

Mixed precision lives in :mod:`axyvora.amp`.
"""

from .lora import (
    LoRAConfig,
    LoRALinear,
    add_adapter,
    apply_lora,
    delete_adapter,
    disable_adapters,
    load_adapter,
    lora_modules,
    lora_state_dict,
    mark_only_lora_trainable,
    merge_and_unload,
    merge_lora,
    multi_adapter_batch,
    save_adapter,
    set_adapter,
    unmerge_lora,
)
from .utils import count_parameters, freeze, load_pretrained, trainable_parameters, unfreeze

__all__ = [
    "LoRAConfig", "LoRALinear", "apply_lora", "add_adapter", "delete_adapter", "disable_adapters", "load_adapter",
    "lora_modules", "lora_state_dict", "mark_only_lora_trainable", "merge_and_unload", "merge_lora", "save_adapter",
    "set_adapter", "unmerge_lora", "count_parameters", "freeze", "load_pretrained", "trainable_parameters",
    "unfreeze", "multi_adapter_batch",
]
