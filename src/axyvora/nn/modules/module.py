"""``Module`` base class and containers."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Dict, Iterable, Iterator, NamedTuple, Optional, Union

import numpy as np

from ... import backend as _backend
from ... import dtypes as _dt
from ..._state import no_grad
from ..._tensor import Parameter, Tensor

__all__ = ["Module", "Sequential", "ModuleList", "ModuleDict", "ParameterList", "ParameterDict"]


class _IncompatibleKeys(NamedTuple):
    missing_keys: list
    unexpected_keys: list


class _RemovableHandle:
    def __init__(self, store: dict, key: int) -> None:
        self._store, self._key = store, key

    def remove(self) -> None:
        self._store.pop(self._key, None)


_hook_id = 0

#: ``(is_symbolic(args, kwargs), record(module, args, kwargs))``, installed by the functional API
#: (``nn.Input``) the first time it is used; until then ``Module.__call__`` pays one global lookup.
_symbolic_hook: Optional[tuple] = None


def _next_hook_id() -> int:
    global _hook_id
    _hook_id += 1
    return _hook_id


class Module:
    """Base class for all neural-network modules.

    Sub-classes assign :class:`~axyvora.Parameter`\\ s, buffers and child modules as
    attributes in ``__init__`` and implement :meth:`forward`::

        class MLP(ax.nn.Module):
            def __init__(self):
                super().__init__()
                self.fc1 = ax.nn.Linear(784, 128)
                self.fc2 = ax.nn.Linear(128, 10)

            def forward(self, x):
                return self.fc2(ax.relu(self.fc1(x)))
    """

    training: bool

    def __init__(self) -> None:
        d = self.__dict__
        d["training"] = True
        d["_parameters"] = OrderedDict()
        d["_buffers"] = OrderedDict()
        d["_non_persistent_buffers"] = set()
        d["_modules"] = OrderedDict()
        d["_forward_pre_hooks"] = OrderedDict()
        d["_forward_hooks"] = OrderedDict()

    # ------------------------------------------------------------------ #
    # attribute management
    # ------------------------------------------------------------------ #
    def _remove_name(self, name: str) -> None:
        d = self.__dict__
        d.pop(name, None)
        for store in ("_parameters", "_buffers", "_modules"):
            s = d.get(store)
            if s is not None:
                s.pop(name, None)
        d.get("_non_persistent_buffers", set()).discard(name)

    def __setattr__(self, name: str, value: Any) -> None:
        d = self.__dict__
        params = d.get("_parameters")
        if isinstance(value, Parameter):
            if params is None:
                raise AttributeError("cannot assign parameters before Module.__init__() call")
            self._remove_name(name)
            params[name] = value
            return
        if params is not None and name in params:
            if value is not None and not isinstance(value, Tensor):
                raise TypeError(f"cannot assign {type(value).__name__} as parameter {name!r}")
            params[name] = value
            return
        modules = d.get("_modules")
        if isinstance(value, Module):
            if modules is None:
                raise AttributeError("cannot assign a module before Module.__init__() call")
            self._remove_name(name)
            modules[name] = value
            return
        if modules is not None and name in modules:
            if value is not None:
                raise TypeError(f"cannot assign {type(value).__name__} as child module {name!r}")
            modules[name] = value
            return
        buffers = d.get("_buffers")
        if buffers is not None and name in buffers:
            if value is not None and not isinstance(value, Tensor):
                raise TypeError(f"cannot assign {type(value).__name__} as buffer {name!r}")
            buffers[name] = value
            return
        object.__setattr__(self, name, value)

    def __getattr__(self, name: str) -> Any:
        d = self.__dict__
        for store in ("_parameters", "_buffers", "_modules"):
            s = d.get(store)
            if s is not None and name in s:
                return s[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __delattr__(self, name: str) -> None:
        d = self.__dict__
        for store in ("_parameters", "_buffers", "_modules"):
            if name in d.get(store, {}):
                del d[store][name]
                d["_non_persistent_buffers"].discard(name)
                return
        object.__delattr__(self, name)

    def __dir__(self) -> list:
        keys = list(super().__dir__())
        for store in ("_parameters", "_buffers", "_modules"):
            keys += list(self.__dict__.get(store, {}))
        return sorted(set(keys))

    def register_parameter(self, name: str, param: Optional[Parameter]) -> None:
        if param is not None and not isinstance(param, Parameter):
            raise TypeError("register_parameter expects a Parameter or None")
        self._remove_name(name)
        self._parameters[name] = param

    def register_buffer(self, name: str, tensor: Optional[Tensor], persistent: bool = True) -> None:
        """Register non-trainable state (saved in ``state_dict`` unless ``persistent=False``)."""
        if tensor is not None and not isinstance(tensor, Tensor):
            raise TypeError("buffers must be Tensors or None")
        self._remove_name(name)
        self._buffers[name] = tensor
        if not persistent:
            self._non_persistent_buffers.add(name)

    def add_module(self, name: str, module: Optional["Module"]) -> None:
        if module is not None and not isinstance(module, Module):
            raise TypeError(f"{type(module).__name__} is not a Module subclass")
        if "." in name:
            raise KeyError("module name can't contain '.'")
        self._remove_name(name)
        self._modules[name] = module

    register_module = add_module

    def get_submodule(self, target: str) -> "Module":
        mod: Module = self
        if target == "":
            return mod
        for item in target.split("."):
            mod = getattr(mod, item)
            if not isinstance(mod, Module):
                raise AttributeError(f"{item} is not a Module")
        return mod

    def get_parameter(self, target: str) -> Parameter:
        *path, name = target.split(".")
        return getattr(self.get_submodule(".".join(path)), name)

    # ------------------------------------------------------------------ #
    # forward & hooks
    # ------------------------------------------------------------------ #
    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError(f"Module [{type(self).__name__}] is missing the required \"forward\" function")

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if _symbolic_hook is not None and _symbolic_hook[0](args, kwargs):
            return _symbolic_hook[1](self, args, kwargs)  # building an nn.Model graph
        d = self.__dict__
        pre, post = d["_forward_pre_hooks"], d["_forward_hooks"]
        if pre:
            for hook in list(pre.values()):
                res = hook(self, args)
                if res is not None:
                    args = res if isinstance(res, tuple) else (res,)
        if "_input_signature" not in d and args:  # remembered once, for save("model.axm") without examples
            first = args[0]
            if isinstance(first, (Tensor, np.ndarray)) and first.ndim >= 1:
                d["_input_signature"] = (tuple(first.shape[1:]), np.dtype(first.dtype), len(args))
        out = self.forward(*args, **kwargs)
        if post:
            for hook in list(post.values()):
                res = hook(self, args, out)
                if res is not None:
                    out = res
        return out

    def register_forward_pre_hook(self, hook: Callable) -> _RemovableHandle:
        key = _next_hook_id()
        self._forward_pre_hooks[key] = hook
        return _RemovableHandle(self._forward_pre_hooks, key)

    def register_forward_hook(self, hook: Callable) -> _RemovableHandle:
        """``hook(module, inputs, output) -> output | None`` runs after ``forward``."""
        key = _next_hook_id()
        self._forward_hooks[key] = hook
        return _RemovableHandle(self._forward_hooks, key)

    # ------------------------------------------------------------------ #
    # traversal
    # ------------------------------------------------------------------ #
    def named_modules(self, memo: Optional[set] = None, prefix: str = "",
                      remove_duplicate: bool = True) -> Iterator[tuple[str, "Module"]]:
        if memo is None:
            memo = set()
        if remove_duplicate:
            if id(self) in memo:
                return
            memo.add(id(self))
        yield prefix, self
        for name, mod in self._modules.items():
            if mod is None:
                continue
            sub = f"{prefix}.{name}" if prefix else name
            yield from mod.named_modules(memo, sub, remove_duplicate)

    def modules(self) -> Iterator["Module"]:
        for _, m in self.named_modules():
            yield m

    def named_children(self) -> Iterator[tuple[str, "Module"]]:
        seen = set()
        for name, mod in self._modules.items():
            if mod is not None and id(mod) not in seen:
                seen.add(id(mod))
                yield name, mod

    def children(self) -> Iterator["Module"]:
        for _, m in self.named_children():
            yield m

    def _named_members(self, store: str, prefix: str, recurse: bool, remove_duplicate: bool = True):
        memo: set = set()
        mods = self.named_modules(prefix=prefix, remove_duplicate=remove_duplicate) if recurse else [(prefix, self)]
        for mod_prefix, mod in mods:
            for name, v in mod.__dict__[store].items():
                if v is None:
                    continue
                if remove_duplicate:
                    if id(v) in memo:
                        continue
                    memo.add(id(v))
                yield (f"{mod_prefix}.{name}" if mod_prefix else name), v, mod, name

    def named_parameters(self, prefix: str = "", recurse: bool = True,
                         remove_duplicate: bool = True) -> Iterator[tuple[str, Parameter]]:
        for full, v, _, _ in self._named_members("_parameters", prefix, recurse, remove_duplicate):
            yield full, v

    def parameters(self, recurse: bool = True) -> Iterator[Parameter]:
        for _, p in self.named_parameters(recurse=recurse):
            yield p

    def named_buffers(self, prefix: str = "", recurse: bool = True) -> Iterator[tuple[str, Tensor]]:
        for full, v, _, _ in self._named_members("_buffers", prefix, recurse):
            yield full, v

    def buffers(self, recurse: bool = True) -> Iterator[Tensor]:
        for _, b in self.named_buffers(recurse=recurse):
            yield b

    def num_parameters(self, trainable_only: bool = False) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only))

    # ------------------------------------------------------------------ #
    # modes & gradients
    # ------------------------------------------------------------------ #
    def train(self, mode: bool = True) -> "Module":
        for m in self.modules():
            m.__dict__["training"] = bool(mode)
        return self

    def gradient_checkpointing_enable(self, segments: Optional[int] = None) -> "Module":
        """Recompute activations in backward instead of storing them (less memory, ~1 extra forward).

        Honoured by stacks of layers that know how to checkpoint themselves (``nn.Sequential``,
        ``nn.TransformerEncoder``/``Decoder``, ``llm.CausalLM``): each layer, or each of
        ``segments`` chunks, becomes one :func:`axyvora.func.checkpoint` region during training.
        """
        for m in self.modules():
            m.__dict__["gradient_checkpointing"] = True
            m.__dict__["checkpoint_segments"] = segments
        return self

    def gradient_checkpointing_disable(self) -> "Module":
        for m in self.modules():
            m.__dict__["gradient_checkpointing"] = False
        return self

    def _checkpointing(self) -> bool:
        from ..._state import STATE, is_grad_enabled

        return bool(self.__dict__.get("gradient_checkpointing")) and self.training and is_grad_enabled() \
            and STATE.observer is None

    def eval(self) -> "Module":
        return self.train(False)

    def requires_grad_(self, requires_grad: bool = True) -> "Module":
        for p in self.parameters():
            p.requires_grad_(requires_grad)
        return self

    def freeze(self) -> "Module":
        """Stop training all parameters of this module."""
        return self.requires_grad_(False)

    def unfreeze(self) -> "Module":
        return self.requires_grad_(True)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.parameters():
            if set_to_none or p.grad is None:
                p.grad = None
            else:
                p.grad = p.grad * 0.0

    def apply(self, fn: Callable[["Module"], None]) -> "Module":
        for m in self.children():
            m.apply(fn)
        fn(self)
        return self

    # ------------------------------------------------------------------ #
    # dtype / device
    # ------------------------------------------------------------------ #
    def _convert(self, fn: Callable[[Any], Any], floating_only: bool) -> "Module":
        for m in self.modules():
            for store in (m._parameters, m._buffers):
                for t in store.values():
                    if t is None or (floating_only and t.dtype.kind != "f"):
                        continue
                    t.data = fn(t.data)
                    if t.grad is not None:
                        t.grad.data = fn(t.grad.data)
        return self

    def to(self, *args: Any, **kwargs: Any) -> "Module":
        """``to(dtype)``, ``to(device)`` or both (in place; returns ``self``)."""
        dtype = kwargs.pop("dtype", None)
        device = kwargs.pop("device", None)
        for a in args:
            try:
                _backend.Device(a)
                device = a
            except (TypeError, ValueError):
                dtype = a
        if dtype is not None:
            dt = _dt.to_dtype(dtype)
            self._convert(lambda arr: arr.astype(dt), floating_only=True)
        if device is not None:
            self._convert(lambda arr: _backend.to_device(arr, device), floating_only=False)
        return self

    def float(self) -> "Module":
        return self.to(np.float32)

    def double(self) -> "Module":
        return self.to(np.float64)

    def half(self) -> "Module":
        return self.to(np.float16)

    def cpu(self) -> "Module":
        return self.to("cpu")

    def cuda(self, index: int = 0) -> "Module":  # pragma: no cover - GPU only
        return self.to(f"cuda:{index}")

    # ------------------------------------------------------------------ #
    # state dict
    # ------------------------------------------------------------------ #
    def save(self, path: str, example_inputs: Any = None, **export_kw: Any) -> str:
        """Save the model; the format follows the extension.

        * ``.axm`` — a portable inference graph (:func:`axyvora.export`, dynamic batch by
          default) runnable with ``ax.load_model`` / ``axyvora serve``. ``example_inputs``
          may be omitted once the model has been called (e.g. trained): the input shape of
          its first call is reused; a model starting with ``Linear`` also needs none.
        * ``.onnx`` — the same graph as ONNX (:func:`axyvora.onnx.export`).
        * ``.safetensors`` / anything else (e.g. ``.axs``) — the weights (``state_dict``);
          restore them with :meth:`load`.
        """
        path = str(path)
        ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        if ext in ("axm", "onnx"):
            if example_inputs is None:
                example_inputs = self._example_inputs()
            export_kw.setdefault("dynamic_batch", True)
            if ext == "axm":
                from ...deploy import export

                export(self, example_inputs, path, **export_kw)
            else:
                from ...onnx import export as onnx_export

                onnx_export(self, example_inputs, path, **export_kw)
            return path
        state = {k: v.numpy() for k, v in self.state_dict().items()}
        if ext == "safetensors":
            from ...serialization import save_safetensors

            save_safetensors(state, path)
        else:
            from ...serialization import save

            save(state, path)
        return path

    def _example_inputs(self) -> Any:
        sig = self.__dict__.get("_input_signature")
        if sig is not None:
            shape, dtype, n_args = sig
            if n_args != 1:
                raise ValueError("this model takes several inputs: pass example_inputs to save()")
            return np.zeros((1,) + shape, dtype=dtype)
        leaves = [m for m in self.modules() if not m._modules]
        if leaves and type(leaves[0]).__name__ == "Linear":  # e.g. Sequential(Linear(784, ...), ...)
            return np.zeros((1, leaves[0].in_features), dtype=_dt.get_default_dtype())
        raise ValueError("cannot infer the input shape: call the model once or pass example_inputs to save()")

    def load(self, path: str, strict: bool = True) -> "Module":
        """Load weights saved by :meth:`save` as ``.safetensors`` or ``.axs``. Returns ``self``.

        ``.axm`` / ``.onnx`` files are optimised inference graphs (constants may be folded),
        not weight files: run them with ``ax.load_model`` instead."""
        path = str(path)
        if path.lower().endswith((".axm", ".onnx")):
            raise ValueError(f"{path} is an inference graph, not a weight file: use ax.load_model() to run it, "
                             "and save weights with model.save('weights.safetensors')")
        if path.lower().endswith(".safetensors"):
            from ...serialization import load_safetensors

            state = load_safetensors(path)
        else:
            from ...serialization import load

            state = load(path)
            state = state.get("model", state) if isinstance(state, dict) and "model" in state else state
        self.load_state_dict({k: v for k, v in state.items()}, strict=strict)
        return self

    def state_dict(self, prefix: str = "", keep_vars: bool = False) -> "OrderedDict[str, Tensor]":
        """Mapping of dotted names to parameters and persistent buffers."""
        out: OrderedDict[str, Tensor] = OrderedDict()
        for mod_prefix, mod in self.named_modules(prefix=prefix.rstrip(".")):
            pre = f"{mod_prefix}." if mod_prefix else ""
            for name, p in mod._parameters.items():
                if p is not None:
                    out[pre + name] = p if keep_vars else p.detach()
            for name, b in mod._buffers.items():
                if b is not None and name not in mod._non_persistent_buffers:
                    out[pre + name] = b if keep_vars else b.detach()
        return out

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True) -> _IncompatibleKeys:
        """Copy values from ``state_dict`` into this module's parameters and buffers."""
        own = self.state_dict(keep_vars=True)
        missing = [k for k in own if k not in state_dict]
        unexpected = [k for k in state_dict if k not in own]
        errors = []
        with no_grad():
            for key, value in state_dict.items():
                if key not in own:
                    continue
                target = own[key]
                arr = value.numpy() if isinstance(value, Tensor) else np.asarray(value)
                if tuple(arr.shape) != tuple(target.shape):
                    errors.append(
                        f"size mismatch for {key}: copying a param with shape {tuple(arr.shape)}, "
                        f"the shape in current model is {tuple(target.shape)}."
                    )
                    continue
                target.copy_(arr.astype(target.dtype, copy=False))
        if strict:
            if missing:
                errors.insert(0, "Missing key(s) in state_dict: " + ", ".join(f'"{k}"' for k in missing) + ".")
            if unexpected:
                errors.insert(0, "Unexpected key(s) in state_dict: " + ", ".join(f'"{k}"' for k in unexpected) + ".")
        if errors:
            raise RuntimeError(
                f"Error(s) in loading state_dict for {type(self).__name__}:\n\t" + "\n\t".join(errors)
            )
        return _IncompatibleKeys(missing, unexpected)

    # ------------------------------------------------------------------ #
    # repr
    # ------------------------------------------------------------------ #
    def extra_repr(self) -> str:
        return ""

    def __repr__(self) -> str:
        lines = []
        extra = self.extra_repr()
        if extra:
            lines = extra.split("\n")
        for name, mod in self._modules.items():
            mod_str = repr(mod).replace("\n", "\n  ")
            lines.append(f"({name}): {mod_str}")
        main = type(self).__name__ + "("
        if lines:
            if len(lines) == 1 and not self._modules:
                main += lines[0]
            else:
                main += "\n  " + "\n  ".join(lines) + "\n"
        return main + ")"


# --------------------------------------------------------------------------- #
# containers
# --------------------------------------------------------------------------- #
class Sequential(Module):
    """Chain modules: ``Sequential(Linear(4, 8), ReLU(), Linear(8, 1))``."""

    def __init__(self, *args: Any) -> None:
        super().__init__()
        if len(args) == 1 and isinstance(args[0], (dict, OrderedDict)):
            for name, mod in args[0].items():
                self.add_module(name, mod)
        else:
            for i, mod in enumerate(args):
                self.add_module(str(i), mod)

    def forward(self, x: Any) -> Any:
        if isinstance(x, Tensor) and self._checkpointing() and len(self._modules) > 1:
            from ...func import checkpoint_sequential

            mods = list(self._modules.values())
            segs = self.__dict__.get("checkpoint_segments") or max(1, round(len(mods) ** 0.5))
            return checkpoint_sequential(mods, segs, x)
        for mod in self._modules.values():
            x = mod(x)
        return x

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        mods = list(self._modules.items())
        if isinstance(idx, slice):
            return Sequential(OrderedDict(mods[idx]))
        return mods[idx][1]

    def __setitem__(self, idx: int, module: Module) -> None:
        key = list(self._modules)[idx]
        self._modules[key] = module

    def __delitem__(self, idx: int) -> None:
        key = list(self._modules)[idx]
        del self._modules[key]

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def append(self, module: Module) -> "Sequential":
        self.add_module(str(len(self)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> "Sequential":
        for m in modules:
            self.append(m)
        return self

    def insert(self, index: int, module: Module) -> "Sequential":
        mods = list(self._modules.values())
        mods.insert(index, module)
        self._modules.clear()
        for i, m in enumerate(mods):
            self._modules[str(i)] = m
        return self


class ModuleList(Module):
    """A list of sub-modules that are registered (their parameters are visible)."""

    def __init__(self, modules: Optional[Iterable[Module]] = None) -> None:
        super().__init__()
        if modules is not None:
            self.extend(modules)

    def __getitem__(self, idx: Union[int, slice]) -> Any:
        mods = list(self._modules.values())
        if isinstance(idx, slice):
            return ModuleList(mods[idx])
        return mods[idx]

    def __setitem__(self, idx: int, module: Module) -> None:
        key = list(self._modules)[idx]
        self._modules[key] = module

    def __delitem__(self, idx: int) -> None:
        mods = list(self._modules.values())
        del mods[idx]
        self._modules.clear()
        for i, m in enumerate(mods):
            self._modules[str(i)] = m

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[Module]:
        return iter(self._modules.values())

    def __iadd__(self, modules: Iterable[Module]) -> "ModuleList":
        return self.extend(modules)

    def append(self, module: Module) -> "ModuleList":
        self.add_module(str(len(self)), module)
        return self

    def extend(self, modules: Iterable[Module]) -> "ModuleList":
        for m in modules:
            self.append(m)
        return self

    def insert(self, index: int, module: Module) -> None:
        mods = list(self._modules.values())
        mods.insert(index, module)
        self._modules.clear()
        for i, m in enumerate(mods):
            self._modules[str(i)] = m

    def forward(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError("ModuleList is a container; iterate over it in your forward()")


class ModuleDict(Module):
    """A dict of sub-modules."""

    def __init__(self, modules: Optional[Dict[str, Module]] = None) -> None:
        super().__init__()
        if modules is not None:
            self.update(modules)

    def __getitem__(self, key: str) -> Module:
        return self._modules[key]

    def __setitem__(self, key: str, module: Module) -> None:
        self.add_module(key, module)

    def __delitem__(self, key: str) -> None:
        del self._modules[key]

    def __contains__(self, key: str) -> bool:
        return key in self._modules

    def __len__(self) -> int:
        return len(self._modules)

    def __iter__(self) -> Iterator[str]:
        return iter(self._modules)

    def keys(self) -> Iterable[str]:
        return self._modules.keys()

    def values(self) -> Iterable[Module]:
        return self._modules.values()

    def items(self) -> Iterable[tuple[str, Module]]:
        return self._modules.items()

    def update(self, modules: Dict[str, Module]) -> None:
        for k, v in modules.items():
            self.add_module(k, v)

    def pop(self, key: str) -> Module:
        return self._modules.pop(key)

    def forward(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
        raise NotImplementedError("ModuleDict is a container")


class ParameterList(Module):
    def __init__(self, values: Optional[Iterable[Any]] = None) -> None:
        super().__init__()
        for v in values or []:
            self.append(v)

    def append(self, value: Any) -> "ParameterList":
        p = value if isinstance(value, Parameter) else Parameter(value)
        self.register_parameter(str(len(self._parameters)), p)
        return self

    def __getitem__(self, idx: int) -> Parameter:
        return list(self._parameters.values())[idx]

    def __len__(self) -> int:
        return len(self._parameters)

    def __iter__(self) -> Iterator[Parameter]:
        return iter(self._parameters.values())


class ParameterDict(Module):
    def __init__(self, values: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        for k, v in (values or {}).items():
            self[k] = v

    def __setitem__(self, key: str, value: Any) -> None:
        self.register_parameter(key, value if isinstance(value, Parameter) else Parameter(value))

    def __getitem__(self, key: str) -> Parameter:
        return self._parameters[key]

    def __contains__(self, key: str) -> bool:
        return key in self._parameters

    def __len__(self) -> int:
        return len(self._parameters)

    def __iter__(self) -> Iterator[str]:
        return iter(self._parameters)

    def keys(self) -> Iterable[str]:
        return self._parameters.keys()

    def items(self) -> Iterable[tuple[str, Parameter]]:
        return self._parameters.items()

    def values(self) -> Iterable[Parameter]:
        return self._parameters.values()
