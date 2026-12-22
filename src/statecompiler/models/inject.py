"""Post-RoPE K/V capture and injection at d1's global attention layers.

Keep the context active through backward when using gradient checkpointing.
The model's normal forward, projections, QK-Norm, RoPE, and output gate run
unchanged. A layer-local update shim intercepts its post-RoPE cache call.
"""

import inspect
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F


class GlobalMemory(nn.Module):
    """Trainable memory tables in [slots, KV heads, head dimension] order."""

    def __init__(self, tables: dict[int, tuple[torch.Tensor, torch.Tensor]]):
        super().__init__()
        if not tables:
            raise ValueError("At least one global layer needs memory")
        self.keys = nn.ParameterDict()
        self.values = nn.ParameterDict()
        slots = set()
        for index, (key, value) in sorted(tables.items()):
            if key.ndim != 3 or key.shape != value.shape or key.shape[0] < 1:
                raise ValueError(
                    "Memory K and V must have equal nonempty [slots, heads, dim] shapes"
                )
            if (
                key.device != value.device
                or key.dtype != value.dtype
                or not key.is_floating_point()
            ):
                raise ValueError(
                    "Memory K and V must share a floating dtype and device"
                )
            slots.add(key.shape[0])
            self.keys[str(index)] = nn.Parameter(key.detach().clone())
            self.values[str(index)] = nn.Parameter(value.detach().clone())
        if len(slots) != 1:
            raise ValueError("All memory layers must have the same slot count")
        self.slots = slots.pop()
        # RoPE position where the question starts. Trained slots carry no real
        # position, so the question follows them; captured K/V keeps its source
        # positions, so the question must start after the source length.
        self.position_offset = self.slots

    @property
    def layer_indices(self) -> set[int]:
        return {int(key) for key in self.keys}

    def table(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.keys[str(index)], self.values[str(index)]

    @property
    def memory_bytes(self) -> int:
        return sum(
            parameter.numel() * parameter.element_size()
            for parameter in self.parameters()
        )


def global_layers(backbone) -> dict:
    kinds = backbone.config.layer_types
    if len(kinds) != len(backbone.layers):
        raise ValueError("The backbone layer list differs from its config")
    layers = {
        i: backbone.layers[i].self_attn
        for i, kind in enumerate(kinds)
        if kind == "full_attention"
    }
    if len(layers) != 6:
        raise ValueError(f"Expected six LFM3 global layers; observed {len(layers)}")
    for module in layers.values():
        if (
            module.sliding_window is not None
            or module.config._attn_implementation not in ("d1", "sdpa")
        ):
            raise ValueError("Memory injection supports global d1 or SDPA attention")
        if "past_key_values" not in inspect.signature(module.forward).parameters:
            raise ValueError(
                "The attention cache interface changed; run the source probe"
            )
    return layers


def memory_attention(q, k, v, mask, slots: int, scale: float, chunk_size: int = 256):
    """Attend to memory plus the original question-isolation mask in chunks."""
    if k.shape[-2] != q.shape[-2] + slots or k.shape != v.shape:
        raise ValueError("K/V length must equal memory slots plus current query length")
    if q.shape[1] % k.shape[1]:
        raise ValueError("Query heads must be divisible by KV heads")
    groups = q.shape[1] // k.shape[1]
    # Repeating KV heads avoids backend-specific enable_gqa restrictions on MPS.
    k = k.repeat_interleave(groups, dim=1)
    v = v.repeat_interleave(groups, dim=1)
    outputs = []
    for start in range(0, q.shape[-2], chunk_size):
        width = min(chunk_size, q.shape[-2] - start)
        original = mask.rows(start, width, q.device)
        prefix = torch.ones(
            (*original.shape[:-1], slots), dtype=torch.bool, device=q.device
        )
        allowed = torch.cat((prefix, original), dim=-1)
        outputs.append(
            F.scaled_dot_product_attention(
                q[:, :, start : start + width],
                k,
                v,
                attn_mask=allowed,
                dropout_p=0.0,
                scale=scale,
            )
        )
    return torch.cat(outputs, dim=-2)


def extended_mask(base, slots: int):
    """Stay an instance of Liquid's loaded Sees class for its attention dispatch."""

    class MemorySees(type(base)):
        def __init__(self):
            # Do not build Sees' flash plan: the extra prefix uses chunked SDPA.
            self.original = base

        def attend(self, q, k, v, scale, window=None):
            if window is not None:
                raise ValueError("A memory mask reached a sliding-window layer")
            return memory_attention(q, k, v, self.original, slots, scale)

    return MemorySees()


class _KVUpdate:
    def __init__(self, index, memory, captures, capture_length):
        self.index = index
        self.memory = memory
        self.captures = captures
        self.capture_length = capture_length
        self.called = False

    def update(self, key, value, layer_idx, **kwargs):
        if layer_idx != self.index or self.called:
            raise RuntimeError("Unexpected global K/V update path")
        self.called = True
        if self.captures is not None:
            if key.shape[0] != 1 or not 0 < self.capture_length <= key.shape[-2]:
                raise ValueError("Capture needs one row and a valid prefix length")
            if self.index in self.captures:
                raise RuntimeError("Capture must cover exactly one forward")
            self.captures[self.index] = (
                key[0, :, : self.capture_length].transpose(0, 1).detach().clone(),
                value[0, :, : self.capture_length].transpose(0, 1).detach().clone(),
            )
        if self.memory is None:
            return key, value
        mk, mv = self.memory.table(self.index)
        if mk.shape[1:] != (key.shape[1], key.shape[-1]):
            raise ValueError("Memory head geometry differs from the model")
        if mk.device != key.device:
            raise ValueError("Move memory to the model device before injecting")
        # Keep fp32 optimizer parameters while respecting the reader's dtype.
        # These casts preserve gradients back to the master memory tensors.
        mk = mk.to(dtype=key.dtype)
        mv = mv.to(dtype=value.dtype)
        mk = mk.transpose(0, 1).unsqueeze(0).expand(key.shape[0], -1, -1, -1)
        mv = mv.transpose(0, 1).unsqueeze(0).expand(value.shape[0], -1, -1, -1)
        return torch.cat((mk, key), dim=-2), torch.cat((mv, value), dim=-2)


@contextmanager
def global_kv(
    backbone, *, memory: GlobalMemory | None = None, capture_length: int | None = None
):
    """Patch global attention for capture or injection and disable normal caching.

    Injection starts current sequence positions at p. Existing explicit positions
    are offset by p. Captured tables preserve their original RoPE coordinates.
    Capturing requires a single forward with one unpadded row. No generation or
    cache continuation is supported. Enter after constructing the d1 engine.
    """
    layers = global_layers(backbone)
    if memory is None and capture_length is None:
        raise ValueError("Supply memory or a capture length")
    if capture_length is not None and (capture_length < 1 or memory is not None):
        raise ValueError("Capture and injection are separate operations")
    if memory is not None and not memory.layer_indices <= layers.keys():
        raise ValueError("Memory names a layer outside the global attention set")
    if getattr(backbone, "_statecompiler_kv_active", False):
        raise RuntimeError(
            "Overlapping memory contexts on one backbone are unsupported"
        )
    captures = {} if capture_length is not None else None
    offset = 0 if memory is None else memory.slots
    position_shift = 0 if memory is None else memory.position_offset

    def positions(module, args, kwargs):
        bound = inspect.signature(module.forward).bind_partial(*args, **kwargs)
        values = bound.arguments
        if values.get("past_key_values") is not None:
            raise ValueError("StateCompiler requires use_cache=False and no past cache")
        values["use_cache"] = False
        if offset:
            current = values.get("position_ids")
            if current is None:
                x = values.get("input_ids")
                if x is None:
                    x = values.get("inputs_embeds")
                current = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
            values["position_ids"] = current + position_shift
        return bound.args, bound.kwargs

    def wrap(original, index):
        signature = inspect.signature(original)

        @wraps(original)
        def forward(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            if bound.arguments.get("past_key_values") is not None:
                raise ValueError(
                    "A real cache reached a memory-patched attention layer"
                )
            own_memory = (
                memory if memory is not None and index in memory.layer_indices else None
            )
            mask = bound.arguments["attention_mask"]
            if own_memory is not None:
                if not callable(getattr(mask, "rows", None)) or not callable(
                    getattr(mask, "attend", None)
                ):
                    implementation = original.__self__.config._attn_implementation
                    if implementation == "d1":
                        raise ValueError("Expected Liquid d1 attention mask with rows and attend")
                    hidden = bound.arguments["hidden_states"]
                    length = hidden.shape[1]
                    if mask is None:
                        mask = torch.ones(
                            (length, length), dtype=torch.bool, device=hidden.device
                        ).tril()[None, None]
                    if not isinstance(mask, torch.Tensor) or mask.ndim != 4:
                        raise ValueError("Expected a four-dimensional SDPA mask")
                    prefix = (
                        torch.ones(
                            (*mask.shape[:-1], offset),
                            dtype=torch.bool,
                            device=mask.device,
                        )
                        if mask.dtype == torch.bool
                        else torch.zeros(
                            (*mask.shape[:-1], offset),
                            dtype=mask.dtype,
                            device=mask.device,
                        )
                    )
                    bound.arguments["attention_mask"] = torch.cat(
                        (prefix, mask), dim=-1
                    )
                else:
                    bound.arguments["attention_mask"] = extended_mask(mask, offset)
            update = _KVUpdate(index, own_memory, captures, capture_length)
            bound.arguments["past_key_values"] = update
            result = original(*bound.args, **bound.kwargs)
            if not update.called:
                raise RuntimeError(
                    "Attention did not expose post-RoPE K/V through update"
                )
            return result

        return forward

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(backbone, "_statecompiler_kv_active", True, create=True)
        )
        handle = backbone.register_forward_pre_hook(positions, with_kwargs=True)
        stack.callback(handle.remove)
        for index, module in layers.items():
            if captures is not None or index in memory.layer_indices:
                stack.enter_context(
                    patch.object(module, "forward", wrap(module.forward, index))
                )
        yield captures
