"""Mixed-precision INT8 & Hadamard ConvRot INT4 quantization for Pro 21B (and Qwen Thinker).

Inspired by Kandinsky-ImageSR-2.0-MLX:
DiT activations and weights exhibit sharp channel outliers that degrade naive 4-bit
affine quantization. Applying an orthogonal block-wise Walsh-Hadamard rotation H_256
(H^T H = I) to both activations and weight rows before group-64 4-bit quantization
flattens outliers while preserving the exact linear map:

    x @ W^T = (x @ H_blk) @ (W @ H_blk)^T

Every S2V Lite (1792, 7168) and Pro (4096, 16384) transformer linear dimension is an
exact multiple of 256.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
import numpy as np

_H_CACHE: dict[tuple[int, mx.Dtype], mx.array] = {}


def hadamard_matrix(n: int, dtype: mx.Dtype = mx.float16) -> mx.array:
    """Normalized orthogonal Sylvester Walsh-Hadamard matrix H_n (H^T H = I)."""
    key = (n, dtype)
    if key not in _H_CACHE:
        if n < 1 or (n & (n - 1)) != 0:
            raise ValueError(f"Hadamard size must be a power of 2, got {n}")
        h = np.array([[1.0]], dtype=np.float32)
        while h.shape[0] < n:
            h = np.block([[h, h], [h, -h]])
        h /= math.sqrt(n)
        arr = mx.array(h).astype(dtype)
        mx.eval(arr)
        _H_CACHE[key] = arr
    return _H_CACHE[key]


def _fwht_block_rotate(x: mx.array, block_size: int = 256) -> mx.array:
    """Apply block-wise orthogonal Hadamard rotation along last dimension."""
    orig_shape = x.shape
    d = orig_shape[-1]
    h = hadamard_matrix(block_size, dtype=x.dtype)
    xr = x.reshape(-1, d // block_size, block_size)
    return (xr @ h).reshape(orig_shape)


class ConvRotQuantizedLinear(nn.Module):
    """4-bit / 8-bit QuantizedLinear with online orthogonal Hadamard pre-rotation."""

    def __init__(
        self,
        weight: mx.array,
        scales: mx.array,
        biases: mx.array,
        bias: mx.array | None = None,
        *,
        group_size: int = 64,
        bits: int = 4,
        rot_block_size: int = 256,
    ):
        super().__init__()
        self.weight = weight
        self.scales = scales
        self.biases = biases
        if bias is not None:
            self.bias = bias
        self.group_size = group_size
        self.bits = bits
        self.rot_block_size = rot_block_size

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        group_size: int = 64,
        bits: int = 4,
        rot_block_size: int = 256,
    ) -> ConvRotQuantizedLinear:
        w = linear.weight  # (out_dims, in_dims)
        dtype = w.dtype
        # Rotate weight rows in fp32 for maximum precision before quantization
        h32 = hadamard_matrix(rot_block_size, dtype=mx.float32)
        out_d, in_d = w.shape
        w_rot = (w.astype(mx.float32).reshape(out_d, in_d // rot_block_size, rot_block_size) @ h32).reshape(
            out_d, in_d
        ).astype(dtype)
        wq, scales, biases = mx.quantize(w_rot, group_size=group_size, bits=bits)
        return cls(
            wq,
            scales,
            biases,
            bias=linear.get("bias", None),
            group_size=group_size,
            bits=bits,
            rot_block_size=rot_block_size,
        )

    def __call__(self, x: mx.array) -> mx.array:
        x_rot = _fwht_block_rotate(x, self.rot_block_size)
        out = mx.quantized_matmul(
            x_rot,
            self.weight,
            scales=self.scales,
            biases=self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )
        return out + self.bias if "bias" in self else out


def quantize_dit_convrot(
    model: nn.Module,
    *,
    bits: int = 4,
    group_size: int = 64,
    rot_block_size: int = 256,
) -> nn.Module:
    """Replace transformer-block Linear layers with ConvRotQuantizedLinear.

    Keeps time_embeddings, modulation, visual_embeddings, top-level out_layer,
    and all norms at full precision.
    """
    from mlx.utils import tree_map_with_path

    def _replace(path: str, module):
        if not isinstance(module, nn.Linear):
            return module
        if "blocks." not in path or "modulation" in path:
            return module
        in_d = module.weight.shape[1]
        if in_d % rot_block_size == 0 and in_d % group_size == 0:
            return ConvRotQuantizedLinear.from_linear(
                module, group_size=group_size, bits=bits, rot_block_size=rot_block_size
            )
        return nn.QuantizedLinear.from_linear(module, group_size=group_size, bits=bits)

    # Walk modules and replace eligible Linear attributes in place
    def _walk(mod: nn.Module, prefix: str = ""):
        for k, v in list(mod.items()):
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, nn.Linear):
                mod[k] = _replace(full, v)
            elif isinstance(v, nn.Module):
                _walk(v, full)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, nn.Module):
                        _walk(item, f"{full}.{idx}")

    _ = tree_map_with_path  # unused import guard
    _walk(model)
    return model


def prepare_quantized_dit_for_load(
    model: nn.Module,
    raw_weights: dict[str, mx.array],
    *,
    bits: int,
    group_size: int = 64,
    convrot: bool = False,
    rot_block_size: int = 256,
    dtype: mx.Dtype = mx.float16,
) -> nn.Module:
    """Replace Linear modules whose quantized weights exist in ``raw_weights`` prior to ``load_weights``."""

    def _walk(mod: nn.Module, prefix: str = ""):
        for k, v in list(mod.items()):
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, nn.Linear) and f"{full}.scales" in raw_weights:
                out_d, in_d = v.weight.shape
                has_bias = f"{full}.bias" in raw_weights
                if convrot and in_d % rot_block_size == 0 and in_d % group_size == 0:
                    mod[k] = ConvRotQuantizedLinear(
                        raw_weights[f"{full}.weight"],
                        raw_weights[f"{full}.scales"].astype(dtype),
                        raw_weights[f"{full}.biases"].astype(dtype),
                        bias=raw_weights[f"{full}.bias"].astype(dtype) if has_bias else None,
                        group_size=group_size,
                        bits=bits,
                        rot_block_size=rot_block_size,
                    )
                else:
                    mod[k] = nn.QuantizedLinear(
                        in_d,
                        out_d,
                        bias=has_bias,
                        group_size=group_size,
                        bits=bits,
                    )
            elif isinstance(v, nn.Module):
                _walk(v, full)
            elif isinstance(v, list):
                for idx, item in enumerate(v):
                    if isinstance(item, nn.Module):
                        _walk(item, f"{full}.{idx}")

    _walk(model)
    return model


def save_quantized_dit(
    model: nn.Module,
    out_path: str,
    *,
    bits: int,
    group_size: int = 64,
    convrot: bool = False,
    rot_block_size: int = 256,
) -> None:
    """Export quantized MLX DiT weights + quantization metadata to a single safetensors file."""
    from mlx.utils import tree_flatten

    flat = dict(tree_flatten(model.parameters()))
    mx.eval(*flat.values())
    meta = {
        "format": "mlx_quantized",
        "quant_bits": str(bits),
        "group_size": str(group_size),
        "convrot": "true" if convrot else "false",
        "rot_block_size": str(rot_block_size),
    }
    mx.save_safetensors(str(out_path), flat, metadata=meta)


def stream_quantize_dit_safetensors(
    src_path: str,
    out_path: str,
    *,
    bits: int = 4,
    group_size: int = 64,
    convrot: bool = True,
    rot_block_size: int = 256,
    dtype: mx.Dtype = mx.bfloat16,
    fp32_key_parts: tuple[str, ...] = ("time_embeddings", "norm"),
) -> None:
    """Stream-quantize a large DiT checkpoint (e.g. 42 GB Pro 21B) tensor-by-tensor.

    Uses MLX's lazy mmap-backed ``mx.load`` so only ONE weight matrix is materialized
    at full precision at a time, keeping peak conversion RAM close to the quantized
    output size (~12-14 GiB for Pro 21B 4-bit instead of ~55 GiB).
    """
    raw = mx.load(str(src_path))
    keys = list(raw.keys())
    out: dict[str, mx.array] = {}
    h32 = hadamard_matrix(rot_block_size, dtype=mx.float32) if convrot else None
    prev_limit = mx.set_cache_limit(1024**3)
    try:
        for idx, k in enumerate(keys):
            v = raw.pop(k)
            is_fp32_key = any(p in k for p in fp32_key_parts)
            quantizable = (
                k.endswith(".weight")
                and v.ndim == 2
                and "blocks." in k
                and "modulation" not in k
                and not is_fp32_key
            )
            if quantizable:
                out_d, in_d = int(v.shape[0]), int(v.shape[1])
                if convrot and h32 is not None and in_d % rot_block_size == 0 and in_d % group_size == 0:
                    w_rot = (
                        v.astype(mx.float32).reshape(out_d, in_d // rot_block_size, rot_block_size) @ h32
                    ).reshape(out_d, in_d).astype(dtype)
                    wq, scales, biases = mx.quantize(w_rot, group_size=group_size, bits=bits)
                else:
                    wq, scales, biases = mx.quantize(v.astype(dtype), group_size=group_size, bits=bits)
                mx.eval(wq, scales, biases)
                prefix = k[: -len(".weight")]
                out[k] = wq
                out[f"{prefix}.scales"] = scales
                out[f"{prefix}.biases"] = biases
            else:
                target = mx.float32 if is_fp32_key else dtype
                t = v.astype(target) if v.dtype != target else v
                mx.eval(t)
                out[k] = t
            del v
            if (idx + 1) % 32 == 0:
                mx.clear_cache()

        meta = {
            "format": "mlx_quantized",
            "quant_bits": str(bits),
            "group_size": str(group_size),
            "convrot": "true" if convrot else "false",
            "rot_block_size": str(rot_block_size),
        }
        mx.save_safetensors(str(out_path), out, metadata=meta)
    finally:
        mx.set_cache_limit(prev_limit)
        mx.clear_cache()

