"""Parity & benchmark tests for fused Metal kernels and ConvRot Hadamard quantization."""

from __future__ import annotations

import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from kandinsky_s2v_mlx.kernels.metal_ops import (
    apply_split_gate_sum,
    apply_split_scale_shift_norm,
    fused_qknorm_rope,
)
from kandinsky_s2v_mlx.models.quant import ConvRotQuantizedLinear


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_fused_split_adaln_and_gate_parity(dtype: mx.Dtype):
    mx.random.seed(0)
    n, d, split = 513, 1792, 97
    x = mx.random.normal((n, d)).astype(dtype)
    out = mx.random.normal((n, d)).astype(dtype)
    scale = mx.random.normal((2, d)).astype(mx.float32)
    shift = mx.random.normal((2, d)).astype(mx.float32)
    gate = mx.random.normal((2, d)).astype(mx.float32)

    y_metal = apply_split_scale_shift_norm(x, scale, shift, split, use_metal=True)
    y_ref = apply_split_scale_shift_norm(x, scale, shift, split, use_metal=False)
    g_metal = apply_split_gate_sum(x, out, gate, split, use_metal=True)
    g_ref = apply_split_gate_sum(x, out, gate, split, use_metal=False)
    mx.eval(y_metal, y_ref, g_metal, g_ref)

    tol = 1e-5 if dtype == mx.float32 else 1e-3
    assert _rel_l2(np.array(y_metal), np.array(y_ref)) < tol
    assert _rel_l2(np.array(g_metal), np.array(g_ref)) < tol


@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("dtype", [mx.float32, mx.float16])
def test_fused_qknorm_rope_parity(head_dim: int, dtype: mx.Dtype):
    mx.random.seed(1)
    s, h = 257, 8
    x = mx.random.normal((s, h, head_dim)).astype(dtype)
    w = mx.random.normal((head_dim,)).astype(mx.float32)
    angles = mx.random.normal((s, 1, head_dim // 2)).astype(mx.float32)
    cos, sin = mx.cos(angles), mx.sin(angles)

    y_metal = fused_qknorm_rope(x, w, cos, sin, use_metal=True)
    y_ref = fused_qknorm_rope(x, w, cos, sin, use_metal=False)
    mx.eval(y_metal, y_ref)

    tol = 1e-5 if dtype == mx.float32 else 1e-3
    assert _rel_l2(np.array(y_metal), np.array(y_ref)) < tol


def test_convrot_hadamard_beats_naive_4bit_on_outliers():
    """Verify ConvRot H_256 pre-rotation cuts 4-bit quantization error on outlier-heavy DiT weights."""
    rng = np.random.default_rng(42)
    in_d, out_d = 1024, 512
    w_np = rng.standard_normal((out_d, in_d)).astype(np.float32) * 0.05
    # Inject classic DiT channel outliers (20x spike on 4 channels)
    w_np[:, [7, 131, 419, 800]] *= 25.0
    x_np = rng.standard_normal((64, in_d)).astype(np.float32)

    lin = nn.Linear(in_d, out_d, bias=False)
    lin.weight = mx.array(w_np).astype(mx.float16)

    q_naive = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    q_convrot = ConvRotQuantizedLinear.from_linear(lin, group_size=64, bits=4, rot_block_size=256)

    x = mx.array(x_np).astype(mx.float16)
    y_ref = lin(x)
    y_naive = q_naive(x)
    y_rot = q_convrot(x)
    mx.eval(y_ref, y_naive, y_rot)

    err_naive = _rel_l2(np.array(y_naive), np.array(y_ref))
    err_rot = _rel_l2(np.array(y_rot), np.array(y_ref))
    assert err_rot < err_naive * 0.75, f"Expected ConvRot ({err_rot:.4f}) << naive 4-bit ({err_naive:.4f})"


if __name__ == "__main__":
    n, d, split = 55104, 1792, 5952
    x = mx.random.normal((n, d)).astype(mx.float16)
    out = mx.random.normal((n, d)).astype(mx.float16)
    scale = mx.random.normal((2, d)).astype(mx.float32)
    shift = mx.random.normal((2, d)).astype(mx.float32)
    gate = mx.random.normal((2, d)).astype(mx.float32)
    mx.eval(x, out, scale, shift, gate)

    for label, fn in [
        ("split_adaln (compiled)", lambda: apply_split_scale_shift_norm(x, scale, shift, split, use_metal=False)),
        ("split_adaln (METAL)   ", lambda: apply_split_scale_shift_norm(x, scale, shift, split, use_metal=True)),
        ("split_gate  (compiled)", lambda: apply_split_gate_sum(x, out, gate, split, use_metal=False)),
        ("split_gate  (METAL)   ", lambda: apply_split_gate_sum(x, out, gate, split, use_metal=True)),
    ]:
        mx.eval(fn())
        t0 = time.perf_counter()
        for _ in range(10):
            mx.eval(fn())
        dt = (time.perf_counter() - t0) / 10
        print(f"  {label}: {dt*1000:6.2f} ms  (x96/step = {dt*96*1000:6.1f} ms)")

    q = mx.random.normal((n, 28, 64)).astype(mx.float16)
    w = mx.random.normal((64,)).astype(mx.float32)
    ang = mx.random.normal((n, 1, 32)).astype(mx.float32)
    cos, sin = mx.cos(ang), mx.sin(ang)
    mx.eval(q, w, cos, sin)
    for label, fn in [
        ("qknorm+rope (compiled)", lambda: fused_qknorm_rope(q, w, cos, sin, use_metal=False)),
        ("qknorm+rope (METAL)   ", lambda: fused_qknorm_rope(q, w, cos, sin, use_metal=True)),
    ]:
        mx.eval(fn())
        t0 = time.perf_counter()
        for _ in range(10):
            mx.eval(fn())
        dt = (time.perf_counter() - t0) / 10
        print(f"  {label}: {dt*1000:6.2f} ms  (x64/step = {dt*64*1000:6.1f} ms)")
