"""Fused AdaLN, gate-residual, and QK-Norm+3D-RoPE kernels (Apple Silicon Metal + MLX).

Eliminates upstream's 192 massive (55104, D) fp32 index_select materializations per step
and fuses multi-pass elementwise + norm ops into single-pass Metal kernels.
"""

from __future__ import annotations

import mlx.core as mx

_LN_EPS = 1e-5
_RMS_EPS_FP32 = 1.1920929e-7  # torch.finfo(torch.float32).eps

_METAL_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;
"""

# 1. Single-pass Split-Segment LayerNorm + AdaLN scale/shift (fp32 math -> fp16/bf16 out)
_SPLIT_ADALN_KERNEL_CACHE: dict[str, object] = {}


def _get_split_adaln_kernel(dtype_str: str):
    if dtype_str not in _SPLIT_ADALN_KERNEL_CACHE:
        metal_t = "half" if dtype_str == "float16" else ("bfloat" if dtype_str == "bfloat16" else "float")
        source = f"""
        uint N = meta[0];
        uint D = meta[1];
        uint SPLIT = meta[2];
        constexpr uint TGS = 256;

        uint row = threadgroup_position_in_grid.x;
        uint tid = thread_index_in_threadgroup;
        uint sg  = simdgroup_index_in_threadgroup;
        uint lane = thread_index_in_simdgroup;
        if (row >= N) return;

        const device {metal_t}* x_row = X + (size_t)row * D;
        device {metal_t}* y_row = Y + (size_t)row * D;

        // Pass 1: sum & sum_sq in fp32
        float sum = 0.0f;
        float sum_sq = 0.0f;
        for (uint c = tid; c < D; c += TGS) {{
            float v = float(x_row[c]);
            sum += v;
            sum_sq += v * v;
        }}
        sum = simd_sum(sum);
        sum_sq = simd_sum(sum_sq);

        threadgroup float sg_sum[8];
        threadgroup float sg_sq[8];
        if (lane == 0) {{
            sg_sum[sg] = sum;
            sg_sq[sg] = sum_sq;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mean = 0.0f;
        float rstd = 0.0f;
        if (sg == 0) {{
            float s = (lane < 8) ? sg_sum[lane] : 0.0f;
            float q = (lane < 8) ? sg_sq[lane] : 0.0f;
            s = simd_sum(s);
            q = simd_sum(q);
            if (lane == 0) {{
                mean = s / float(D);
                float var = max(q / float(D) - mean * mean, 0.0f);
                sg_sum[0] = mean;
                sg_sq[0] = rsqrt(var + 1e-5f);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mean = sg_sum[0];
        rstd = sg_sq[0];

        // Pass 2: normalize + AdaLN modulation using row 0 (clean) or row 1 (visual)
        uint seg = (row >= SPLIT) ? 1u : 0u;
        const device float* sc = SCALE + seg * D;
        const device float* sh = SHIFT + seg * D;
        for (uint c = tid; c < D; c += TGS) {{
            float xn = (float(x_row[c]) - mean) * rstd;
            float out = xn * (sc[c] + 1.0f) + sh[c];
            y_row[c] = {metal_t}(out);
        }}
        """
        _SPLIT_ADALN_KERNEL_CACHE[dtype_str] = mx.fast.metal_kernel(
            name=f"s2v_split_adaln_{dtype_str}",
            input_names=["X", "SCALE", "SHIFT", "meta"],
            output_names=["Y"],
            header=_METAL_HEADER,
            source=source,
        )
    return _SPLIT_ADALN_KERNEL_CACHE[dtype_str]


# 2. Single-pass Split-Segment Gated Residual Addition: Y = X + gate[row >= split] * OUT
_SPLIT_GATE_KERNEL_CACHE: dict[str, object] = {}


def _get_split_gate_kernel(dtype_str: str):
    if dtype_str not in _SPLIT_GATE_KERNEL_CACHE:
        metal_t = "half" if dtype_str == "float16" else ("bfloat" if dtype_str == "bfloat16" else "float")
        source = f"""
        uint N = meta[0];
        uint D = meta[1];
        uint SPLIT = meta[2];
        uint idx = thread_position_in_grid.x;
        uint total = N * D;
        if (idx >= total) return;
        uint row = idx / D;
        uint col = idx % D;
        uint seg = (row >= SPLIT) ? 1u : 0u;
        float g = GATE[seg * D + col];
        float res = float(X[idx]) + g * float(OUT[idx]);
        Y[idx] = {metal_t}(res);
        """
        _SPLIT_GATE_KERNEL_CACHE[dtype_str] = mx.fast.metal_kernel(
            name=f"s2v_split_gate_{dtype_str}",
            input_names=["X", "OUT", "GATE", "meta"],
            output_names=["Y"],
            header=_METAL_HEADER,
            source=source,
        )
    return _SPLIT_GATE_KERNEL_CACHE[dtype_str]


# 3. Single-pass Fused RMSNorm + Interleaved 3D RoPE on (S, H, D)
_QKNORM_ROPE_KERNEL_CACHE: dict[tuple[str, int], object] = {}


def _get_qknorm_rope_kernel(dtype_str: str, head_dim: int):
    key = (dtype_str, head_dim)
    if key not in _QKNORM_ROPE_KERNEL_CACHE:
        metal_t = "half" if dtype_str == "float16" else ("bfloat" if dtype_str == "bfloat16" else "float")
        half_d = head_dim // 2
        # One SIMD group (32 threads) processes ONE (token, head) vector!
        # Each lane handles D/32 pairs (1 pair for D=64, 2 pairs for D=128).
        pairs_per_lane = half_d // 32
        source = f"""
        uint S = meta[0];
        uint H = meta[1];
        constexpr uint D = {head_dim};
        constexpr uint HALF_D = {half_d};
        constexpr uint PPL = {pairs_per_lane};

        uint token_head = threadgroup_position_in_grid.x;
        uint lane = thread_index_in_simdgroup;
        if (token_head >= S * H) return;

        uint tok = token_head / H;
        const device {metal_t}* x_ptr = X + (size_t)token_head * D;
        device {metal_t}* y_ptr = Y + (size_t)token_head * D;
        const device float* cos_ptr = COS + (size_t)tok * HALF_D;
        const device float* sin_ptr = SIN + (size_t)tok * HALF_D;

        float v0[PPL];
        float v1[PPL];
        float sq = 0.0f;
        #pragma clang loop unroll(full)
        for (uint p = 0; p < PPL; ++p) {{
            uint pair = lane + p * 32u;
            float a = float(x_ptr[pair * 2u]);
            float b = float(x_ptr[pair * 2u + 1u]);
            v0[p] = a;
            v1[p] = b;
            sq += a * a + b * b;
        }}
        float mean_sq = simd_sum(sq) / float(D);
        float rstd = rsqrt(mean_sq + 1.1920929e-7f);

        #pragma clang loop unroll(full)
        for (uint p = 0; p < PPL; ++p) {{
            uint pair = lane + p * 32u;
            float a = v0[p] * rstd * W[pair * 2u];
            float b = v1[p] * rstd * W[pair * 2u + 1u];
            float c = cos_ptr[pair];
            float s = sin_ptr[pair];
            y_ptr[pair * 2u]      = {metal_t}(a * c - b * s);
            y_ptr[pair * 2u + 1u] = {metal_t}(a * s + b * c);
        }}
        """
        _QKNORM_ROPE_KERNEL_CACHE[key] = mx.fast.metal_kernel(
            name=f"s2v_qknorm_rope_{dtype_str}_d{head_dim}",
            input_names=["X", "W", "COS", "SIN", "meta"],
            output_names=["Y"],
            header=_METAL_HEADER,
            source=source,
        )
    return _QKNORM_ROPE_KERNEL_CACHE[key]


def _dtype_str(dt: mx.Dtype) -> str | None:
    if dt == mx.float16:
        return "float16"
    if dt == mx.bfloat16:
        return "bfloat16"
    if dt == mx.float32:
        return "float32"
    return None


def apply_scale_shift_norm_single(
    x: mx.array,
    scale: mx.array,
    shift: mx.array,
    eps: float = _LN_EPS,
) -> mx.array:
    orig_dtype = x.dtype
    xn = mx.fast.layer_norm(x.astype(mx.float32), None, None, eps)
    return (xn * (scale.astype(mx.float32) + 1.0) + shift.astype(mx.float32)).astype(orig_dtype)


def apply_gate_sum_single(x: mx.array, out: mx.array, gate: mx.array) -> mx.array:
    orig_dtype = x.dtype
    return (x.astype(mx.float32) + gate.astype(mx.float32) * out.astype(mx.float32)).astype(orig_dtype)


@mx.compile
def _split_adaln_compiled(
    x_clean: mx.array,
    x_vis: mx.array,
    scale_clean: mx.array,
    shift_clean: mx.array,
    scale_vis: mx.array,
    shift_vis: mx.array,
) -> mx.array:
    dtype = x_clean.dtype
    yc = (
        mx.fast.layer_norm(x_clean.astype(mx.float32), None, None, _LN_EPS) * (scale_clean + 1.0)
        + shift_clean
    ).astype(dtype)
    yv = (
        mx.fast.layer_norm(x_vis.astype(mx.float32), None, None, _LN_EPS) * (scale_vis + 1.0)
        + shift_vis
    ).astype(dtype)
    return mx.concatenate([yc, yv], axis=0)


@mx.compile
def _split_gate_sum_compiled(
    x_clean: mx.array,
    x_vis: mx.array,
    out_clean: mx.array,
    out_vis: mx.array,
    gate_clean: mx.array,
    gate_vis: mx.array,
) -> mx.array:
    dtype = x_clean.dtype
    yc = (x_clean.astype(mx.float32) + gate_clean * out_clean.astype(mx.float32)).astype(dtype)
    yv = (x_vis.astype(mx.float32) + gate_vis * out_vis.astype(mx.float32)).astype(dtype)
    return mx.concatenate([yc, yv], axis=0)


def apply_split_scale_shift_norm(
    x: mx.array,
    scale: mx.array,
    shift: mx.array,
    split_idx: int,
    *,
    use_metal: bool = True,
) -> mx.array:
    """Contiguous 2-segment AdaLN avoiding upstream's 192 massive index_select gathers."""
    ds = _dtype_str(x.dtype)
    if use_metal and ds is not None and x.ndim == 2:
        n, d = x.shape
        kernel = _get_split_adaln_kernel(ds)
        meta = mx.array([n, d, split_idx], dtype=mx.uint32)
        (out,) = kernel(
            inputs=[x, scale.astype(mx.float32), shift.astype(mx.float32), meta],
            grid=(n * 256, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, d)],
            output_dtypes=[x.dtype],
        )
        return out
    return _split_adaln_compiled(
        x[:split_idx],
        x[split_idx:],
        scale[0].astype(mx.float32),
        shift[0].astype(mx.float32),
        scale[1].astype(mx.float32),
        shift[1].astype(mx.float32),
    )


def apply_split_gate_sum(
    x: mx.array,
    out: mx.array,
    gate: mx.array,
    split_idx: int,
    *,
    use_metal: bool = True,
) -> mx.array:
    """Contiguous 2-segment gated residual addition."""
    ds = _dtype_str(x.dtype)
    if use_metal and ds is not None and x.ndim == 2 and x.dtype == out.dtype:
        n, d = x.shape
        total = n * d
        kernel = _get_split_gate_kernel(ds)
        meta = mx.array([n, d, split_idx], dtype=mx.uint32)
        (y,) = kernel(
            inputs=[x, out, gate.astype(mx.float32), meta],
            grid=(total, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, d)],
            output_dtypes=[x.dtype],
        )
        return y
    return _split_gate_sum_compiled(
        x[:split_idx],
        x[split_idx:],
        out[:split_idx],
        out[split_idx:],
        gate[0].astype(mx.float32),
        gate[1].astype(mx.float32),
    )


@mx.compile
def apply_rotary_pair(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    orig_dtype = x.dtype
    x32 = x.astype(mx.float32)
    x_even = x32[..., 0::2]
    x_odd = x32[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    out = mx.stack([out_even, out_odd], axis=-1).reshape(x.shape)
    return out.astype(orig_dtype)


def rms_norm_fp32(x: mx.array, weight: mx.array) -> mx.array:
    orig_dtype = x.dtype
    return mx.fast.rms_norm(x.astype(mx.float32), weight.astype(mx.float32), _RMS_EPS_FP32).astype(orig_dtype)


def fused_qknorm_rope(
    x: mx.array,
    weight: mx.array,
    cos: mx.array,
    sin: mx.array,
    *,
    use_metal: bool = True,
) -> mx.array:
    """Single-pass fp32 RMSNorm + interleaved 3D RoPE on ``(S, H, D)``."""
    ds = _dtype_str(x.dtype)
    if use_metal and ds is not None and x.ndim == 3 and x.shape[2] in (64, 128):
        s, h, d = x.shape
        kernel = _get_qknorm_rope_kernel(ds, d)
        meta = mx.array([s, h], dtype=mx.uint32)
        (out,) = kernel(
            inputs=[
                x,
                weight.astype(mx.float32),
                cos.reshape(s, d // 2).astype(mx.float32),
                sin.reshape(s, d // 2).astype(mx.float32),
                meta,
            ],
            grid=(s * h * 32, 1, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(s, h, d)],
            output_dtypes=[x.dtype],
        )
        return out
    return apply_rotary_pair(rms_norm_fp32(x, weight), cos, sin)
