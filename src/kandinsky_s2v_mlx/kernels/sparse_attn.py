"""Attention dispatch for Kandinsky S2V MLX:
1. Dense Q-chunked SDPA (exact reference, watchdog-safe across all Apple Silicon Macs).
2. Portable Apple Silicon Metal Block-Sparse FlashAttention (standard Metal 3
   simdgroup_matrix<float, 8, 8> accumulation, BQ=64/BK=64 for D=64, BQ=32/BK=32 for D=128)
   + Reference-Aware S2V-NABLA block selector.
3. Zero-copy frame-aligned audio cross-attention.
"""

from __future__ import annotations

import math
import time

import mlx.core as mx

_BLOCK_SPARSE_FA_HEADER = """
#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

inline float2 mma_f32_h16(half2 a, half2 b, float2 c) {
    simdgroup_matrix<half, 8, 8> A_mat;
    simdgroup_matrix<half, 8, 8> B_mat;
    simdgroup_matrix<float, 8, 8> C_mat;
    simdgroup_matrix<float, 8, 8> D_mat;
    reinterpret_cast<thread half2&>(A_mat.thread_elements()) = a;
    reinterpret_cast<thread half2&>(B_mat.thread_elements()) = b;
    reinterpret_cast<thread float2&>(C_mat.thread_elements()) = c;
    simdgroup_multiply_accumulate(D_mat, A_mat, B_mat, C_mat);
    return reinterpret_cast<thread float2&>(D_mat.thread_elements());
}
"""


def _build_block_sparse_kernel(head_dim: int, bq: int, bk: int, shared_kv: bool):
    """Portable register-resident Apple Silicon Steel-style Block-Sparse FlashAttention.

    Uses standard Metal 3 ``simdgroup_matrix`` (works identically across M1/M2/M3/M4/M5):
    - ``D=64``  (Lite): ``BQ=64, BK=64``, separate K/V SRAM (18.4 KB), 2 barriers/block.
    - ``D=128`` (Pro):  ``BQ=32, BK=32``, shared KV SRAM (9.2 KB), stays well under 32 KB limit.
    - Q, S, P, O remain 100% in registers with fp32 online softmax & fp32 MMA accumulation.
    """
    assert head_dim in (64, 128)
    assert bq in (16, 32, 64) and bk in (32, 64)
    num_sgs = bq // 8
    d_tiles = head_dim // 8
    k_tiles = bk // 8
    nthreads = num_sgs * 32
    ldk = bk + 8
    ldv = head_dim + 8
    kv_smem_elems = max(head_dim * ldk, bk * ldv)
    scale_log2e = f"{(head_dim ** -0.5) * 1.4426950408889634:.9f}f"

    if shared_kv:
        smem_decl = f"threadgroup half KV_smem[{kv_smem_elems}];"
        k_buf, v_buf = "KV_smem", "KV_smem"
        load_k = """
        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {
            uint kr = v_idx / D_VEC4;
            uint dc = (v_idx % D_VEC4) * 4u;
            half4 kv = (full_k_block || (k_base + kr) < N)
                ? *(const device half4*)(K_head + (size_t)(k_base + kr) * D + dc)
                : half4(0.0h);
            KV_smem[(dc + 0u) * LDK + kr] = kv.x;
            KV_smem[(dc + 1u) * LDK + kr] = kv.y;
            KV_smem[(dc + 2u) * LDK + kr] = kv.z;
            KV_smem[(dc + 3u) * LDK + kr] = kv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        load_v = """
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {
            uint kr = v_idx / D_VEC4;
            uint dc = (v_idx % D_VEC4) * 4u;
            half4 vv = (full_k_block || (k_base + kr) < N)
                ? *(const device half4*)(V_head + (size_t)(k_base + kr) * D + dc)
                : half4(0.0h);
            *(threadgroup half4*)(KV_smem + kr * LDV + dc) = vv;
        }
        """
        post_softmax_barrier = "threadgroup_barrier(mem_flags::mem_threadgroup);"
    else:
        smem_decl = "threadgroup half K_smem[D * LDK]; threadgroup half V_smem[BK * LDV];"
        k_buf, v_buf = "K_smem", "V_smem"
        load_k = """
        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {
            uint kr = v_idx / D_VEC4;
            uint dc = (v_idx % D_VEC4) * 4u;
            bool in_b = full_k_block || (k_base + kr) < N;
            size_t off = (size_t)(k_base + kr) * D + dc;
            half4 kv = in_b ? *(const device half4*)(K_head + off) : half4(0.0h);
            half4 vv = in_b ? *(const device half4*)(V_head + off) : half4(0.0h);
            K_smem[(dc + 0u) * LDK + kr] = kv.x;
            K_smem[(dc + 1u) * LDK + kr] = kv.y;
            K_smem[(dc + 2u) * LDK + kr] = kv.z;
            K_smem[(dc + 3u) * LDK + kr] = kv.w;
            *(threadgroup half4*)(V_smem + kr * LDV + dc) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        """
        load_v = ""
        post_softmax_barrier = ""

    source = f"""
    constexpr uint BQ = {bq};
    constexpr uint BK = {bk};
    constexpr uint D = {head_dim};
    constexpr uint D_TILES = {d_tiles};
    constexpr uint K_TILES = {k_tiles};
    constexpr uint NTHREADS = {nthreads};
    constexpr uint LDK = {ldk};
    constexpr uint LDV = {ldv};
    constexpr float SCALE_LOG2E = {scale_log2e};
    constexpr float NEG_INF = -1e38f;

    uint N = meta[0];
    uint H = meta[1];
    uint MAX_KB = meta[2];
    uint NQ_BLOCKS = meta[3];

    uint q_blk = threadgroup_position_in_grid.x;
    uint head  = threadgroup_position_in_grid.y;
    uint tid   = thread_index_in_threadgroup;
    uint sg_id = simdgroup_index_in_threadgroup;
    uint lane  = thread_index_in_simdgroup;

    uint q_base = q_blk * BQ;
    if (q_base >= N || head >= H) return;

    uint count_idx = head * NQ_BLOCKS + q_blk;
    int num_active = block_counts[count_idx];

    uint qid = lane >> 2;
    uint sm  = (qid & 4u) + ((lane >> 1) & 3u);
    uint sn  = ((qid & 2u) << 1) + ((lane & 1u) << 1);
    uint q_row_global = q_base + sg_id * 8u + sm;

    const device half* Q_head = Q + (size_t)head * N * D;
    const device half* K_head = K + (size_t)head * N * D;
    const device half* V_head = V + (size_t)head * N * D;

    half2 Q_reg[D_TILES];
    if (q_row_global < N) {{
        const device half* q_ptr = Q_head + (size_t)q_row_global * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q_reg[dt] = *(const device half2*)(q_ptr + dt * 8u);
    }} else {{
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q_reg[dt] = half2(0.0h);
    }}

    float2 O_reg[D_TILES];
    #pragma clang loop unroll(full)
    for (uint dt = 0; dt < D_TILES; ++dt) O_reg[dt] = float2(0.0f);
    float m_i = NEG_INF;
    float l_i = 0.0f;

    {smem_decl}

    const device int* kb_ptr = block_indices + (size_t)count_idx * MAX_KB;
    constexpr uint D_VEC4 = D / 4u;
    constexpr uint TOTAL_VEC4 = BK * D_VEC4;

    for (int bi = 0; bi < num_active; ++bi) {{
        uint k_base = (uint)kb_ptr[bi] * BK;
        if (k_base >= N) continue;
        bool full_k_block = (k_base + BK) <= N;

        {load_k}

        float2 S_reg[K_TILES];
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) S_reg[kt] = float2(0.0f);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            const threadgroup half* ks_row = {k_buf} + (dt * 8u + sm) * LDK + sn;
            #pragma clang loop unroll(full)
            for (uint kt = 0; kt < K_TILES; ++kt) {{
                half2 k_frag = *(const threadgroup half2*)(ks_row + kt * 8u);
                S_reg[kt] = mma_f32_h16(Q_reg[dt], k_frag, S_reg[kt]);
            }}
        }}

        {load_v}

        float row_max = NEG_INF;
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            S_reg[kt] *= SCALE_LOG2E;
            if (!full_k_block) {{
                uint col = k_base + kt * 8u + sn;
                if (col >= N) S_reg[kt].x = NEG_INF;
                if ((col + 1u) >= N) S_reg[kt].y = NEG_INF;
            }}
            row_max = max(row_max, max(S_reg[kt].x, S_reg[kt].y));
        }}
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));

        float new_m = max(m_i, row_max);
        float factor = fast::exp2(m_i - new_m);
        m_i = new_m;
        l_i *= factor;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) O_reg[dt] *= factor;

        half2 P_reg[K_TILES];
        float row_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            float2 p = fast::exp2(S_reg[kt] - new_m);
            row_sum += p.x + p.y;
            P_reg[kt] = half2(p);
        }}
        row_sum += simd_shuffle_xor(row_sum, ushort(1));
        row_sum += simd_shuffle_xor(row_sum, ushort(8));
        l_i += row_sum;

        {post_softmax_barrier}

        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            const threadgroup half* vs_row = {v_buf} + (kt * 8u + sm) * LDV + sn;
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < D_TILES; ++dt) {{
                half2 v_frag = *(const threadgroup half2*)(vs_row + dt * 8u);
                O_reg[dt] = mma_f32_h16(P_reg[kt], v_frag, O_reg[dt]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (q_row_global < N) {{
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        device half* o_ptr = O + (size_t)head * N * D + (size_t)q_row_global * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            *(device half2*)(o_ptr + dt * 8u) = half2(O_reg[dt] * inv_l);
        }}
    }}
    """
    return mx.fast.metal_kernel(
        name=f"s2v_steel_sparse_fa_d{head_dim}_bq{bq}_bk{bk}",
        input_names=["Q", "K", "V", "block_indices", "block_counts", "meta"],
        output_names=["O"],
        header=_BLOCK_SPARSE_FA_HEADER,
        source=source,
    )


_KERNEL_CACHE: dict[int, tuple[object, int, int]] = {}


def _get_block_sparse_kernel(head_dim: int) -> tuple[object, int, int]:
    if head_dim not in _KERNEL_CACHE:
        if head_dim == 64:
            bq, bk, shared_kv = 64, 64, False
        else:
            bq, bk, shared_kv = 32, 32, True
        _KERNEL_CACHE[head_dim] = (_build_block_sparse_kernel(head_dim, bq, bk, shared_kv), bq, bk)
    return _KERNEL_CACHE[head_dim]


def _eval_with_watchdog_retry(fn, *, max_retries: int = 3) -> mx.array:
    """Evaluate a Metal chunk, retrying briefly if macOS WindowServer aborts it transiently."""
    for attempt in range(max_retries):
        out = fn()
        try:
            mx.eval(out)
            return out
        except RuntimeError as exc:
            if "Impacting Interactivity" not in str(exc) or attempt == max_retries - 1:
                raise
            mx.clear_cache()
            time.sleep(0.15 * (attempt + 1))
    raise AssertionError("unreachable")


def block_sparse_flash_attention(
    q_hnd: mx.array,
    k_hnd: mx.array,
    v_hnd: mx.array,
    block_indices: mx.array,
    block_counts: mx.array,
) -> mx.array:
    """Execute portable Apple Silicon Metal block-sparse FlashAttention on ``(H, N, D)``.

    Automatically slices along the contiguous head dimension when total block-pair work
    is large so every Metal command buffer stays short (~150-250 ms) and watchdog-safe
    across all Apple Silicon Macs (M1 Base through M5 Ultra).
    """
    h, n, d = q_hnd.shape
    orig_dtype = q_hnd.dtype
    kernel, bq, _ = _get_block_sparse_kernel(d)
    nq_blocks = (n + bq - 1) // bq
    max_kb = block_indices.shape[2]
    nthreads = (bq // 8) * 32

    q16 = q_hnd.astype(mx.float16) if orig_dtype != mx.float16 else q_hnd
    k16 = k_hnd.astype(mx.float16) if k_hnd.dtype != mx.float16 else k_hnd
    v16 = v_hnd.astype(mx.float16) if v_hnd.dtype != mx.float16 else v_hnd
    bi32 = block_indices.astype(mx.int32) if block_indices.dtype != mx.int32 else block_indices
    bc32 = block_counts.astype(mx.int32) if block_counts.dtype != mx.int32 else block_counts

    work = h * nq_blocks * max_kb
    if work > 1_500_000 and h > 4:
        h_chunk = max(1, min(h, 1_500_000 // max(1, nq_blocks * max_kb)))
        mx.eval(q16, k16, v16, bi32, bc32)
        parts = []
        for h0 in range(0, h, h_chunk):
            h1 = min(h0 + h_chunk, h)
            hc = h1 - h0
            meta = mx.array([n, hc, max_kb, nq_blocks], dtype=mx.uint32)
            o_part = _eval_with_watchdog_retry(
                lambda h0=h0, h1=h1, hc=hc, meta=meta: kernel(
                    inputs=[q16[h0:h1], k16[h0:h1], v16[h0:h1], bi32[h0:h1], bc32[h0:h1], meta],
                    grid=(nq_blocks * nthreads, hc, 1),
                    threadgroup=(nthreads, 1, 1),
                    output_shapes=[(hc, n, d)],
                    output_dtypes=[mx.float16],
                )[0]
            )
            parts.append(o_part)
        out = mx.concatenate(parts, axis=0)
    else:
        meta = mx.array([n, h, max_kb, nq_blocks], dtype=mx.uint32)
        (out,) = kernel(
            inputs=[q16, k16, v16, bi32, bc32, meta],
            grid=(nq_blocks * nthreads, h, 1),
            threadgroup=(nthreads, 1, 1),
            output_shapes=[(h, n, d)],
            output_dtypes=[mx.float16],
        )
    return out.astype(orig_dtype) if orig_dtype != mx.float16 else out


def build_s2v_nabla_indices(
    q_hnd: mx.array,
    k_hnd: mx.array,
    num_clean_tokens: int,
    *,
    visual_keep_ratio: float = 0.20,
    coarse_block: int = 64,
    local_window_blocks: int = 2,
) -> tuple[mx.array, mx.array]:
    """Reference/memory-preserving S2V-NABLA block selector.

    100% of ``[memory | ref]`` keys + ``±local_window_blocks`` diagonal neighbors are
    always retained; remaining visual blocks are selected per head via mean-pooled
    ``Q_pool @ K_pool^T`` top-K.
    """
    h, n, d = q_hnd.shape
    _, bq, bk = _get_block_sparse_kernel(d)
    assert coarse_block % bk == 0 and coarse_block % bq == 0
    k_sub = coarse_block // bk
    q_sub = coarse_block // bq

    n_coarse = (n + coarse_block - 1) // coarse_block
    n_pad = n_coarse * coarse_block
    pad_len = n_pad - n

    q_p = mx.pad(q_hnd, [(0, 0), (0, pad_len), (0, 0)]) if pad_len else q_hnd
    k_p = mx.pad(k_hnd, [(0, 0), (0, pad_len), (0, 0)]) if pad_len else k_hnd

    q_pool = q_p.reshape(h, n_coarse, coarse_block, d).mean(axis=2).astype(mx.float16)
    k_pool = k_p.reshape(h, n_coarse, coarse_block, d).mean(axis=2).astype(mx.float16)
    scores = (q_pool @ k_pool.transpose(0, 2, 1)).astype(mx.float32) * (d**-0.5)

    num_clean_coarse = math.ceil(num_clean_tokens / coarse_block)
    num_vis_coarse = max(0, n_coarse - num_clean_coarse)
    k_vis_select = min(
        num_vis_coarse,
        max(2 * local_window_blocks + 1, int(math.ceil(num_vis_coarse * visual_keep_ratio))),
    )
    total_coarse_select = num_clean_coarse + k_vis_select

    q_idx = mx.arange(n_coarse, dtype=mx.int32)[:, None]
    k_idx = mx.arange(n_coarse, dtype=mx.int32)[None, :]
    is_clean = k_idx < num_clean_coarse
    is_local = mx.abs(q_idx - k_idx) <= local_window_blocks

    boost = mx.where(is_clean, 1e4, mx.where(is_local, 1e3, 0.0)).astype(scores.dtype)
    boosted = scores + boost[None, :, :]

    if total_coarse_select < n_coarse:
        coarse_sel = mx.argpartition(-boosted, kth=total_coarse_select - 1, axis=-1)[
            :, :, :total_coarse_select
        ].astype(mx.int32)
    else:
        coarse_sel = mx.broadcast_to(
            mx.arange(n_coarse, dtype=mx.int32)[None, None, :], (h, n_coarse, n_coarse)
        )

    if k_sub == 1:
        fine_k = coarse_sel
    else:
        sub_offsets = mx.arange(k_sub, dtype=mx.int32)[None, None, None, :]
        fine_k = (coarse_sel[:, :, :, None] * k_sub + sub_offsets).reshape(h, n_coarse, -1)

    nq_blocks = (n + bq - 1) // bq
    fine_indices = fine_k if q_sub == 1 else mx.repeat(fine_k, q_sub, axis=1)[:, :nq_blocks, :]
    block_counts = mx.full((h, nq_blocks), fine_indices.shape[2], dtype=mx.int32)
    return fine_indices, block_counts


def make_s2v_nabla_attention(
    num_clean_tokens: int,
    *,
    visual_keep_ratio: float = 0.20,
    coarse_block: int = 64,
    local_window_blocks: int = 2,
):
    """Return a callable ``(q, k, v) -> out`` for S2V-NABLA block-sparse self-attention."""

    def _attn(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        q_hnd = mx.contiguous(q.transpose(1, 0, 2))
        k_hnd = mx.contiguous(k.transpose(1, 0, 2))
        v_hnd = mx.contiguous(v.transpose(1, 0, 2))
        if q.shape[0] > 24000:
            # Split QKV/RoPE projections from selector + sparse attention for macOS watchdog safety
            mx.eval(q_hnd, k_hnd, v_hnd)
        b_idx, b_cnt = build_s2v_nabla_indices(
            q_hnd,
            k_hnd,
            num_clean_tokens,
            visual_keep_ratio=visual_keep_ratio,
            coarse_block=coarse_block,
            local_window_blocks=local_window_blocks,
        )
        if q.shape[0] > 24000:
            mx.eval(b_idx, b_cnt)
        out_hnd = block_sparse_flash_attention(q_hnd, k_hnd, v_hnd, b_idx, b_cnt)
        return out_hnd.transpose(1, 0, 2)

    return _attn


_IS_LEGACY_BF16_GPU: bool | None = None


def _is_legacy_bf16_gpu() -> bool:
    """True on M1/M2 (g13/g14) GPUs without native hardware bfloat16 simdgroup_matrix units."""
    global _IS_LEGACY_BF16_GPU
    if _IS_LEGACY_BF16_GPU is None:
        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        arch = str(info.get("architecture", "")).lower()
        _IS_LEGACY_BF16_GPU = any(tag in arch for tag in ("g13", "g14"))
    return _IS_LEGACY_BF16_GPU


def dense_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    *,
    q_chunk_size: int = 0,
) -> mx.array:
    """Dense multi-head SDPA on ``(S, H, D)`` tensors with watchdog-safe Q-chunking."""
    orig_dtype = q.dtype
    s_q, _, d = q.shape
    s_k = k.shape[0]
    scale = d**-0.5

    q_bh = q.transpose(1, 0, 2)[None]
    k_bh = k.transpose(1, 0, 2)[None]
    v_bh = v.transpose(1, 0, 2)[None]

    eff_chunk = q_chunk_size
    if eff_chunk <= 0 and s_q * s_k > 128_000_000:
        # Keep each Metal SDPA dispatch ~28M Q*K pairs/head (~30-40 ms on Max, <150 ms on Base)
        # so macOS WindowServer can preempt cleanly and never triggers Impacting Interactivity.
        eff_chunk = max(256, min(2048, (30_000_000 // max(1, s_k) // 256) * 256))

    # On M1/M2 (g13/g14), software-emulated bfloat16 long-sequence SDPA can trip macOS's
    # GPU interactivity watchdog; Q/K/V are post-RMSNorm/LayerNorm (max << 65504), so
    # running the SDPA kernel in native fp16 MMA and casting back preserves full precision.
    use_fp16_sdpa = orig_dtype == mx.bfloat16 and s_q * s_k > 128_000_000 and _is_legacy_bf16_gpu()
    if use_fp16_sdpa:
        q_bh = q_bh.astype(mx.float16)
        k_bh = k_bh.astype(mx.float16)
        v_bh = v_bh.astype(mx.float16)

    if eff_chunk > 0 and s_q > eff_chunk:
        # Materialize contiguous (1, H, S, D) buffers once so K/V are never re-copied per Q-chunk
        q_bh = mx.contiguous(q_bh)
        k_bh = mx.contiguous(k_bh)
        v_bh = mx.contiguous(v_bh)
        mx.eval(q_bh, k_bh, v_bh)
        parts = []
        for start in range(0, s_q, eff_chunk):
            end = min(start + eff_chunk, s_q)
            o_slice = _eval_with_watchdog_retry(
                lambda start=start, end=end: mx.fast.scaled_dot_product_attention(
                    q_bh[:, :, start:end, :], k_bh, v_bh, scale=scale
                )
            )
            parts.append(o_slice)
        out = mx.concatenate(parts, axis=2)
    else:
        out = mx.fast.scaled_dot_product_attention(q_bh, k_bh, v_bh, scale=scale)

    out = out[0].transpose(1, 0, 2)
    return out.astype(orig_dtype) if use_fp16_sdpa else out


def frame_aligned_audio_attention(
    q_vis: mx.array,
    k_audio_grouped: mx.array,
    v_audio_grouped: mx.array,
    audio_mask: mx.array,
    duration: int,
) -> mx.array:
    """Zero-copy frame-aligned audio cross-attention."""
    n_vis, h, d = q_vis.shape
    tokens_per_frame = n_vis // duration
    scale = d**-0.5

    q_g = q_vis.reshape(duration, tokens_per_frame, h, d).transpose(0, 2, 1, 3)
    out = mx.fast.scaled_dot_product_attention(
        q_g,
        k_audio_grouped,
        v_audio_grouped,
        scale=scale,
        mask=audio_mask.astype(q_vis.dtype),
    )
    return out.transpose(0, 2, 1, 3).reshape(n_vis, h, d)
