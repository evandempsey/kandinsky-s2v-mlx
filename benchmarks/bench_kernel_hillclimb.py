"""Disciplined Metal kernel hill-climb (interleaved control/candidate/control + parity gate).

Methodology adapted from sybil-solutions/inference-optimisation-skill:
1. Measure sustained M2 Max FP16 GEMM ceiling (4096^3 & 8192^3) + memory copy bandwidth.
2. Test one Metal attention kernel change at a time with interleaved A/B/A median timing.
3. Verify < 2e-3 rel L2 parity vs mx.fast.scaled_dot_product_attention on every candidate.
"""

from __future__ import annotations

import statistics
import time

import mlx.core as mx
import numpy as np

from kandinsky_s2v_mlx.kernels.sparse_attn import (
    _BLOCK_SPARSE_FA_HEADER,
    block_sparse_flash_attention,
    build_s2v_nabla_indices,
    make_s2v_nabla_attention,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


def _interleaved_ab(fn_a, fn_b, reps: int = 5) -> tuple[float, float]:
    """Run warmup then A, B, A, B, ... and return (median_A, median_B)."""
    mx.eval(fn_a())
    mx.eval(fn_b())
    ta, tb = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn_a())
        ta.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        mx.eval(fn_b())
        tb.append(time.perf_counter() - t0)
    return statistics.median(ta), statistics.median(tb)


def measure_ceilings() -> tuple[float, float]:
    """Measure real sustained FP16 TFLOPS (4096^3 & 8192^3) and copy bandwidth (GB/s)."""
    print("=" * 74)
    print("0. Measured M2 Max Hardware Ceilings")
    # Bandwidth via 512 MiB copy (1 GiB read+write)
    buf = mx.random.normal((256 * 1024 * 1024,)).astype(mx.float16)  # 512 MiB
    mx.eval(buf)
    mx.eval(buf + mx.array(1.0, dtype=mx.float16))
    ts = []
    for _ in range(7):
        t0 = time.perf_counter()
        out = buf + mx.array(1.0, dtype=mx.float16)
        mx.eval(out)
        ts.append(time.perf_counter() - t0)
    bw_gbs = (2 * buf.nbytes) / statistics.median(ts) / 1e9
    print(f"  Measured copy bandwidth (512 MiB R+W): {bw_gbs:6.1f} GB/s")
    del buf, out
    mx.clear_cache()

    peaks = []
    for m in (4096, 8192):
        a = mx.random.normal((m, m)).astype(mx.float16)
        b = mx.random.normal((m, m)).astype(mx.float16)
        mx.eval(a, b)
        mx.eval(a @ b)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            c = a @ b
            mx.eval(c)
            ts.append(time.perf_counter() - t0)
        tflops = (2.0 * m * m * m) / statistics.median(ts) / 1e12
        peaks.append(tflops)
        print(f"  Measured FP16 GEMM ({m}^3):            {tflops:6.2f} TFLOPS ({statistics.median(ts)*1000:.1f} ms)")
        del a, b, c
        mx.clear_cache()
    return bw_gbs, peaks[-1]


# ---- Candidate Kernel Builders ----


def build_kernel_cand_a(head_dim: int = 64):
    """Candidate A: BQ=64, BK=32, SEPARATE K_smem + V_smem (2 barriers instead of 3)."""
    bq, bk = 64, 32
    d_tiles, k_tiles = head_dim // 8, bk // 8
    nthreads = (bq // 8) * 32  # 256
    ldk, ldv = bk + 8, head_dim + 8
    scale_log2e = f"{(head_dim ** -0.5) * 1.4426950408889634:.9f}f"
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

    threadgroup half K_smem[D * LDK];
    threadgroup half V_smem[BK * LDV];

    const device int* kb_ptr = block_indices + (size_t)count_idx * MAX_KB;
    constexpr uint D_VEC4 = D / 4u;
    constexpr uint TOTAL_VEC4 = BK * D_VEC4;

    for (int bi = 0; bi < num_active; ++bi) {{
        uint k_base = (uint)kb_ptr[bi] * BK;
        bool full_k_block = (k_base + BK) <= N;

        // Overlap BOTH K and V global loads before a single barrier!
        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {{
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
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 S_reg[K_TILES];
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) S_reg[kt] = float2(0.0f);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            const threadgroup half* ks_row = K_smem + (dt * 8u + sm) * LDK + sn;
            #pragma clang loop unroll(full)
            for (uint kt = 0; kt < K_TILES; ++kt) {{
                half2 k_frag = *(const threadgroup half2*)(ks_row + kt * 8u);
                S_reg[kt] = mma_f32_h16(Q_reg[dt], k_frag, S_reg[kt]);
            }}
        }}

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

        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            const threadgroup half* vs_row = V_smem + (kt * 8u + sm) * LDV + sn;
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
        for (uint dt = 0; dt < D_TILES; ++dt) *(device half2*)(o_ptr + dt * 8u) = half2(O_reg[dt] * inv_l);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"cand_a_d{head_dim}",
        input_names=["Q", "K", "V", "block_indices", "block_counts", "meta"],
        output_names=["O"],
        header=_BLOCK_SPARSE_FA_HEADER,
        source=source,
    )


def build_kernel_cand_b_bk64(head_dim: int = 64, native_nhd: bool = False):
    """Candidate B/C: BQ=64, BK=64, separate K_smem+V_smem (2x fewer iters & softmaxes, 1:1 coarse=64!).

    If ``native_nhd=True`` (Candidate C), reads Q, K, V and writes O directly in ``(N, H, D)``
    layout with ZERO external transposes!
    """
    bq, bk = 64, 64
    d_tiles, k_tiles = head_dim // 8, bk // 8  # 8, 8
    nthreads = (bq // 8) * 32  # 256
    ldk, ldv = bk + 8, head_dim + 8  # 72, 72
    scale_log2e = f"{(head_dim ** -0.5) * 1.4426950408889634:.9f}f"

    if native_nhd:
        ptr_setup = """
        size_t stride_s = (size_t)H * D;
        size_t head_off = (size_t)head * D;
        """
        q_addr = "Q + (size_t)q_row_global * stride_s + head_off + sn"
        k_addr = "K + (size_t)(k_base + kr) * stride_s + head_off + dc"
        v_addr = "V + (size_t)(k_base + kr) * stride_s + head_off + dc"
        o_addr = "O + (size_t)q_row_global * stride_s + head_off + sn"
    else:
        ptr_setup = """
        const device half* Q_head = Q + (size_t)head * N * D;
        const device half* K_head = K + (size_t)head * N * D;
        const device half* V_head = V + (size_t)head * N * D;
        """
        q_addr = "Q_head + (size_t)q_row_global * D + sn"
        k_addr = "K_head + (size_t)(k_base + kr) * D + dc"
        v_addr = "V_head + (size_t)(k_base + kr) * D + dc"
        o_addr = "O + (size_t)head * N * D + (size_t)q_row_global * D + sn"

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

    {ptr_setup}

    half2 Q_reg[D_TILES];
    if (q_row_global < N) {{
        const device half* q_ptr = {q_addr};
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

    threadgroup half K_smem[D * LDK];
    threadgroup half V_smem[BK * LDV];

    const device int* kb_ptr = block_indices + (size_t)count_idx * MAX_KB;
    constexpr uint D_VEC4 = D / 4u;
    constexpr uint TOTAL_VEC4 = BK * D_VEC4;

    for (int bi = 0; bi < num_active; ++bi) {{
        uint k_base = (uint)kb_ptr[bi] * BK;
        bool full_k_block = (k_base + BK) <= N;

        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {{
            uint kr = v_idx / D_VEC4;
            uint dc = (v_idx % D_VEC4) * 4u;
            bool in_b = full_k_block || (k_base + kr) < N;
            half4 kv = in_b ? *(const device half4*)({k_addr}) : half4(0.0h);
            half4 vv = in_b ? *(const device half4*)({v_addr}) : half4(0.0h);
            K_smem[(dc + 0u) * LDK + kr] = kv.x;
            K_smem[(dc + 1u) * LDK + kr] = kv.y;
            K_smem[(dc + 2u) * LDK + kr] = kv.z;
            K_smem[(dc + 3u) * LDK + kr] = kv.w;
            *(threadgroup half4*)(V_smem + kr * LDV + dc) = vv;
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 S_reg[K_TILES];
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) S_reg[kt] = float2(0.0f);
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            const threadgroup half* ks_row = K_smem + (dt * 8u + sm) * LDK + sn;
            #pragma clang loop unroll(full)
            for (uint kt = 0; kt < K_TILES; ++kt) {{
                half2 k_frag = *(const threadgroup half2*)(ks_row + kt * 8u);
                S_reg[kt] = mma_f32_h16(Q_reg[dt], k_frag, S_reg[kt]);
            }}
        }}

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

        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            const threadgroup half* vs_row = V_smem + (kt * 8u + sm) * LDV + sn;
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
        device half* o_ptr = {o_addr};
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) *(device half2*)(o_ptr + dt * 8u) = half2(O_reg[dt] * inv_l);
    }}
    """
    tag = "cand_c_nhd_bk64" if native_nhd else "cand_b_bk64"
    return mx.fast.metal_kernel(
        name=f"{tag}_d{head_dim}",
        input_names=["Q", "K", "V", "block_indices", "block_counts", "meta"],
        output_names=["O"],
        header=_BLOCK_SPARSE_FA_HEADER,
        source=source,
    )


def build_kernel_cand_d_tq2(head_dim: int = 64):
    """Candidate D: TQ=2 (16 rows/SIMD group), WM=4 (128 threads, BQ=64), BK=32, separate K/V.

    Each K/V fragment read from threadgroup SRAM is reused across 2 Q tiles in registers!
    """
    bq, bk = 64, 32
    d_tiles, k_tiles = head_dim // 8, bk // 8  # 8, 4
    nthreads = 4 * 32  # 128
    ldk, ldv = bk + 8, head_dim + 8
    scale_log2e = f"{(head_dim ** -0.5) * 1.4426950408889634:.9f}f"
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
    uint q_row0 = q_base + sg_id * 16u + sm;
    uint q_row1 = q_row0 + 8u;

    const device half* Q_head = Q + (size_t)head * N * D;
    const device half* K_head = K + (size_t)head * N * D;
    const device half* V_head = V + (size_t)head * N * D;

    half2 Q0[D_TILES], Q1[D_TILES];
    if (q_row0 < N) {{
        const device half* p0 = Q_head + (size_t)q_row0 * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q0[dt] = *(const device half2*)(p0 + dt * 8u);
    }} else {{
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q0[dt] = half2(0.0h);
    }}
    if (q_row1 < N) {{
        const device half* p1 = Q_head + (size_t)q_row1 * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q1[dt] = *(const device half2*)(p1 + dt * 8u);
    }} else {{
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) Q1[dt] = half2(0.0h);
    }}

    float2 O0[D_TILES], O1[D_TILES];
    #pragma clang loop unroll(full)
    for (uint dt = 0; dt < D_TILES; ++dt) {{ O0[dt] = float2(0.0f); O1[dt] = float2(0.0f); }}
    float m0 = NEG_INF, l0 = 0.0f;
    float m1 = NEG_INF, l1 = 0.0f;

    threadgroup half K_smem[D * LDK];
    threadgroup half V_smem[BK * LDV];

    const device int* kb_ptr = block_indices + (size_t)count_idx * MAX_KB;
    constexpr uint D_VEC4 = D / 4u;
    constexpr uint TOTAL_VEC4 = BK * D_VEC4;

    for (int bi = 0; bi < num_active; ++bi) {{
        uint k_base = (uint)kb_ptr[bi] * BK;
        bool full_k_block = (k_base + BK) <= N;

        for (uint v_idx = tid; v_idx < TOTAL_VEC4; v_idx += NTHREADS) {{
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
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float2 S0[K_TILES], S1[K_TILES];
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{ S0[kt] = float2(0.0f); S1[kt] = float2(0.0f); }}
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{
            const threadgroup half* ks_row = K_smem + (dt * 8u + sm) * LDK + sn;
            #pragma clang loop unroll(full)
            for (uint kt = 0; kt < K_TILES; ++kt) {{
                half2 kf = *(const threadgroup half2*)(ks_row + kt * 8u);
                S0[kt] = mma_f32_h16(Q0[dt], kf, S0[kt]);
                S1[kt] = mma_f32_h16(Q1[dt], kf, S1[kt]);
            }}
        }}

        float rm0 = NEG_INF, rm1 = NEG_INF;
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            S0[kt] *= SCALE_LOG2E;
            S1[kt] *= SCALE_LOG2E;
            if (!full_k_block) {{
                uint col = k_base + kt * 8u + sn;
                if (col >= N) {{ S0[kt].x = NEG_INF; S1[kt].x = NEG_INF; }}
                if ((col + 1u) >= N) {{ S0[kt].y = NEG_INF; S1[kt].y = NEG_INF; }}
            }}
            rm0 = max(rm0, max(S0[kt].x, S0[kt].y));
            rm1 = max(rm1, max(S1[kt].x, S1[kt].y));
        }}
        rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(1)));
        rm0 = max(rm0, simd_shuffle_xor(rm0, ushort(8)));
        rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(1)));
        rm1 = max(rm1, simd_shuffle_xor(rm1, ushort(8)));

        float nm0 = max(m0, rm0), nm1 = max(m1, rm1);
        float f0 = fast::exp2(m0 - nm0), f1 = fast::exp2(m1 - nm1);
        m0 = nm0; l0 *= f0;
        m1 = nm1; l1 *= f1;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) {{ O0[dt] *= f0; O1[dt] *= f1; }}

        half2 P0[K_TILES], P1[K_TILES];
        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            float2 p0 = fast::exp2(S0[kt] - nm0);
            float2 p1 = fast::exp2(S1[kt] - nm1);
            rs0 += p0.x + p0.y; rs1 += p1.x + p1.y;
            P0[kt] = half2(p0); P1[kt] = half2(p1);
        }}
        rs0 += simd_shuffle_xor(rs0, ushort(1)); rs0 += simd_shuffle_xor(rs0, ushort(8)); l0 += rs0;
        rs1 += simd_shuffle_xor(rs1, ushort(1)); rs1 += simd_shuffle_xor(rs1, ushort(8)); l1 += rs1;

        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < K_TILES; ++kt) {{
            const threadgroup half* vs_row = V_smem + (kt * 8u + sm) * LDV + sn;
            #pragma clang loop unroll(full)
            for (uint dt = 0; dt < D_TILES; ++dt) {{
                half2 vf = *(const threadgroup half2*)(vs_row + dt * 8u);
                O0[dt] = mma_f32_h16(P0[kt], vf, O0[dt]);
                O1[dt] = mma_f32_h16(P1[kt], vf, O1[dt]);
            }}
        }}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }}

    if (q_row0 < N) {{
        float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        device half* op0 = O + (size_t)head * N * D + (size_t)q_row0 * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) *(device half2*)(op0 + dt * 8u) = half2(O0[dt] * il0);
    }}
    if (q_row1 < N) {{
        float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        device half* op1 = O + (size_t)head * N * D + (size_t)q_row1 * D + sn;
        #pragma clang loop unroll(full)
        for (uint dt = 0; dt < D_TILES; ++dt) *(device half2*)(op1 + dt * 8u) = half2(O1[dt] * il1);
    }}
    """
    return mx.fast.metal_kernel(
        name=f"cand_d_tq2_d{head_dim}",
        input_names=["Q", "K", "V", "block_indices", "block_counts", "meta"],
        output_names=["O"],
        header=_BLOCK_SPARSE_FA_HEADER,
        source=source,
    )


def main() -> None:
    bw_gbs, peak_tflops = measure_ceilings()
    print("\n" + "=" * 74)
    print("1. Parity Gate on All Candidates (N=525, H=4, D=64)")
    mx.random.seed(0)
    n_t, h_t, d_t = 525, 4, 64
    q_h = mx.random.normal((h_t, n_t, d_t)).astype(mx.float16)
    k_h = mx.random.normal((h_t, n_t, d_t)).astype(mx.float16)
    v_h = mx.random.normal((h_t, n_t, d_t)).astype(mx.float16)
    ref = mx.fast.scaled_dot_product_attention(q_h[None], k_h[None], v_h[None], scale=d_t**-0.5)[0]
    mx.eval(ref)
    ref_np = np.array(ref)

    k_a = build_kernel_cand_a(64)
    k_b = build_kernel_cand_b_bk64(64, native_nhd=False)
    k_c = build_kernel_cand_b_bk64(64, native_nhd=True)
    k_d = build_kernel_cand_d_tq2(64)

    nq64 = (n_t + 63) // 64
    nk32 = (n_t + 31) // 32
    nk64 = (n_t + 63) // 64
    idx32 = mx.broadcast_to(mx.arange(nk32, dtype=mx.int32)[None, None, :], (h_t, nq64, nk32))
    cnt32 = mx.full((h_t, nq64), nk32, dtype=mx.int32)
    idx64 = mx.broadcast_to(mx.arange(nk64, dtype=mx.int32)[None, None, :], (h_t, nq64, nk64))
    cnt64 = mx.full((h_t, nq64), nk64, dtype=mx.int32)

    for name, kern, inputs, grid, tg, shape, is_nhd in [
        ("Cand A (sep KV, BK=32)", k_a, [q_h, k_h, v_h, idx32, cnt32, mx.array([n_t, h_t, nk32, nq64], dtype=mx.uint32)], (nq64 * 256, h_t, 1), (256, 1, 1), (h_t, n_t, d_t), False),
        ("Cand B (sep KV, BK=64)", k_b, [q_h, k_h, v_h, idx64, cnt64, mx.array([n_t, h_t, nk64, nq64], dtype=mx.uint32)], (nq64 * 256, h_t, 1), (256, 1, 1), (h_t, n_t, d_t), False),
        ("Cand C (NHD,    BK=64)", k_c, [q_h.transpose(1,0,2), k_h.transpose(1,0,2), v_h.transpose(1,0,2), idx64, cnt64, mx.array([n_t, h_t, nk64, nq64], dtype=mx.uint32)], (nq64 * 256, h_t, 1), (256, 1, 1), (n_t, h_t, d_t), True),
        ("Cand D (TQ=2,   BK=32)", k_d, [q_h, k_h, v_h, idx32, cnt32, mx.array([n_t, h_t, nk32, nq64], dtype=mx.uint32)], (nq64 * 128, h_t, 1), (128, 1, 1), (h_t, n_t, d_t), False),
    ]:
        (o,) = kern(inputs=inputs, grid=grid, threadgroup=tg, output_shapes=[shape], output_dtypes=[mx.float16])
        mx.eval(o)
        o_np = np.array(o.transpose(1, 0, 2) if is_nhd else o)
        err = _rel_l2(o_np, ref_np)
        print(f"  {name}: rel L2 = {err:.3e} {'PASS' if err < 2e-3 else 'FAIL'}")
        assert err < 2e-3

    print("\n" + "=" * 74)
    print("2. Interleaved A/B Hill-Climb on Lite 512x768 (N=55104, H=28, D=64, keep=0.15 -> 24% density)")
    n, h, d, n_clean = 55104, 28, 64, 5952
    q_nhd = mx.random.normal((n, h, d)).astype(mx.float16)
    k_nhd = mx.random.normal((n, h, d)).astype(mx.float16)
    v_nhd = mx.random.normal((n, h, d)).astype(mx.float16)
    q_hnd = q_nhd.transpose(1, 0, 2)
    k_hnd = k_nhd.transpose(1, 0, 2)
    v_hnd = v_nhd.transpose(1, 0, 2)
    mx.eval(q_nhd, k_nhd, v_nhd, q_hnd, k_hnd, v_hnd)

    b_idx32, b_cnt32 = build_s2v_nabla_indices(q_hnd, k_hnd, n_clean, visual_keep_ratio=0.15, coarse_block=64)
    # Derive 64-block indices directly from b_idx32 (every 2nd entry // 2)
    b_idx64 = (b_idx32[:, :, 0::2] // 2).astype(mx.int32)
    b_cnt64 = (b_cnt32 // 2).astype(mx.int32)
    mx.eval(b_idx32, b_cnt32, b_idx64, b_cnt64)

    nq64 = (n + 63) // 64
    active_flops = 4.0 * n * (int(b_idx64.shape[2]) * 64) * h * d
    practical_ceiling = 0.5 * peak_tflops
    print(f"  Active FLOPs: {active_flops/1e12:.2f} TFLOPs | Practical 50% ceiling: {practical_ceiling:.2f} TFLOPS ({active_flops/(practical_ceiling*1e12)*1000:.0f} ms)")

    ctrl = lambda: block_sparse_flash_attention(q_hnd, k_hnd, v_hnd, b_idx32, b_cnt32)
    m_a = mx.array([n, h, b_idx32.shape[2], nq64], dtype=mx.uint32)
    m_b = mx.array([n, h, b_idx64.shape[2], nq64], dtype=mx.uint32)

    cand_a = lambda: k_a(inputs=[q_hnd, k_hnd, v_hnd, b_idx32, b_cnt32, m_a], grid=(nq64*256, h, 1), threadgroup=(256, 1, 1), output_shapes=[(h, n, d)], output_dtypes=[mx.float16])[0]
    cand_b = lambda: k_b(inputs=[q_hnd, k_hnd, v_hnd, b_idx64, b_cnt64, m_b], grid=(nq64*256, h, 1), threadgroup=(256, 1, 1), output_shapes=[(h, n, d)], output_dtypes=[mx.float16])[0]
    cand_c = lambda: k_c(inputs=[q_nhd, k_nhd, v_nhd, b_idx64, b_cnt64, m_b], grid=(nq64*256, h, 1), threadgroup=(256, 1, 1), output_shapes=[(n, h, d)], output_dtypes=[mx.float16])[0]
    cand_d = lambda: k_d(inputs=[q_hnd, k_hnd, v_hnd, b_idx32, b_cnt32, m_a], grid=(nq64*128, h, 1), threadgroup=(128, 1, 1), output_shapes=[(h, n, d)], output_dtypes=[mx.float16])[0]

    for label, cand in [
        ("Cand A (sep KV, BK=32, 2 barriers)", cand_a),
        ("Cand B (sep KV, BK=64, 2x iters)  ", cand_b),
        ("Cand C (NHD zero-transpose, BK=64)", cand_c),
        ("Cand D (TQ=2 128th, sep KV, BK=32)", cand_d),
    ]:
        t_ctrl, t_cand = _interleaved_ab(ctrl, cand, reps=3)
        tf_ctrl = active_flops / t_ctrl / 1e12
        tf_cand = active_flops / t_cand / 1e12
        print(
            f"  {label}: {t_cand*1000:6.1f} ms ({tf_cand:5.2f} TFLOPS, {tf_cand/peak_tflops*100:4.1f}% peak) "
            f"vs ctrl {t_ctrl*1000:6.1f} ms -> {t_ctrl/t_cand:.2f}x"
        )

    # End-to-end including transpose overhead: Control (with 4 transposes) vs Cand C (zero transpose!)
    e2e_ctrl = make_s2v_nabla_attention(n_clean, visual_keep_ratio=0.15)

    def e2e_cand_c():
        # Pool directly from (N, H, D) -> transpose ONLY 1/64th pooled tensor!
        nc = (n + 63) // 64
        pad = nc * 64 - n
        qp = mx.pad(q_nhd, [(0, pad), (0, 0), (0, 0)]) if pad else q_nhd
        kp = mx.pad(k_nhd, [(0, pad), (0, 0), (0, 0)]) if pad else k_nhd
        q_pool = qp.reshape(nc, 64, h, d).mean(axis=1).transpose(1, 0, 2)
        k_pool = kp.reshape(nc, 64, h, d).mean(axis=1).transpose(1, 0, 2)
        scores = (q_pool @ k_pool.transpose(0, 2, 1)) * (d**-0.5)
        n_cl = (n_clean + 63) // 64
        k_vis = max(5, int((nc - n_cl) * 0.15 + 0.999))
        tot = n_cl + k_vis
        qi = mx.arange(nc, dtype=mx.int32)[:, None]
        ki = mx.arange(nc, dtype=mx.int32)[None, :]
        boost = mx.where(ki < n_cl, 1e4, mx.where(mx.abs(qi - ki) <= 2, 1e3, 0.0)).astype(scores.dtype)
        sel = mx.argpartition(-(scores + boost[None]), kth=tot - 1, axis=-1)[:, :, :tot].astype(mx.int32)
        cnt = mx.full((h, nc), tot, dtype=mx.int32)
        meta = mx.array([n, h, tot, nc], dtype=mx.uint32)
        return k_c(
            inputs=[q_nhd, k_nhd, v_nhd, sel, cnt, meta],
            grid=(nc * 256, h, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(n, h, d)],
            output_dtypes=[mx.float16],
        )[0]

    tc, tnc = _interleaved_ab(lambda: e2e_ctrl(q_nhd, k_nhd, v_nhd), e2e_cand_c, reps=3)
    print(f"\n  E2E (mask + attn + layout) Cand C vs V2: {tnc*1000:6.1f} ms vs {tc*1000:6.1f} ms -> {tc/tnc:.2f}x faster!")


if __name__ == "__main__":
    main()
