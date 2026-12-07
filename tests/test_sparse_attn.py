"""Correctness & M2 Max speed benchmark tests for custom Metal Block-Sparse FlashAttention."""

from __future__ import annotations

import time

import mlx.core as mx
import numpy as np
import pytest

from kandinsky_s2v_mlx.kernels.sparse_attn import (
    block_sparse_flash_attention,
    build_s2v_nabla_indices,
    make_s2v_nabla_attention,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


@pytest.mark.parametrize("head_dim,n", [(64, 512), (64, 525), (128, 512), (128, 530)])
def test_block_sparse_kernel_matches_dense_when_full(head_dim: int, n: int):
    """When all KV blocks are selected, our Metal kernel must match mx.fast.sdpa tightly."""
    mx.random.seed(0)
    h = 4
    q = mx.random.normal((h, n, head_dim)).astype(mx.float16)
    k = mx.random.normal((h, n, head_dim)).astype(mx.float16)
    v = mx.random.normal((h, n, head_dim)).astype(mx.float16)

    bq = 64 if head_dim == 64 else 32
    bk = 64 if head_dim == 64 else 32
    nq_b = (n + bq - 1) // bq
    nk_b = (n + bk - 1) // bk
    b_idx = mx.broadcast_to(mx.arange(nk_b, dtype=mx.int32)[None, None, :], (h, nq_b, nk_b))
    b_cnt = mx.full((h, nq_b), nk_b, dtype=mx.int32)

    out_metal = block_sparse_flash_attention(q, k, v, b_idx, b_cnt)
    out_ref = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=head_dim**-0.5)[0]
    mx.eval(out_metal, out_ref)

    rel = _rel_l2(np.array(out_metal), np.array(out_ref))
    assert rel < 2e-3, f"Metal block-sparse FA (D={head_dim}, N={n}) rel L2 too high: {rel}"


def test_block_sparse_kernel_matches_masked_sdpa_sparse():
    """Verify exact numerical equivalence on a genuinely sparse non-contiguous block mask."""
    mx.random.seed(1)
    h, n, d = 4, 256, 64
    q = mx.random.normal((h, n, d)).astype(mx.float16)
    k = mx.random.normal((h, n, d)).astype(mx.float16)
    v = mx.random.normal((h, n, d)).astype(mx.float16)

    # Select 2 non-contiguous 64-token KV blocks per query block: [0, 3]
    selected = [0, 3]
    nq_b = n // 64
    b_idx = mx.broadcast_to(mx.array(selected, dtype=mx.int32)[None, None, :], (h, nq_b, len(selected)))
    b_cnt = mx.full((h, nq_b), len(selected), dtype=mx.int32)

    out_metal = block_sparse_flash_attention(q, k, v, b_idx, b_cnt)

    # Build equivalent explicit token mask for reference SDPA
    mask_1d = np.full((n,), -1e9, dtype=np.float32)
    for kb in selected:
        mask_1d[kb * 64 : (kb + 1) * 64] = 0.0
    mask = mx.array(mask_1d, dtype=mx.float16)[None, None, None, :]
    out_ref = mx.fast.scaled_dot_product_attention(q[None], k[None], v[None], scale=d**-0.5, mask=mask)[0]
    mx.eval(out_metal, out_ref)

    rel = _rel_l2(np.array(out_metal), np.array(out_ref))
    assert rel < 2e-3, f"Sparse non-contiguous Metal FA rel L2 too high: {rel}"


def test_s2v_nabla_indices_preserves_clean_prefix():
    mx.random.seed(2)
    h, n, d = 4, 1024, 64
    num_clean = 192  # 3 coarse 64-blocks = 6 fine 32-blocks
    q = mx.random.normal((h, n, d)).astype(mx.float16)
    k = mx.random.normal((h, n, d)).astype(mx.float16)
    b_idx, b_cnt = build_s2v_nabla_indices(q, k, num_clean, visual_keep_ratio=0.25)
    mx.eval(b_idx, b_cnt)

    # Every query block in every head must include ALL clean blocks [0..2] (64-token blocks for D=64)
    idx_np = np.array(b_idx)
    for hi in range(h):
        for qi in range(idx_np.shape[1]):
            row_set = set(idx_np[hi, qi].tolist())
            for clean_blk in range(num_clean // 64):
                assert clean_blk in row_set, f"Clean block {clean_blk} missing in head {hi}, q_blk {qi}"


if __name__ == "__main__":
    # Direct M2 Max benchmark on exact Lite 512x768 shape (N=55104, H=28, D=64)!
    for label, n, h, d, n_clean in [
        ("Lite 512x512", 36736, 28, 64, 3968),
        ("Lite 512x768", 55104, 28, 64, 5952),
    ]:
        q = mx.random.normal((n, h, d)).astype(mx.float16)
        k = mx.random.normal((n, h, d)).astype(mx.float16)
        v = mx.random.normal((n, h, d)).astype(mx.float16)
        mx.eval(q, k, v)

        # Reference dense Q-chunked SDPA
        from kandinsky_s2v_mlx.kernels.sparse_attn import dense_attention

        o_ref = dense_attention(q, k, v)
        mx.eval(o_ref)
        t0 = time.perf_counter()
        o_ref = dense_attention(q, k, v)
        mx.eval(o_ref)
        t_dense = time.perf_counter() - t0

        for keep in (0.15, 0.20, 0.25):
            fn = make_s2v_nabla_attention(n_clean, visual_keep_ratio=keep)
            o_sp = fn(q, k, v)
            mx.eval(o_sp)
            t0 = time.perf_counter()
            o_sp = fn(q, k, v)
            mx.eval(o_sp)
            t_sp = time.perf_counter() - t0
            tot_dens = (n_clean + keep * (n - n_clean)) / n
            print(
                f"[{label}] dense={t_dense*1000:7.1f} ms | "
                f"S2V-NABLA keep={keep:.2f} (total {tot_dens*100:.0f}%): "
                f"{t_sp*1000:7.1f} ms ({t_dense/t_sp:.2f}x speedup!)"
            )
