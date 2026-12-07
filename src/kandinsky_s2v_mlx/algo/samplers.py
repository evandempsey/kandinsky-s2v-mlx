"""Euler flow-matching and distilled π-Flow DX-policy samplers in pure MLX.

Preserves both documented π-Flow training-parity subtleties from upstream:
1. ``DXPolicy`` clamps ``raw_t_dst`` with ``min=0.0`` while ``piflow_denoise_chunk``
   clamps with ``min=eps``.
2. All ODE integration runs in ``float32`` for step-size and policy accuracy.
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from ..models.dit import DiffusionTransformer3DS2VMLX, PrecomputedChunkBranch

_CFG_EPS = 1e-6


def shift_timesteps(t: mx.array, shift: float) -> mx.array:
    return shift * t / (1.0 + (shift - 1.0) * t)


def _unwarp_t(sigma_t: mx.array, shift: float) -> mx.array:
    return sigma_t / (shift + (1.0 - shift) * sigma_t)


def _dx_interpolate(x0_grid: mx.array, t_norm: mx.array) -> mx.array:
    """Linear interpolation over grid axis 1 of ``x0_grid`` ``(T, n_grid, H, W, C)``."""
    n = x0_grid.shape[1]
    if n < 2:
        return x0_grid[:, 0]
    t = mx.clip(t_norm, 0.0, 1.0) * (n - 1)
    t0 = mx.clip(mx.floor(t).astype(mx.int32), 0, n - 2)
    t1 = t0 + 1
    # All frames in a chunk share the exact same scalar time t, so index directly!
    i0 = int(t0[0].item())
    i1 = int(t1[0].item())
    w1 = (t - t0.astype(mx.float32))[:, None, None, None]
    w0 = 1.0 - w1
    return w0 * x0_grid[:, i0] + w1 * x0_grid[:, i1]


def dx_policy_rollout(
    denoising_output: mx.array,
    x_t_start: mx.array,
    sigma_t_start: float,
    raw_t_start: float,
    raw_t_end: float,
    segment_size: float,
    total_substeps: int,
    shift: float,
    eps: float = 1e-6,
) -> mx.array:
    """Exact MLX port of upstream ``DXPolicy`` + ``policy_rollout_fm`` in fp32."""
    x_t = x_t_start.astype(mx.float32)
    out_fp32 = denoising_output.astype(mx.float32)

    sigma_src = mx.array(sigma_t_start, dtype=mx.float32)
    raw_src = _unwarp_t(sigma_src, shift)
    # Upstream parity asymmetry: clamp(min=0) inside DXPolicy (vs min=eps in sampler)
    raw_dst_policy = mx.maximum(raw_src - segment_size, 0.0)
    seg_policy = mx.maximum(raw_src - raw_dst_policy, eps)
    x0_grid = x_t[:, None, :, :, :] - sigma_src * out_fp32  # (T, n_grid, H, W, C)

    delta_raw_t = raw_t_start - raw_t_end
    num_substeps = max(1, int(round(delta_raw_t * total_substeps)))
    substep_size = delta_raw_t / num_substeps

    raw_t = raw_t_start
    sigma_t = sigma_t_start
    n = x0_grid.shape[1]

    # Precompute scalar schedule in fp32 (matches upstream per-token identical schedule)
    for _ in range(num_substeps):
        raw_t_arr = _unwarp_t(mx.array(sigma_t, dtype=mx.float32), shift)
        t_norm = float(((raw_t_arr - raw_dst_policy) / seg_policy).item())
        t_scaled = min(max(t_norm, 0.0), 1.0) * (n - 1)
        i0 = min(max(int(np.floor(t_scaled)), 0), n - 2)
        i1 = i0 + 1
        w1 = float(t_scaled - i0)
        w0 = 1.0 - w1
        x0 = w0 * x0_grid[:, i0] + w1 * x0_grid[:, i1]
        u = (x_t - x0) / max(sigma_t, eps)

        raw_t_minus = max(raw_t - substep_size, 0.0)
        sigma_t_minus = float(shift * raw_t_minus / (1.0 + (shift - 1.0) * raw_t_minus))
        x_t = x_t + u * (sigma_t_minus - sigma_t)
        raw_t = raw_t_minus
        sigma_t = sigma_t_minus

    mx.eval(x_t)
    return x_t


def piflow_denoise_chunk(
    latent: mx.array,
    dit: DiffusionTransformer3DS2VMLX,
    cond_branch: PrecomputedChunkBranch,
    uncond_branch: PrecomputedChunkBranch | None = None,
    *,
    num_steps: int = 16,
    scheduler_scale: float = 10.0,
    guidance_weight: float = 1.0,
    num_policy_substeps: int = 128,
    final_step_size_scale: float = 0.5,
    shift: float | None = None,
    eps: float = 1e-6,
    q_chunk_size: int = 0,
    sparse_attn_fn=None,
    progress_callback=None,
) -> mx.array:
    """Denoise one chunk in ``num_steps`` π-Flow DX segments (NFE == num_steps)."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    eff_shift = scheduler_scale if shift is None else shift
    raw_t_src = 1.0
    base_seg = 1.0 / (float(num_steps) - (1.0 - final_step_size_scale))
    use_cfg = abs(guidance_weight - 1.0) > _CFG_EPS

    x = latent.astype(mx.float32)
    for step_id in range(num_steps):
        is_final = step_id == num_steps - 1
        seg_size = base_seg * (final_step_size_scale if is_final else 1.0)
        # Upstream parity asymmetry: clamp(min=eps) here
        raw_t_dst = max(raw_t_src - seg_size, eps)
        sigma_t_src = float(eff_shift * raw_t_src / (1.0 + (eff_shift - 1.0) * raw_t_src))

        t_in = mx.array([sigma_t_src * 1000.0], dtype=mx.float32)
        grid = dit.forward_cached(
            x, t_in, cond_branch, q_chunk_size=q_chunk_size, sparse_attn_fn=sparse_attn_fn
        )
        if use_cfg:
            assert uncond_branch is not None
            uncond = dit.forward_cached(
                x, t_in, uncond_branch, q_chunk_size=q_chunk_size, sparse_attn_fn=sparse_attn_fn
            )
            grid = uncond + guidance_weight * (grid - uncond)

        x = dx_policy_rollout(
            denoising_output=grid,
            x_t_start=x,
            sigma_t_start=sigma_t_src,
            raw_t_start=raw_t_src,
            raw_t_end=raw_t_dst,
            segment_size=seg_size,
            total_substeps=num_policy_substeps,
            shift=eff_shift,
            eps=eps,
        )
        raw_t_src = raw_t_dst
        if progress_callback is not None:
            progress_callback()
    return x


def euler_denoise_chunk(
    latent: mx.array,
    dit: DiffusionTransformer3DS2VMLX,
    cond_branch: PrecomputedChunkBranch,
    uncond_branch: PrecomputedChunkBranch | None = None,
    *,
    num_steps: int = 50,
    guidance_weight: float = 3.0,
    scheduler_scale: float = 10.0,
    q_chunk_size: int = 0,
    sparse_attn_fn=None,
    magcache_enabled: bool = False,
    magcache_thresh: float = 0.06,
    progress_callback=None,
) -> mx.array:
    """Denoise one chunk with ``num_steps - 1`` Euler flow-matching updates.

    Optional ``magcache_enabled`` caches velocity residuals across smooth middle steps
    for ~1.8-2.2x speedup on 50-step base Euler configs.
    """
    # Match torch.linspace(1, 0, num_steps) in float32
    raw = np.linspace(1.0, 0.0, num_steps, dtype=np.float32)
    ts = (scheduler_scale * raw / (1.0 + (scheduler_scale - 1.0) * raw)).astype(np.float32)
    steps = np.diff(ts)

    use_cfg = abs(guidance_weight - 1.0) > _CFG_EPS
    x = latent.astype(mx.float32)

    prev_vel: mx.array | None = None
    prev_x: mx.array | None = None
    accum_drift = 0.0
    consecutive_skips = 0
    total_updates = len(steps)

    for idx, (timestep, step) in enumerate(zip(ts[:-1], steps, strict=True)):
        # Optional MagCache step skipping (only middle 15%-85% of trajectory, max 2 skips in a row)
        can_skip = (
            magcache_enabled
            and prev_vel is not None
            and prev_x is not None
            and int(0.15 * total_updates) <= idx < int(0.85 * total_updates)
            and consecutive_skips < 2
        )
        if can_skip:
            rel_delta = float(
                (mx.linalg.norm(x - prev_x) / mx.maximum(mx.linalg.norm(prev_x), 1e-6)).item()
            )
            if accum_drift + rel_delta < magcache_thresh:
                accum_drift += rel_delta
                consecutive_skips += 1
                prev_x = x
                x = x + float(step) * prev_vel
                mx.eval(x)
                if progress_callback is not None:
                    progress_callback()
                continue

        t_in = mx.array([float(timestep) * 1000.0], dtype=mx.float32)
        vel = dit.forward_cached(
            x, t_in, cond_branch, q_chunk_size=q_chunk_size, sparse_attn_fn=sparse_attn_fn
        ).astype(mx.float32)
        if use_cfg:
            assert uncond_branch is not None
            uncond = dit.forward_cached(
                x, t_in, uncond_branch, q_chunk_size=q_chunk_size, sparse_attn_fn=sparse_attn_fn
            ).astype(mx.float32)
            vel = uncond + guidance_weight * (vel - uncond)

        prev_x = x
        prev_vel = vel
        accum_drift = 0.0
        consecutive_skips = 0
        x = x + float(step) * vel
        mx.eval(x)
        if progress_callback is not None:
            progress_callback()
    return x
