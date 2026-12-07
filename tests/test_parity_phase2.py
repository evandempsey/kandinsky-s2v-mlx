"""Phase-2 numerical parity tests: MLX S2V DiT (base & π-Flow), ChunkCache, and Samplers vs upstream PyTorch."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
import torch

# Import upstream reference implementation directly for exact parity verification
_UPSTREAM_SRC = Path(__file__).resolve().parents[1] / "reference" / "kandinsky-s2v" / "src"
if _UPSTREAM_SRC.is_dir() and str(_UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(_UPSTREAM_SRC))

from kandinsky_s2v.core.algo.denoise_loop import (  # noqa: E402
    ChunkContext,
    TextContext,
    denoise_chunk,
)
from kandinsky_s2v.core.algo.piflow_sampler import piflow_denoise_chunk as pt_piflow_denoise  # noqa: E402
from kandinsky_s2v.core.algo.prepare_latents import (  # noqa: E402
    init_memory as pt_init_memory,
)
from kandinsky_s2v.core.algo.prepare_latents import (
    roll_memory as pt_roll_memory,
)
from kandinsky_s2v.core.algo.prepare_ropes import (  # noqa: E402
    audio_rope_pos as pt_audio_rope_pos,
)
from kandinsky_s2v.core.algo.prepare_ropes import (
    memory_rope_pos as pt_memory_rope_pos,
)
from kandinsky_s2v.core.algo.prepare_ropes import (
    ref_rope_pos as pt_ref_rope_pos,
)
from kandinsky_s2v.core.algo.prepare_ropes import (
    text_rope_pos as pt_text_rope_pos,
)
from kandinsky_s2v.core.algo.prepare_ropes import (
    visual_rope_pos as pt_visual_rope_pos,
)
from kandinsky_s2v.core.components.dit import DiffusionTransformer3DS2V  # noqa: E402
from kandinsky_s2v.core.components.piflow_dit import PiFlowDiffusionTransformer3DS2V  # noqa: E402

from kandinsky_s2v_mlx.algo.prepare import (  # noqa: E402
    audio_rope_pos,
    init_memory,
    memory_rope_pos,
    ref_rope_pos,
    roll_memory,
    text_rope_pos,
    visual_rope_pos,
)
from kandinsky_s2v_mlx.algo.samplers import euler_denoise_chunk, piflow_denoise_chunk  # noqa: E402
from kandinsky_s2v_mlx.config import DiTConfig  # noqa: E402
from kandinsky_s2v_mlx.models.dit import (  # noqa: E402
    DiffusionTransformer3DS2VMLX,
    PiFlowDiffusionTransformer3DS2VMLX,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


def _make_tiny_cfg() -> DiTConfig:
    return DiTConfig(
        in_visual_dim=8,
        out_visual_dim=8,
        in_text_dim=32,
        in_text_dim2=16,
        in_audio_dim=32,
        time_dim=32,
        patch_size=(1, 2, 2),
        frame_buckets=(2, 2, 4),
        enable_framepack=True,
        index_rope_ref_image=40,
        patch_proj1x_coef=(1, 1, 1),
        patch_proj2x_coef=(2, 2, 2),
        patch_proj4x_coef=(4, 4, 4),
        model_dim=64,
        ff_dim=128,
        num_text_blocks=2,
        num_audio_blocks=2,
        num_visual_blocks=4,
        axes_dims=(8, 12, 12),  # head_dim = 32, num_heads = 2
        audio_inject_layers=(0, 2, 3),
        text_rope_max_pos=128,
    )


def _copy_dit_weights(pt_dit: torch.nn.Module, mlx_dit: DiffusionTransformer3DS2VMLX, dtype: mx.Dtype):
    from kandinsky_s2v_mlx.weights import FP32_KEY_PARTS

    weights = []
    for k, v in pt_dit.state_dict().items():
        target = mx.float32 if any(p in k for p in FP32_KEY_PARTS) else dtype
        weights.append((k, mx.array(v.detach().float().numpy()).astype(target)))
    mlx_dit.load_weights(weights, strict=True)
    mx.eval(mlx_dit.parameters())


def _build_test_inputs(cfg: DiTConfig, seed: int = 123):
    rng = np.random.default_rng(seed)
    duration, lat_h, lat_w = 8, 8, 8  # divisible by patch*4 = 8
    num_text = 11
    num_audio = 1 + (duration - 1) * 4  # 29 audio tokens (uneven split!)
    coefs = (cfg.patch_proj1x_coef, cfg.patch_proj2x_coef, cfg.patch_proj4x_coef)

    latent = rng.standard_normal((duration, lat_h, lat_w, cfg.in_visual_dim)).astype(np.float32)
    ref = rng.standard_normal((1, lat_h, lat_w, cfg.in_visual_dim)).astype(np.float32)
    prev_lat = rng.standard_normal((duration, lat_h, lat_w, cfg.in_visual_dim)).astype(np.float32)
    text = rng.standard_normal((num_text, cfg.in_text_dim)).astype(np.float32)
    null_text = rng.standard_normal((7, cfg.in_text_dim)).astype(np.float32)
    pooled = rng.standard_normal((1, cfg.in_text_dim2)).astype(np.float32)
    null_pooled = rng.standard_normal((1, cfg.in_text_dim2)).astype(np.float32)
    audio = rng.standard_normal((num_audio, cfg.in_audio_dim)).astype(np.float32)
    return {
        "duration": duration,
        "lat_h": lat_h,
        "lat_w": lat_w,
        "coefs": coefs,
        "latent": latent,
        "ref": ref,
        "prev_lat": prev_lat,
        "text": text,
        "null_text": null_text,
        "pooled": pooled,
        "null_pooled": null_pooled,
        "audio": audio,
        "scale_factor": (1.0, 2.0, 2.0),
    }


def test_memory_and_rope_pos_parity():
    cfg = _make_tiny_cfg()
    inp = _build_test_inputs(cfg)
    dev = torch.device("cpu")

    pt_mem0 = pt_init_memory(
        cfg.frame_buckets, inp["coefs"], cfg.patch_size, inp["lat_h"], inp["lat_w"], cfg.in_visual_dim, dev
    )
    mlx_mem0 = init_memory(
        cfg.frame_buckets, inp["coefs"], cfg.patch_size, inp["lat_h"], inp["lat_w"], cfg.in_visual_dim
    )
    for a, b in zip(mlx_mem0, pt_mem0, strict=True):
        assert np.array_equal(np.array(a), b.numpy())

    pt_mem1 = pt_roll_memory(torch.from_numpy(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    mlx_mem1 = roll_memory(mx.array(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    for a, b in zip(mlx_mem1, pt_mem1, strict=True):
        assert np.array_equal(np.array(a), b.numpy())

    pt_mpos = pt_memory_rope_pos(pt_mem1, cfg.frame_buckets, inp["coefs"], cfg.patch_size, dev)
    mlx_mpos = memory_rope_pos(mlx_mem1, cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    for ma, mb in zip(mlx_mpos, pt_mpos, strict=True):
        for ax_a, ax_b in zip(ma, mb, strict=True):
            assert np.array_equal(np.array(ax_a), ax_b.numpy())

    pt_apos = pt_audio_rope_pos(inp["audio"].shape[0], inp["duration"], dev)
    mlx_apos = audio_rope_pos(inp["audio"].shape[0], inp["duration"])
    assert np.array_equal(np.array(mlx_apos), pt_apos.numpy())


@pytest.mark.parametrize("dtype,tol", [(mx.float32, 1e-4), (mx.float16, 5e-3)])
def test_base_dit_forward_parity(dtype: mx.Dtype, tol: float):
    torch.manual_seed(10)
    cfg = _make_tiny_cfg()
    inp = _build_test_inputs(cfg)
    dev = torch.device("cpu")

    pt_dit = DiffusionTransformer3DS2V(**cfg.model_dump(), attention_engine="sdpa").eval()
    mlx_dit = DiffusionTransformer3DS2VMLX(cfg)
    _copy_dit_weights(pt_dit, mlx_dit, dtype)

    # Non-zero rolled memory exercises all 3 FramePack projections!
    pt_mem = pt_roll_memory(torch.from_numpy(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    mlx_mem = roll_memory(mx.array(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)

    pt_vpos = pt_visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size, dev)
    pt_rpos = pt_ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size, dev)
    pt_mpos = pt_memory_rope_pos(pt_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size, dev)
    pt_tpos = pt_text_rope_pos(inp["text"].shape[0], dev)
    pt_apos = pt_audio_rope_pos(inp["audio"].shape[0], inp["duration"], dev)

    with torch.no_grad():
        pt_out = pt_dit(
            torch.from_numpy(inp["latent"]),
            torch.from_numpy(inp["ref"]),
            pt_mem[2],
            pt_mem[1],
            pt_mem[0],
            torch.from_numpy(inp["text"]),
            torch.from_numpy(inp["audio"]),
            torch.from_numpy(inp["pooled"]),
            torch.tensor([700.0]),
            pt_vpos,
            pt_rpos,
            pt_mpos[2],
            pt_mpos[1],
            pt_mpos[0],
            pt_tpos,
            pt_apos,
            inp["scale_factor"],
            inp["duration"],
        ).numpy()

    mlx_vpos = visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size)
    mlx_rpos = ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size)
    mlx_mpos = memory_rope_pos(mlx_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    mlx_tpos = text_rope_pos(inp["text"].shape[0])
    mlx_apos = audio_rope_pos(inp["audio"].shape[0], inp["duration"])

    branch = mlx_dit.prepare_chunk_branch(
        latent_shape=(inp["duration"], inp["lat_h"], inp["lat_w"]),
        ref=mx.array(inp["ref"]),
        memory_proj4x=mlx_mem[2],
        memory_proj2x=mlx_mem[1],
        memory_proj1x=mlx_mem[0],
        text_embed=mx.array(inp["text"]),
        audio_embed=mx.array(inp["audio"]),
        pooled_text_embed=mx.array(inp["pooled"]),
        visual_rope_pos=mlx_vpos,
        ref_rope_pos=mlx_rpos,
        memory_rope_pos_proj4x=mlx_mpos[2],
        memory_rope_pos_proj2x=mlx_mpos[1],
        memory_rope_pos_proj1x=mlx_mpos[0],
        text_rope_pos=mlx_tpos,
        audio_rope_pos=mlx_apos,
        scale_factor=inp["scale_factor"],
        duration=inp["duration"],
    )
    mlx_out = mlx_dit.forward_cached(
        mx.array(inp["latent"]), mx.array([700.0], dtype=mx.float32), branch, eval_per_block=False
    )
    mx.eval(mlx_out)

    assert mlx_out.shape == pt_out.shape
    rel = _rel_l2(np.array(mlx_out), pt_out)
    assert rel < tol, f"Base DiT ({dtype}) rel L2 too high: {rel}"


def test_piflow_dit_and_sampler_parity():
    torch.manual_seed(20)
    cfg = _make_tiny_cfg()
    inp = _build_test_inputs(cfg, seed=99)
    dev = torch.device("cpu")

    pt_dit = PiFlowDiffusionTransformer3DS2V(n_grid=5, **cfg.model_dump(), attention_engine="sdpa").eval()
    mlx_dit = PiFlowDiffusionTransformer3DS2VMLX(cfg, n_grid=5)
    _copy_dit_weights(pt_dit, mlx_dit, mx.float32)

    pt_mem = pt_roll_memory(torch.from_numpy(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    mlx_mem = roll_memory(mx.array(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)

    pt_ctx = ChunkContext(
        ref=torch.from_numpy(inp["ref"]),
        memory=pt_mem,
        audio_embeds=torch.from_numpy(inp["audio"]),
        visual_rope_pos=pt_visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size, dev),
        ref_rope_pos=pt_ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size, dev),
        memory_rope_pos=pt_memory_rope_pos(pt_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size, dev),
        audio_rope_pos=pt_audio_rope_pos(inp["audio"].shape[0], inp["duration"], dev),
        duration=inp["duration"],
        scale_factor=inp["scale_factor"],
    )
    pt_tctx = TextContext(
        text_embeds=torch.from_numpy(inp["text"]),
        pooled_embed=torch.from_numpy(inp["pooled"]),
        rope_pos=pt_text_rope_pos(inp["text"].shape[0], dev),
    )

    pt_denoised = pt_piflow_denoise(
        torch.from_numpy(inp["latent"]),
        pt_dit,
        pt_ctx,
        pt_tctx,
        pt_tctx,
        num_steps=4,
        scheduler_scale=10.0,
        guidance_weight=1.0,
        num_policy_substeps=32,
        final_step_size_scale=0.5,
        shift=10.0,
        eps=1e-6,
    ).numpy()

    mlx_mpos = memory_rope_pos(mlx_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    branch = mlx_dit.prepare_chunk_branch(
        latent_shape=(inp["duration"], inp["lat_h"], inp["lat_w"]),
        ref=mx.array(inp["ref"]),
        memory_proj4x=mlx_mem[2],
        memory_proj2x=mlx_mem[1],
        memory_proj1x=mlx_mem[0],
        text_embed=mx.array(inp["text"]),
        audio_embed=mx.array(inp["audio"]),
        pooled_text_embed=mx.array(inp["pooled"]),
        visual_rope_pos=visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size),
        ref_rope_pos=ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size),
        memory_rope_pos_proj4x=mlx_mpos[2],
        memory_rope_pos_proj2x=mlx_mpos[1],
        memory_rope_pos_proj1x=mlx_mpos[0],
        text_rope_pos=text_rope_pos(inp["text"].shape[0]),
        audio_rope_pos=audio_rope_pos(inp["audio"].shape[0], inp["duration"]),
        scale_factor=inp["scale_factor"],
        duration=inp["duration"],
    )
    mlx_denoised = piflow_denoise_chunk(
        mx.array(inp["latent"]),
        mlx_dit,
        branch,
        num_steps=4,
        scheduler_scale=10.0,
        guidance_weight=1.0,
        num_policy_substeps=32,
        final_step_size_scale=0.5,
        shift=10.0,
        eps=1e-6,
    )
    mx.eval(mlx_denoised)

    rel = _rel_l2(np.array(mlx_denoised), pt_denoised)
    assert rel < 1e-4, f"π-Flow 4-step denoise rel L2 too high: {rel}"


def test_euler_cfg_sampler_parity():
    torch.manual_seed(30)
    cfg = _make_tiny_cfg()
    inp = _build_test_inputs(cfg, seed=77)
    dev = torch.device("cpu")

    pt_dit = DiffusionTransformer3DS2V(**cfg.model_dump(), attention_engine="sdpa").eval()
    mlx_dit = DiffusionTransformer3DS2VMLX(cfg)
    _copy_dit_weights(pt_dit, mlx_dit, mx.float32)

    pt_mem = pt_roll_memory(torch.from_numpy(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    mlx_mem = roll_memory(mx.array(inp["prev_lat"]), cfg.frame_buckets, inp["coefs"], cfg.patch_size)

    pt_ctx = ChunkContext(
        ref=torch.from_numpy(inp["ref"]),
        memory=pt_mem,
        audio_embeds=torch.from_numpy(inp["audio"]),
        visual_rope_pos=pt_visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size, dev),
        ref_rope_pos=pt_ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size, dev),
        memory_rope_pos=pt_memory_rope_pos(pt_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size, dev),
        audio_rope_pos=pt_audio_rope_pos(inp["audio"].shape[0], inp["duration"], dev),
        duration=inp["duration"],
        scale_factor=inp["scale_factor"],
    )
    pt_tctx = TextContext(
        text_embeds=torch.from_numpy(inp["text"]),
        pooled_embed=torch.from_numpy(inp["pooled"]),
        rope_pos=pt_text_rope_pos(inp["text"].shape[0], dev),
    )
    pt_nctx = TextContext(
        text_embeds=torch.from_numpy(inp["null_text"]),
        pooled_embed=torch.from_numpy(inp["null_pooled"]),
        rope_pos=pt_text_rope_pos(inp["null_text"].shape[0], dev),
    )

    pt_denoised = denoise_chunk(
        torch.from_numpy(inp["latent"]),
        pt_dit,
        pt_ctx,
        pt_tctx,
        pt_nctx,
        num_steps=4,
        guidance_weight=3.0,
        scheduler_scale=10.0,
    ).numpy()

    mlx_mpos = memory_rope_pos(mlx_mem, cfg.frame_buckets, inp["coefs"], cfg.patch_size)
    common = dict(
        latent_shape=(inp["duration"], inp["lat_h"], inp["lat_w"]),
        ref=mx.array(inp["ref"]),
        memory_proj4x=mlx_mem[2],
        memory_proj2x=mlx_mem[1],
        memory_proj1x=mlx_mem[0],
        visual_rope_pos=visual_rope_pos(inp["duration"], inp["lat_h"], inp["lat_w"], cfg.patch_size),
        ref_rope_pos=ref_rope_pos(cfg.index_rope_ref_image, inp["lat_h"], inp["lat_w"], cfg.patch_size),
        memory_rope_pos_proj4x=mlx_mpos[2],
        memory_rope_pos_proj2x=mlx_mpos[1],
        memory_rope_pos_proj1x=mlx_mpos[0],
        audio_rope_pos=audio_rope_pos(inp["audio"].shape[0], inp["duration"]),
        scale_factor=inp["scale_factor"],
        duration=inp["duration"],
    )
    cond_b = mlx_dit.prepare_chunk_branch(
        text_embed=mx.array(inp["text"]),
        audio_embed=mx.array(inp["audio"]),
        pooled_text_embed=mx.array(inp["pooled"]),
        text_rope_pos=text_rope_pos(inp["text"].shape[0]),
        **common,
    )
    uncond_b = mlx_dit.prepare_chunk_branch(
        text_embed=mx.array(inp["null_text"]),
        audio_embed=mx.zeros_like(mx.array(inp["audio"])),
        pooled_text_embed=mx.array(inp["null_pooled"]),
        text_rope_pos=text_rope_pos(inp["null_text"].shape[0]),
        **common,
    )
    mlx_denoised = euler_denoise_chunk(
        mx.array(inp["latent"]),
        mlx_dit,
        cond_b,
        uncond_b,
        num_steps=4,
        guidance_weight=3.0,
        scheduler_scale=10.0,
    )
    mx.eval(mlx_denoised)

    rel = _rel_l2(np.array(mlx_denoised), pt_denoised)
    assert rel < 1e-4, f"Euler CFG 4-step denoise rel L2 too high: {rel}"
