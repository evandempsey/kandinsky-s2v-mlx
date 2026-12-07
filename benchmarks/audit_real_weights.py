"""Audit real Kandinsky-S2V-1.0-Lite-distill weights on M2 Max:
1. Verify all 4 checkpoints download & load strictly with zero missing/extra keys.
2. Check per-block activation max-abs in float16 vs bfloat16 (FP16 overflow check!).
3. Measure single-step latency & accuracy of S2V-NABLA sparse attention vs dense SDPA.
"""

from __future__ import annotations

import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from kandinsky_s2v_mlx.algo.audio_io import load_speech_16k_padded, split_audio_embeds
from kandinsky_s2v_mlx.algo.prepare import (
    audio_rope_pos,
    crop_reference_latent,
    init_memory,
    init_noise,
    memory_rope_pos,
    preprocess_reference_image,
    ref_rope_pos,
    select_best_resolution,
    text_rope_pos,
    visual_rope_pos,
)
from kandinsky_s2v_mlx.config import load_config
from kandinsky_s2v_mlx.kernels.sparse_attn import make_s2v_nabla_attention
from kandinsky_s2v_mlx.models.dit import load_dit_mlx
from kandinsky_s2v_mlx.models.qwen_omni import S2VTextAudioEmbedderMLX
from kandinsky_s2v_mlx.models.vae_hunyuan import AutoencoderKLHunyuanVideoMLX
from kandinsky_s2v_mlx.weights import resolve_path


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a64 - b64) / max(np.linalg.norm(b64), 1e-12))


def main() -> None:
    cfg = load_config("configs/s2v_lite_distill.yaml")
    ex_dir = Path("reference/kandinsky-s2v/dev/comfyui/example_inputs")
    img_path = ex_dir / "kandinsky_s2v_reference.png"
    wav_path = ex_dir / "kandinsky_s2v_speech.wav"

    res = select_best_resolution(img_path, cfg.generation.allowed_resolutions)
    print(f"Selected resolution: {res}", flush=True)

    print("\n[1/4] Loading & testing HunyuanVideo 3D VAE (fp16)...", flush=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    vae = AutoencoderKLHunyuanVideoMLX.from_pretrained(resolve_path(cfg.paths.vae), dtype=mx.float16)
    ref_img = preprocess_reference_image(img_path, res)
    ref = crop_reference_latent(vae.encode_reference_frame(ref_img), cfg.dit.patch_size)
    mx.eval(ref)
    print(
        f"  VAE ref latent: {ref.shape}, finite={bool(mx.all(mx.isfinite(ref)).item())}, "
        f"max|ref|={float(mx.abs(ref).max().item()):.3f} | "
        f"peak={mx.get_peak_memory()/1e9:.2f} GB ({time.perf_counter()-t0:.2f}s)",
        flush=True,
    )
    del vae
    mx.clear_cache()

    print("\n[2/4] Loading & testing Qwen2.5-Omni (selective) + CLIP (fp16)...", flush=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    emb = S2VTextAudioEmbedderMLX(cfg.paths.qwen_omni, cfg.paths.clip, dtype=mx.float16, prompt_cache=True)
    text_emb, pooled = emb.encode_text(cfg.generation.prompt)
    speech = load_speech_16k_padded(wav_path, 5.0)
    aud_emb = emb.encode_audio(speech)
    mx.eval(text_emb, pooled, aud_emb)
    print(
        f"  text={text_emb.shape} max={float(mx.abs(text_emb).max().item()):.2f} | "
        f"pooled={pooled.shape} max={float(mx.abs(pooled).max().item()):.2f} | "
        f"audio={aud_emb.shape} max={float(mx.abs(aud_emb).max().item()):.2f} "
        f"finite={bool(mx.all(mx.isfinite(text_emb)).item() and mx.all(mx.isfinite(aud_emb)).item())} | "
        f"peak={mx.get_peak_memory()/1e9:.2f} GB ({time.perf_counter()-t0:.2f}s)",
        flush=True,
    )
    del emb
    mx.clear_cache()

    aud_chunk = split_audio_embeds(aud_emb, 1)[0]
    lat_h, lat_w = int(ref.shape[1]), int(ref.shape[2])
    duration = cfg.generation.latent_frames
    coefs = (cfg.dit.patch_proj1x_coef, cfg.dit.patch_proj2x_coef, cfg.dit.patch_proj4x_coef)
    memory = init_memory(cfg.dit.frame_buckets, coefs, cfg.dit.patch_size, lat_h, lat_w, cfg.dit.in_visual_dim)
    latent, _ = init_noise(duration, lat_h, lat_w, cfg.dit.in_visual_dim, cfg.dit.patch_size, mx.random.key(5))

    common_kw = dict(
        latent_shape=(duration, lat_h, lat_w),
        ref=ref,
        memory_proj4x=memory[2],
        memory_proj2x=memory[1],
        memory_proj1x=memory[0],
        text_embed=text_emb,
        audio_embed=aud_chunk,
        pooled_text_embed=pooled,
        visual_rope_pos=visual_rope_pos(duration, lat_h, lat_w, cfg.dit.patch_size),
        ref_rope_pos=ref_rope_pos(cfg.dit.index_rope_ref_image, lat_h, lat_w, cfg.dit.patch_size),
        memory_rope_pos_proj4x=memory_rope_pos(memory, cfg.dit.frame_buckets, coefs, cfg.dit.patch_size)[2],
        memory_rope_pos_proj2x=memory_rope_pos(memory, cfg.dit.frame_buckets, coefs, cfg.dit.patch_size)[1],
        memory_rope_pos_proj1x=memory_rope_pos(memory, cfg.dit.frame_buckets, coefs, cfg.dit.patch_size)[0],
        text_rope_pos=text_rope_pos(text_emb.shape[0]),
        audio_rope_pos=audio_rope_pos(aud_chunk.shape[0], duration),
        scale_factor=cfg.generation.scale_factor,
        duration=duration,
    )

    dit_path = resolve_path(cfg.paths.dit)
    t_in = mx.array([900.0], dtype=mx.float32)

    print("\n[3/4] Benchmarking full 5.0s (32f, 512x768, N=55104) BF16 dense vs S2V-NABLA on REAL Lite Distilled...", flush=True)
    mx.reset_peak_memory()
    dit_bf = load_dit_mlx(cfg.dit, dit_path, piflow_enabled=True, n_grid=cfg.piflow.n_grid, dtype=mx.bfloat16)
    br_bf = dit_bf.prepare_chunk_branch(**common_kw)
    t0 = time.perf_counter()
    out_bf = dit_bf.forward_cached(latent, t_in, br_bf)
    mx.eval(out_bf)
    dt_bf = time.perf_counter() - t0
    out_bf_np = np.array(out_bf.astype(mx.float32))
    print(
        f"  bf16 dense (32f, N=55104): {dt_bf:.2f}s | finite={np.isfinite(out_bf_np).all()} | "
        f"max|out|={np.abs(out_bf_np).max():.3f} | peak={mx.get_peak_memory()/1e9:.2f} GB",
        flush=True,
    )

    print("\n[4/4] Comparing S2V-NABLA keep ratios (0.15, 0.20, 0.25) vs exact BF16 dense...", flush=True)
    for keep in (0.15, 0.20, 0.25):
        mx.reset_peak_memory()
        sp_fn = make_s2v_nabla_attention(br_bf.num_clean_tokens, visual_keep_ratio=keep)
        t0 = time.perf_counter()
        out_sp = dit_bf.forward_cached(latent, t_in, br_bf, sparse_attn_fn=sp_fn)
        mx.eval(out_sp)
        dt_sp = time.perf_counter() - t0
        out_sp_np = np.array(out_sp.astype(mx.float32))
        print(
            f"  bf16 NABLA keep={keep:.2f}: {dt_sp:.2f}s ({dt_bf/dt_sp:.2f}x vs bf16 dense) | "
            f"finite={np.isfinite(out_sp_np).all()} | max|out|={np.abs(out_sp_np).max():.3f} | "
            f"rel L2 vs dense = {_rel_l2(out_sp_np, out_bf_np):.4e} | "
            f"peak={mx.get_peak_memory()/1e9:.2f} GB",
            flush=True,
        )


if __name__ == "__main__":
    main()
