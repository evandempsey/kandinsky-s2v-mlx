"""Verify real Kandinsky-S2V-1.0-Pro-distill (21B) ConvRot 4-bit on Apple Silicon MLX."""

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
    text_rope_pos,
    visual_rope_pos,
)
from kandinsky_s2v_mlx.config import load_config
from kandinsky_s2v_mlx.kernels.sparse_attn import make_s2v_nabla_attention
from kandinsky_s2v_mlx.models.dit import load_dit_mlx
from kandinsky_s2v_mlx.models.qwen_omni import S2VTextAudioEmbedderMLX
from kandinsky_s2v_mlx.models.vae_hunyuan import AutoencoderKLHunyuanVideoMLX
from kandinsky_s2v_mlx.weights import resolve_path


def main() -> None:
    cfg = load_config("configs/s2v_pro_distill.yaml")
    q4_path = Path("weights/s2v_pro_distill_q4_convrot.safetensors")
    ex_dir = Path("reference/kandinsky-s2v/dev/comfyui/example_inputs")
    img_path = ex_dir / "kandinsky_s2v_reference.png"
    wav_path = ex_dir / "kandinsky_s2v_speech.wav"
    res = (512, 512)

    print(f"[1/3] Encoding ref ({res}) + audio (cached prompt)...", flush=True)
    vae = AutoencoderKLHunyuanVideoMLX.from_pretrained(resolve_path(cfg.paths.vae), dtype=mx.float16)
    ref = crop_reference_latent(
        vae.encode_reference_frame(preprocess_reference_image(img_path, res)), cfg.dit.patch_size
    )
    mx.eval(ref)
    del vae
    mx.clear_cache()

    emb = S2VTextAudioEmbedderMLX(cfg.paths.qwen_omni, cfg.paths.clip, dtype=mx.bfloat16, prompt_cache=True)
    text_emb, pooled = emb.encode_text(cfg.generation.prompt)
    aud_chunk = split_audio_embeds(emb.encode_audio(load_speech_16k_padded(wav_path, 5.0)), 1)[0]
    mx.eval(text_emb, pooled, aud_chunk)
    del emb
    mx.clear_cache()

    print(f"[2/3] Loading Pro 21B ConvRot 4-bit ({q4_path}, strict=True)...", flush=True)
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    dit = load_dit_mlx(cfg.dit, str(q4_path), piflow_enabled=True, n_grid=cfg.piflow.n_grid, dtype=mx.bfloat16)
    t_load = time.perf_counter() - t0
    print(f"  Loaded Pro 21B Q4 ConvRot strictly in {t_load:.2f}s | peak={mx.get_peak_memory()/1024**3:.2f} GiB", flush=True)

    lat_h, lat_w = int(ref.shape[1]), int(ref.shape[2])
    duration = cfg.generation.latent_frames
    coefs = (cfg.dit.patch_proj1x_coef, cfg.dit.patch_proj2x_coef, cfg.dit.patch_proj4x_coef)
    memory = init_memory(cfg.dit.frame_buckets, coefs, cfg.dit.patch_size, lat_h, lat_w, cfg.dit.in_visual_dim)
    latent, _ = init_noise(duration, lat_h, lat_w, cfg.dit.in_visual_dim, cfg.dit.patch_size, mx.random.key(5))

    t0 = time.perf_counter()
    branch = dit.prepare_chunk_branch(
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
    print(
        f"  prepare_chunk_branch: {time.perf_counter()-t0:.2f}s | clean_tokens={branch.num_clean_tokens}",
        flush=True,
    )

    print("[3/3] Running 1 full Pro 21B Q4 ConvRot step (512x512, 32f, N=36736, NABLA keep=0.20)...", flush=True)
    sp_fn = make_s2v_nabla_attention(branch.num_clean_tokens, visual_keep_ratio=0.20)
    t_in = mx.array([900.0], dtype=mx.float32)
    t0 = time.perf_counter()
    out = dit.forward_cached(latent, t_in, branch, sparse_attn_fn=sp_fn)
    mx.eval(out)
    dt = time.perf_counter() - t0
    out_np = np.array(out.astype(mx.float32))
    print(
        f"  Pro 21B Q4 ConvRot (512x512 NABLA 0.20): {dt:.2f}s | shape={out.shape} | "
        f"finite={np.isfinite(out_np).all()} | max|out|={np.abs(out_np).max():.3f} | "
        f"peak={mx.get_peak_memory()/1024**3:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
