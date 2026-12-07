"""End-to-end staged MLX pipeline for Kandinsky S2V 1.0 (Lite & Pro, distilled & base)."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np
from tqdm import tqdm

from .algo.audio_io import (
    TEMPORAL_COMPRESSION_RATIO,
    audio_duration,
    chunk_duration_sec,
    load_speech_16k_padded,
    num_chunks_for,
    read_original_audio,
    split_audio_embeds,
)
from .algo.mux import mux_video_audio
from .algo.prepare import (
    audio_rope_pos,
    crop_reference_latent,
    init_memory,
    init_noise,
    memory_rope_pos,
    preprocess_reference_image,
    ref_rope_pos,
    roll_memory,
    select_best_resolution,
    text_rope_pos,
    visual_rope_pos,
)
from .algo.samplers import euler_denoise_chunk, piflow_denoise_chunk
from .config import S2VPipelineConfig, load_config
from .kernels.sparse_attn import make_s2v_nabla_attention
from .models.dit import DiffusionTransformer3DS2VMLX, load_dit_mlx
from .models.qwen_omni import S2VTextAudioEmbedderMLX
from .models.vae_hunyuan import AutoencoderKLHunyuanVideoMLX
from .weights import resolve_path

logger = logging.getLogger(__name__)


def _mlx_dtype(name: str) -> mx.Dtype:
    if name == "auto":
        # Kandinsky-S2V residual stream peaks at ~82,432 in mid blocks (> fp16 max 65,504),
        # so bfloat16 is required for DiT numerical stability across all Apple Silicon Macs.
        # (Post-norm Q/K/V inside self-attention still use fast fp16 MMA where beneficial.)
        return mx.bfloat16
    if name == "float16":
        return mx.float16
    if name == "bfloat16":
        return mx.bfloat16
    raise ValueError(f"Unsupported MLX dtype: {name!r}")


@dataclass
class S2VOutput:
    frames_thwc: np.ndarray  # (T, H, W, 3) uint8
    path: Path | None
    timings: dict[str, float]
    peak_memory_gib: float


class KandinskyS2VPipelineMLX:
    """Staged pure-MLX inference pipeline keeping peak GPU RAM well under 64 GB limits."""

    def __init__(self, cfg: S2VPipelineConfig):
        self.cfg = cfg
        self.dtype = _mlx_dtype(cfg.mlx.dtype)

    @property
    def _memory_coefs(self):
        d = self.cfg.dit
        return (d.patch_proj1x_coef, d.patch_proj2x_coef, d.patch_proj4x_coef)

    def __call__(
        self,
        audio: str | Path,
        image: str | Path,
        *,
        text: str | None = None,
        negative_text: str | None = None,
        num_steps: int | None = None,
        guidance_weight: float | None = None,
        scheduler_scale: float | None = None,
        seed: int | None = None,
        chunks: int | None = None,
        save_path: str | Path | None = None,
        show_progress: bool = True,
        dtype: str | None = None,
        attention_mode: str | None = None,
        nabla_keep_ratio: float | None = None,
        dit_quant_bits: int | None = None,
        dit_convrot: bool | None = None,
        thinker_quant_bits: int | None = None,
        magcache: bool | None = None,
        resolution_override: tuple[int, int] | None = None,
        dit_path_override: str | Path | None = None,
    ) -> S2VOutput:
        t_total_start = time.perf_counter()
        timings: dict[str, float] = {}
        mx.reset_peak_memory()

        gen = self.cfg.generation
        dit_cfg = self.cfg.dit
        mlx_cfg = self.cfg.mlx

        eff_dtype = _mlx_dtype(dtype) if dtype is not None else self.dtype
        eff_attn_mode = attention_mode if attention_mode is not None else mlx_cfg.attention_mode
        eff_keep_ratio = nabla_keep_ratio if nabla_keep_ratio is not None else (1.0 - mlx_cfg.nabla_cdf_thresh)
        eff_dit_q = dit_quant_bits if dit_quant_bits is not None else mlx_cfg.dit_quant_bits
        eff_dit_convrot = dit_convrot if dit_convrot is not None else mlx_cfg.dit_convrot
        eff_thinker_q = thinker_quant_bits if thinker_quant_bits is not None else mlx_cfg.thinker_quant_bits
        eff_magcache = magcache if magcache is not None else mlx_cfg.magcache_enabled

        text = gen.prompt if text is None else text
        negative_text = gen.negative_prompt if negative_text is None else negative_text
        num_steps = gen.num_steps if num_steps is None else num_steps
        guidance_weight = gen.guidance_weight if guidance_weight is None else guidance_weight
        scheduler_scale = gen.scheduler_scale if scheduler_scale is None else scheduler_scale
        seed = gen.seed if seed is None else seed

        use_cfg = abs(guidance_weight - 1.0) > 1e-6
        if self.cfg.piflow.enabled and use_cfg:
            raise ValueError("pi-Flow expects guidance_weight=1.0 (CFG is baked into the student)")

        duration = gen.latent_frames
        chunk_secs = chunk_duration_sec(duration, gen.fps, TEMPORAL_COMPRESSION_RATIO)
        track_secs = audio_duration(audio)
        needed = num_chunks_for(track_secs, chunk_secs)
        chunks = needed if chunks is None else chunks
        target_secs = chunks * chunk_secs

        resolution = (
            resolution_override
            if resolution_override is not None
            else select_best_resolution(image, gen.allowed_resolutions)
        )

        # ---- Stage 1: Reference frame VAE encode ----
        t0 = time.perf_counter()
        vae_path = resolve_path(self.cfg.paths.vae)
        vae = AutoencoderKLHunyuanVideoMLX.from_pretrained(vae_path, dtype=mx.float16)
        ref_img = preprocess_reference_image(image, resolution)
        ref_key = mx.random.key(seed)
        lat_h_full = resolution[0] // vae.cfg.spatial_compression_ratio
        lat_w_full = resolution[1] // vae.cfg.spatial_compression_ratio
        ref_noise = mx.random.normal(
            (1, 1, lat_h_full, lat_w_full, vae.cfg.latent_channels),
            dtype=mx.float32,
            key=ref_key,
        )
        ref = vae.encode_reference_frame(ref_img, sample_noise=ref_noise)
        ref = crop_reference_latent(ref, dit_cfg.patch_size)
        mx.eval(ref)
        lat_h, lat_w = int(ref.shape[1]), int(ref.shape[2])
        # Unload VAE before heavy encoders/DiT if Pro or low-RAM mode
        if dit_cfg.model_dim > 2048:
            del vae
            vae = None
            mx.clear_cache()
        timings["vae_encode_ref"] = time.perf_counter() - t0

        # ---- Stage 2: Qwen2.5-Omni + CLIP conditioning (with prompt disk cache!) ----
        t0 = time.perf_counter()
        embedder = S2VTextAudioEmbedderMLX(
            self.cfg.paths.qwen_omni,
            self.cfg.paths.clip,
            dtype=eff_dtype,
            clip_max_length=self.cfg.text.clip_max_length,
            thinker_quant_bits=eff_thinker_q,
            prompt_cache=mlx_cfg.prompt_cache,
        )
        if target_secs > embedder.max_audio_seconds + 0.01:
            raise ValueError(
                f"{chunks} chunks require {target_secs:.1f}s, "
                f"exceeding Qwen audio limit {embedder.max_audio_seconds:.1f}s"
            )
        text_embeds, pooled = embedder.encode_text(text)
        null_text_embeds = null_pooled = None
        if use_cfg:
            null_text_embeds, null_pooled = embedder.encode_text(negative_text)

        speech_16k = load_speech_16k_padded(audio, target_secs)
        audio_embeds = embedder.encode_audio(speech_16k)
        del embedder
        mx.clear_cache()
        timings["encode_text_audio"] = time.perf_counter() - t0

        audio_per_chunk = split_audio_embeds(audio_embeds, chunks)

        # ---- Stage 3: Load S2V DiT ----
        t0 = time.perf_counter()
        dit_path = str(dit_path_override) if dit_path_override is not None else resolve_path(self.cfg.paths.dit)
        dit: DiffusionTransformer3DS2VMLX | None = load_dit_mlx(
            dit_cfg,
            dit_path,
            piflow_enabled=self.cfg.piflow.enabled,
            n_grid=self.cfg.piflow.n_grid,
            dtype=eff_dtype,
            quant_bits=eff_dit_q,
            convrot=eff_dit_convrot,
        )
        timings["load_dit"] = time.perf_counter() - t0

        # ---- Stage 4: Autoregressive 5-second chunk loop ----
        memory = init_memory(
            dit_cfg.frame_buckets,
            self._memory_coefs,
            dit_cfg.patch_size,
            lat_h,
            lat_w,
            dit_cfg.in_visual_dim,
        )
        vis_pos = visual_rope_pos(duration, lat_h, lat_w, dit_cfg.patch_size)
        ref_pos = ref_rope_pos(dit_cfg.index_rope_ref_image, lat_h, lat_w, dit_cfg.patch_size)
        txt_pos = text_rope_pos(text_embeds.shape[0])
        null_txt_pos = text_rope_pos(null_text_embeds.shape[0]) if null_text_embeds is not None else None

        rng_key = mx.random.key(seed + 1000)
        steps_per_chunk = num_steps if self.cfg.piflow.enabled else num_steps - 1
        pbar = tqdm(total=chunks * steps_per_chunk, desc="s2v-mlx") if show_progress else None

        decoded_chunks: list[np.ndarray] = []
        timings["dit_denoise"] = 0.0
        timings["vae_decode"] = 0.0

        for idx in range(chunks):
            latent, rng_key = init_noise(
                duration, lat_h, lat_w, dit_cfg.in_visual_dim, dit_cfg.patch_size, rng_key
            )
            mem_pos = memory_rope_pos(memory, dit_cfg.frame_buckets, self._memory_coefs, dit_cfg.patch_size)
            aud_chunk = audio_per_chunk[idx]
            aud_pos = audio_rope_pos(aud_chunk.shape[0], duration)

            # Reload DiT if it was unloaded between Pro chunks
            if dit is None:
                dit = load_dit_mlx(
                    dit_cfg,
                    dit_path,
                    piflow_enabled=self.cfg.piflow.enabled,
                    n_grid=self.cfg.piflow.n_grid,
                    dtype=eff_dtype,
                    quant_bits=eff_dit_q,
                    convrot=eff_dit_convrot,
                )

            t_d0 = time.perf_counter()
            common_kw = dict(
                latent_shape=(duration, lat_h, lat_w),
                ref=ref,
                memory_proj4x=memory[2],
                memory_proj2x=memory[1],
                memory_proj1x=memory[0],
                visual_rope_pos=vis_pos,
                ref_rope_pos=ref_pos,
                memory_rope_pos_proj4x=mem_pos[2],
                memory_rope_pos_proj2x=mem_pos[1],
                memory_rope_pos_proj1x=mem_pos[0],
                audio_rope_pos=aud_pos,
                scale_factor=gen.scale_factor,
                duration=duration,
            )
            cond_branch = dit.prepare_chunk_branch(
                text_embed=text_embeds,
                audio_embed=aud_chunk,
                pooled_text_embed=pooled,
                text_rope_pos=txt_pos,
                **common_kw,
            )
            uncond_branch = None
            if use_cfg:
                assert null_text_embeds is not None and null_pooled is not None and null_txt_pos is not None
                uncond_branch = dit.prepare_chunk_branch(
                    text_embed=null_text_embeds,
                    audio_embed=mx.zeros_like(aud_chunk),
                    pooled_text_embed=null_pooled,
                    text_rope_pos=null_txt_pos,
                    **common_kw,
                )

            sparse_fn = None
            if eff_attn_mode == "nabla":
                sparse_fn = make_s2v_nabla_attention(
                    cond_branch.num_clean_tokens,
                    visual_keep_ratio=max(0.08, min(1.0, eff_keep_ratio)),
                    coarse_block=mlx_cfg.nabla_block_size,
                )

            cb = pbar.update if pbar is not None else None
            if self.cfg.piflow.enabled:
                latent = piflow_denoise_chunk(
                    latent,
                    dit,
                    cond_branch,
                    uncond_branch,
                    num_steps=num_steps,
                    scheduler_scale=scheduler_scale,
                    guidance_weight=guidance_weight,
                    num_policy_substeps=self.cfg.piflow.num_policy_substeps,
                    final_step_size_scale=self.cfg.piflow.final_step_size_scale,
                    shift=self.cfg.piflow.shift,
                    eps=self.cfg.piflow.eps,
                    q_chunk_size=mlx_cfg.q_chunk_size,
                    sparse_attn_fn=sparse_fn,
                    progress_callback=cb,
                )
            else:
                latent = euler_denoise_chunk(
                    latent,
                    dit,
                    cond_branch,
                    uncond_branch,
                    num_steps=num_steps,
                    guidance_weight=guidance_weight,
                    scheduler_scale=scheduler_scale,
                    q_chunk_size=mlx_cfg.q_chunk_size,
                    sparse_attn_fn=sparse_fn,
                    magcache_enabled=eff_magcache,
                    magcache_thresh=mlx_cfg.magcache_thresh,
                    progress_callback=cb,
                )

            del cond_branch, uncond_branch
            memory = roll_memory(latent, dit_cfg.frame_buckets, self._memory_coefs, dit_cfg.patch_size)
            mx.eval(latent, *memory)
            timings["dit_denoise"] += time.perf_counter() - t_d0

            # Free DiT before 3D VAE decode on the final chunk (or between Pro chunks when not
            # resident) so peak unified memory equals max(DiT, VAE) rather than DiT + VAE.
            if idx == chunks - 1 or (dit_cfg.model_dim > 2048 and not mlx_cfg.keep_dit_resident):
                del dit
                dit = None
            mx.clear_cache()

            # Stage 4b: Streaming temporal-only tiled 3D VAE decode (0 spatial seams!)
            t_v0 = time.perf_counter()
            if vae is None:
                vae = AutoencoderKLHunyuanVideoMLX.from_pretrained(vae_path, dtype=mx.float16)
            frames_u8 = vae.decode_temporal_tiled(
                latent,
                tile_sample_min_frames=mlx_cfg.vae_tile_latent_frames * TEMPORAL_COMPRESSION_RATIO,
                tile_sample_stride_frames=mlx_cfg.vae_tile_latent_stride * TEMPORAL_COMPRESSION_RATIO,
                to_uint8_cpu=True,
            )
            assert isinstance(frames_u8, np.ndarray)
            decoded_chunks.append(frames_u8)
            timings["vae_decode"] += time.perf_counter() - t_v0
            mx.clear_cache()

        if pbar is not None:
            pbar.close()

        frames = np.concatenate(decoded_chunks, axis=0)
        keep = min(frames.shape[0], int(track_secs * gen.fps))
        frames = frames[:keep]

        out_path: Path | None = None
        if save_path is not None:
            t_m0 = time.perf_counter()
            orig_audio, orig_sr = read_original_audio(audio)
            orig_audio = orig_audio[: int(frames.shape[0] / gen.fps * orig_sr)]
            out_path = mux_video_audio(
                frames, orig_audio, save_path, fps=gen.fps, audio_sample_rate=orig_sr
            )
            timings["mux"] = time.perf_counter() - t_m0

        timings["total"] = time.perf_counter() - t_total_start
        peak_gib = mx.get_peak_memory() / 1024**3
        return S2VOutput(frames_thwc=frames, path=out_path, timings=timings, peak_memory_gib=peak_gib)


def get_s2v_pipeline(config_path: str | Path) -> KandinskyS2VPipelineMLX:
    return KandinskyS2VPipelineMLX(load_config(config_path))
