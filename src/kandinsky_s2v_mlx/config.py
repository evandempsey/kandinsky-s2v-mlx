"""Typed Pydantic v2 pipeline configuration (upstream-compatible + MLX knobs)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class _Cfg(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class PathsConfig(_Cfg):
    dit: str
    vae: str
    qwen_omni: str
    clip: str


class DiTConfig(_Cfg):
    in_visual_dim: int = 16
    out_visual_dim: int = 16
    in_text_dim: int = 3584
    in_text_dim2: int = 768
    in_audio_dim: int = 3584
    time_dim: int = 512
    patch_size: tuple[int, int, int] = (1, 2, 2)
    frame_buckets: tuple[int, int, int] = (2, 4, 24)
    enable_framepack: bool = True
    index_rope_ref_image: int = 40
    patch_proj1x_coef: tuple[int, int, int] = (1, 1, 1)
    patch_proj2x_coef: tuple[int, int, int] = (2, 2, 2)
    patch_proj4x_coef: tuple[int, int, int] = (4, 4, 4)
    model_dim: int = 1792
    ff_dim: int = 7168
    num_text_blocks: int = 2
    num_audio_blocks: int = 2
    num_visual_blocks: int = 32
    axes_dims: tuple[int, int, int] = (16, 24, 24)
    audio_inject_layers: tuple[int, ...] = ()
    text_rope_max_pos: int = 4096

    @field_validator(
        "patch_size",
        "frame_buckets",
        "patch_proj1x_coef",
        "patch_proj2x_coef",
        "patch_proj4x_coef",
        "axes_dims",
        "audio_inject_layers",
        mode="before",
    )
    @classmethod
    def _as_tuple(cls, v):
        return tuple(v)


class GenerationConfig(_Cfg):
    fps: int = 25
    latent_frames: int = 32
    allowed_resolutions: tuple[tuple[int, int], ...] = ((512, 512), (768, 512), (512, 768))
    num_steps: int = 50
    guidance_weight: float = 3.0
    scheduler_scale: float = 10.0
    scale_factor: tuple[float, float, float] = (1.0, 2.0, 2.0)
    seed: int = 5
    prompt: str
    negative_prompt: str = ""

    @field_validator("allowed_resolutions", mode="before")
    @classmethod
    def _as_resolutions(cls, v):
        return tuple(tuple(item) for item in v)

    @field_validator("scale_factor", mode="before")
    @classmethod
    def _as_tuple(cls, v):
        return tuple(v)


class PiFlowConfig(_Cfg):
    enabled: bool = False
    n_grid: int = Field(default=5, ge=2)
    num_policy_substeps: int = Field(default=128, ge=1)
    final_step_size_scale: float = Field(default=0.5, gt=0, le=1)
    shift: float | None = None
    eps: float = Field(default=1e-6, gt=0)


class TextConfig(_Cfg):
    clip_max_length: int = 77


class OffloadConfig(_Cfg):
    strategy: Literal["none", "module"] = "none"
    vae_tiling: bool = False


class AttentionConfig(_Cfg):
    engine: str = "auto"


class MLXConfig(_Cfg):
    """Apple Silicon / MLX-specific runtime optimization knobs."""

    dtype: Literal["auto", "float16", "bfloat16"] = "auto"
    attention_mode: Literal["dense", "nabla"] = "dense"
    nabla_cdf_thresh: float = Field(default=0.85, gt=0.0, le=1.0)
    nabla_block_size: int = 64
    q_chunk_size: int = 0  # 0 = auto (enabled for Pro / HD watchdog safety)
    use_metal_kernels: bool = True
    vae_temporal_tiling: bool = True
    vae_tile_latent_frames: int = 8
    vae_tile_latent_stride: int = 6
    vae_spatial_tiling: bool = False
    prompt_cache: bool = True
    thinker_quant_bits: Literal[0, 4, 8] = 0
    dit_quant_bits: Literal[0, 4, 8] = 0
    dit_convrot: bool = False
    magcache_enabled: bool = False
    magcache_thresh: float = 0.06
    keep_dit_resident: bool = True


class S2VPipelineConfig(_Cfg):
    paths: PathsConfig
    dit: DiTConfig = Field(default_factory=DiTConfig)
    generation: GenerationConfig
    piflow: PiFlowConfig = Field(default_factory=PiFlowConfig)
    text: TextConfig = Field(default_factory=TextConfig)
    offload: OffloadConfig = Field(default_factory=OffloadConfig)
    attention: AttentionConfig = Field(default_factory=AttentionConfig)
    mlx: MLXConfig = Field(default_factory=MLXConfig)

    @model_validator(mode="after")
    def _check_chunk_covers_memory(self) -> S2VPipelineConfig:
        needed = sum(self.dit.frame_buckets)
        if self.generation.latent_frames < needed:
            raise ValueError(
                f"generation.latent_frames={self.generation.latent_frames} < sum(frame_buckets)={needed}"
            )
        return self


def load_config(path: str | Path) -> S2VPipelineConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return S2VPipelineConfig.model_validate(raw)
