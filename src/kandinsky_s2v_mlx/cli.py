"""CLI entry point for Kandinsky S2V 1.0 on Apple Silicon MLX."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import cyclopts

from .pipeline import get_s2v_pipeline

app = cyclopts.App(name="kandy-s2v-mlx", help="Kandinsky S2V 1.0 Speech-to-Video on Apple Silicon MLX")


@app.command
def generate(
    *,
    config: Annotated[Path, cyclopts.Parameter(help="Path to YAML config (e.g. configs/s2v_lite_distill.yaml)")],
    audio: Annotated[Path, cyclopts.Parameter(help="Driving speech audio file (.wav/.mp3/.flac)")],
    image: Annotated[Path, cyclopts.Parameter(help="Reference frame image (.png/.jpg)")],
    out: Annotated[Path, cyclopts.Parameter(help="Output MP4 video path")],
    prompt: str | None = None,
    negative: str | None = None,
    steps: int | None = None,
    guidance: float | None = None,
    seed: int | None = None,
    chunks: int | None = None,
    dtype: str | None = None,
    attn: Annotated[str | None, cyclopts.Parameter(help="Attention mode: 'dense' or 'nabla'")] = None,
    nabla_keep: Annotated[
        float | None, cyclopts.Parameter(help="Fraction of visual blocks kept in NABLA sparse attention (e.g. 0.20)")
    ] = None,
    dit_quant: Annotated[int | None, cyclopts.Parameter(help="DiT quantization bits (0, 8, or 4)")] = None,
    convrot: Annotated[bool | None, cyclopts.Parameter(help="Use Hadamard ConvRot pre-rotation for 4-bit DiT")] = None,
    thinker_quant: Annotated[int | None, cyclopts.Parameter(help="Qwen Thinker quant bits (0, 4, or 8)")] = None,
    magcache: bool | None = None,
    height: int | None = None,
    width: int | None = None,
    dit_path: Annotated[
        Path | None, cyclopts.Parameter(help="Override DiT .safetensors path (e.g. pre-quantized)")
    ] = None,
) -> None:
    """Generate a lip-synced full-body avatar video from a reference frame and speech track."""
    pipe = get_s2v_pipeline(config)
    res_override = (height, width) if (height is not None and width is not None) else None
    result = pipe(
        audio=audio,
        image=image,
        text=prompt,
        negative_text=negative,
        num_steps=steps,
        guidance_weight=guidance,
        seed=seed,
        chunks=chunks,
        save_path=out,
        show_progress=True,
        dtype=dtype,
        attention_mode=attn,
        nabla_keep_ratio=nabla_keep,
        dit_quant_bits=dit_quant,
        dit_convrot=convrot,
        thinker_quant_bits=thinker_quant,
        magcache=magcache,
        resolution_override=res_override,
        dit_path_override=dit_path,
    )
    t = result.timings
    dur = result.frames_thwc.shape[0] / pipe.cfg.generation.fps
    print(f"\nSaved {result.path} ({result.frames_thwc.shape[0]} frames, {dur:.2f}s @ {pipe.cfg.generation.fps}fps)")
    print(f"Peak MLX GPU memory: {result.peak_memory_gib:.2f} GiB")
    for k, v in t.items():
        print(f"  {k:<20}: {v:7.2f} s")


@app.command
def convert(
    *,
    config: Annotated[Path, cyclopts.Parameter(help="Path to YAML config (e.g. configs/s2v_pro_distill.yaml)")],
    out: Annotated[Path, cyclopts.Parameter(help="Output quantized .safetensors path")],
    bits: Annotated[int, cyclopts.Parameter(help="Quantization bits: 8 or 4")] = 4,
    convrot: Annotated[bool, cyclopts.Parameter(help="Apply Hadamard H_256 ConvRot pre-rotation")] = True,
    dtype: Annotated[str, cyclopts.Parameter(help="Base compute dtype: bfloat16 or float16")] = "bfloat16",
) -> None:
    """Offline-quantize an S2V DiT checkpoint (e.g. Pro 21B -> 21 GiB int8 or 11.5 GiB ConvRot int4)."""
    import mlx.core as mx

    from .config import load_config
    from .models.dit import load_dit_mlx
    from .models.quant import save_quantized_dit
    from .weights import resolve_path

    cfg = load_config(config)
    mlx_dtype = mx.float16 if dtype == "float16" else mx.bfloat16
    src_path = resolve_path(cfg.paths.dit)
    print(f"Loading & quantizing {src_path} -> {bits}-bit (convrot={convrot}, base={dtype})...")
    dit = load_dit_mlx(
        cfg.dit,
        src_path,
        piflow_enabled=cfg.piflow.enabled,
        n_grid=cfg.piflow.n_grid,
        dtype=mlx_dtype,
        quant_bits=bits,
        convrot=convrot,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    save_quantized_dit(dit, str(out), bits=bits, group_size=64, convrot=convrot)
    size_gib = out.stat().st_size / 1024**3
    print(f"Saved quantized checkpoint to {out} ({size_gib:.2f} GiB)")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
