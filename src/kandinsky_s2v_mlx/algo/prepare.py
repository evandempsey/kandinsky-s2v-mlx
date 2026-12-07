"""Reference-frame preprocessing, noise init, FramePack memory buffers, and RoPE grids."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import numpy as np
from PIL import Image

from ..models.dit import audio_group_lengths


def select_best_resolution(
    image_path: str | Path,
    allowed_resolutions: tuple[tuple[int, int], ...],
) -> tuple[int, int]:
    """Pick the ``(height, width)`` bucket closest in aspect ratio to the image."""
    with Image.open(image_path) as img:
        w, h = img.size
    aspect = w / h
    return min(allowed_resolutions, key=lambda res: abs(aspect - res[1] / res[0]))


def preprocess_reference_image(image_path: str | Path, resolution: tuple[int, int]) -> mx.array:
    """Resize to cover and center-crop to ``(target_h, target_w)`` -> ``(1, H, W, 3)`` in ``[-1, 1]``."""
    target_h, target_w = resolution
    with Image.open(image_path) as raw:
        img = raw.convert("RGB")
    scale = max(target_w / img.width, target_h / img.height)
    resized = img.resize(
        (round(img.width * scale), round(img.height * scale)),
        resample=Image.Resampling.BILINEAR,
    )
    left = round((resized.width - target_w) / 2)
    top = round((resized.height - target_h) / 2)
    cropped = resized.crop((left, top, left + target_w, top + target_h))
    arr = np.asarray(cropped, dtype=np.float32) / 127.5 - 1.0  # [-1, 1]
    return mx.array(arr)[None]  # (1, H, W, 3)


def _align(size: int, multiple: int) -> int:
    return (size // multiple) * multiple


def crop_reference_latent(ref: mx.array, patch_size: tuple[int, int, int]) -> mx.array:
    return ref[:, : _align(ref.shape[1], patch_size[1]), : _align(ref.shape[2], patch_size[2]), :]


def init_noise(
    duration: int,
    height: int,
    width: int,
    dim: int,
    patch_size: tuple[int, int, int],
    key: mx.array,
) -> tuple[mx.array, mx.array]:
    """Return ``(noise, next_key)`` shaped ``(T, H_aligned, W_aligned, C)`` in fp32."""
    key, subkey = mx.random.split(key)
    z = mx.random.normal(
        (duration, _align(height, patch_size[1]), _align(width, patch_size[2]), dim),
        dtype=mx.float32,
        key=subkey,
    )
    return z, key


def init_memory(
    frame_buckets: tuple[int, int, int],
    coefs: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    patch_size: tuple[int, int, int],
    height: int,
    width: int,
    dim: int,
) -> list[mx.array]:
    """Zero FramePack memory buffers for chunk 0 in ``[1x, 2x, 4x]`` order."""
    buffers = []
    for bucket, coef in zip(frame_buckets, coefs, strict=True):
        h_mult = patch_size[1] * coef[1]
        w_mult = patch_size[2] * coef[2]
        buffers.append(
            mx.zeros((bucket, _align(height, h_mult), _align(width, w_mult), dim), dtype=mx.float32)
        )
    return buffers


def roll_memory(
    latent: mx.array,
    frame_buckets: tuple[int, int, int],
    coefs: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    patch_size: tuple[int, int, int],
) -> list[mx.array]:
    """FramePack carry-over: slice tail of chunk into ``[1x, 2x, 4x]`` memory buffers."""
    height, width = latent.shape[1], latent.shape[2]
    needed = sum(frame_buckets)
    if latent.shape[0] < needed:
        raise ValueError(f"latent has {latent.shape[0]} frames, need >= {needed}")

    offsets = [0]
    for bucket in frame_buckets:
        offsets.append(offsets[-1] + bucket)

    buffers = []
    for i, coef in enumerate(coefs):
        start, stop = offsets[i + 1], offsets[i]
        window = latent[latent.shape[0] - start : latent.shape[0] - stop]
        h_mult = patch_size[1] * coef[1]
        w_mult = patch_size[2] * coef[2]
        buffers.append(window[:, : _align(height, h_mult), : _align(width, w_mult), :])
    return buffers


def visual_rope_pos(
    duration: int, height: int, width: int, patch_size: tuple[int, int, int]
) -> list[mx.array]:
    return [
        mx.arange(duration, dtype=mx.int32),
        mx.arange(height // patch_size[1], dtype=mx.int32),
        mx.arange(width // patch_size[2], dtype=mx.int32),
    ]


def ref_rope_pos(
    index_rope_ref_image: int, height: int, width: int, patch_size: tuple[int, int, int]
) -> list[mx.array]:
    return [
        mx.array([index_rope_ref_image], dtype=mx.int32),
        mx.arange(height // patch_size[1], dtype=mx.int32),
        mx.arange(width // patch_size[2], dtype=mx.int32),
    ]


def memory_rope_pos(
    memory: list[mx.array],
    frame_buckets: tuple[int, int, int],
    coefs: tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]],
    patch_size: tuple[int, int, int],
) -> list[list[mx.array]]:
    """RoPE positions for ``[proj1x, proj2x, proj4x]``."""
    bounds = [0]
    for bucket in frame_buckets:
        bounds.append(bounds[-1] + bucket)

    out = []
    for i, (buf, coef) in enumerate(zip(memory, coefs, strict=True)):
        start, stop = -bounds[i + 1], -bounds[i]
        h = buf.shape[1] // patch_size[1]
        w = buf.shape[2] // patch_size[2]
        out.append(
            [
                mx.arange(start, stop, coef[0], dtype=mx.int32),
                mx.arange(0, h, coef[1], dtype=mx.int32),
                mx.arange(0, w, coef[2], dtype=mx.int32),
            ]
        )
    return out


def text_rope_pos(num_text_tokens: int) -> mx.array:
    return mx.arange(num_text_tokens, dtype=mx.int32)


def audio_rope_pos(num_audio_tokens: int, duration: int) -> mx.array:
    lengths = audio_group_lengths(num_audio_tokens, duration)
    pos = []
    for frame_idx, count in enumerate(lengths):
        pos.extend([frame_idx] * count)
    return mx.array(pos, dtype=mx.int32)
