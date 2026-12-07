"""1D and 3D Rotary Position Embeddings (compact fp32 cos/sin tables)."""

from __future__ import annotations

import math

import mlx.core as mx


def get_freqs(dim: int, max_period: float = 10000.0) -> mx.array:
    return mx.exp(-math.log(max_period) * mx.arange(0, dim, dtype=mx.float32) / dim)


class RoPE1DMLX:
    """1D RoPE returning ``(cos, sin)`` of shape ``(S, 1, dim//2)`` in fp32."""

    def __init__(self, dim: int, max_pos: int = 1024, max_period: float = 10000.0):
        self.dim = dim
        self.max_pos = max_pos
        self.max_period = max_period
        freq = get_freqs(dim // 2, max_period)
        pos = mx.arange(max_pos, dtype=mx.float32)
        self.args = pos[:, None] * freq[None, :]  # (max_pos, dim//2)

    def __call__(self, pos: mx.array) -> tuple[mx.array, mx.array]:
        a = self.args[pos]  # (S, dim//2)
        return mx.cos(a)[:, None, :], mx.sin(a)[:, None, :]


class RoPE3DMLX:
    """3D RoPE with negative temporal axis for FramePack memory frames.

    Returns ``(cos, sin)`` of shape ``(T, H, W, 1, sum(axes_dims)//2)`` in fp32.
    """

    def __init__(
        self,
        axes_dims: tuple[int, int, int],
        max_pos: tuple[int, int, int] = (128, 128, 128),
        max_period: float = 10000.0,
    ):
        self.axes_dims = axes_dims
        self.max_pos = max_pos
        self.offsets_t = max_pos[0]

        self.args_tables: list[mx.array] = []
        for i, (adim, amax) in enumerate(zip(axes_dims, max_pos, strict=True)):
            freq = get_freqs(adim // 2, max_period)
            pos = mx.arange(-amax, amax, dtype=mx.float32) if i == 0 else mx.arange(amax, dtype=mx.float32)
            self.args_tables.append(pos[:, None] * freq[None, :])

    def __call__(
        self,
        shape: tuple[int, int, int],
        pos: list[mx.array],
        scale_factor: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> tuple[mx.array, mx.array]:
        t, h, w = shape
        args_t = self.args_tables[0][pos[0] + self.offsets_t] / scale_factor[0]
        args_h = self.args_tables[1][pos[1]] / scale_factor[1]
        args_w = self.args_tables[2][pos[2]] / scale_factor[2]

        bt = mx.broadcast_to(args_t[:, None, None, :], (t, h, w, args_t.shape[-1]))
        bh = mx.broadcast_to(args_h[None, :, None, :], (t, h, w, args_h.shape[-1]))
        bw = mx.broadcast_to(args_w[None, None, :, :], (t, h, w, args_w.shape[-1]))
        args = mx.concatenate([bt, bh, bw], axis=-1)  # (T, H, W, D//2)
        return mx.cos(args)[:, :, :, None, :], mx.sin(args)[:, :, :, None, :]
