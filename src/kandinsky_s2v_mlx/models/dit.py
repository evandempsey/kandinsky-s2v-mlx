"""Pure-MLX Kandinsky S2V 1.0 Diffusion Transformer (Lite 2B & Pro 21B, base & π-Flow).

Preserves exact upstream module/parameter names so published ``.safetensors`` load
directly without key remapping, while applying Apple Silicon optimizations:
- Native float16 heavy GEMMs & SDPA with strict fp32 carve-outs (time_embeddings,
  all LayerNorm/RMSNorm, AdaLN modulation, 3D/1D RoPE).
- ChunkCache: computes audio_transformer_blocks, per-layer audio K/V projections,
  RoPE tables, ref_embed, memory_embed, and clean-row AdaLN modulations ONCE per chunk.
- Contiguous 2-segment split AdaLN & gated residual (eliminates 192 massive index_selects/step).
- Per-block ``mx.eval`` + watchdog-safe Q-chunking for dense attention.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn

from ..config import DiTConfig
from ..kernels.metal_ops import (
    apply_gate_sum_single,
    apply_scale_shift_norm_single,
    apply_split_gate_sum,
    apply_split_scale_shift_norm,
    fused_qknorm_rope,
    rms_norm_fp32,
)
from ..kernels.sparse_attn import dense_attention, frame_aligned_audio_attention
from ..weights import FP32_KEY_PARTS, eval_weights_chunked
from .rope import RoPE1DMLX, RoPE3DMLX

_MIN_DURATION = 2


def audio_group_lengths(num_audio_tokens: int, duration: int) -> list[int]:
    """First latent frame gets 1 audio token; remaining frames split the rest evenly."""
    if duration < _MIN_DURATION:
        raise ValueError(f"duration must be >= {_MIN_DURATION}, got {duration}")
    if num_audio_tokens < duration:
        raise ValueError(f"{num_audio_tokens} audio tokens cannot cover {duration} latent frames")
    rest = num_audio_tokens - 1
    bounds = [rest * i // (duration - 1) for i in range(duration)]
    return [1] + [b - a for a, b in zip(bounds[:-1], bounds[1:], strict=True)]


def build_audio_group_gather(num_audio_tokens: int, duration: int) -> tuple[mx.array, mx.array]:
    """Static gather indices ``(duration, max_len)`` and additive mask ``(duration, 1, 1, max_len)``."""
    lengths = audio_group_lengths(num_audio_tokens, duration)
    max_len = max(lengths)
    starts = [sum(lengths[:i]) for i in range(duration)]
    idx_rows = []
    mask_rows = []
    for st, ln in zip(starts, lengths, strict=True):
        # Clamp padded indices to valid range [0, num_audio_tokens - 1]
        idx_rows.append([min(st + p, num_audio_tokens - 1) for p in range(max_len)])
        mask_rows.append([0.0 if p < ln else -1e9 for p in range(max_len)])
    return (
        mx.array(idx_rows, dtype=mx.int32),
        mx.array(mask_rows, dtype=mx.float32)[:, None, None, :],
    )


class TimeEmbeddings(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, max_period: float = 10000.0):
        super().__init__()
        self.model_dim = model_dim
        self._freqs = mx.exp(
            -math.log(max_period) * mx.arange(0, model_dim // 2, dtype=mx.float32) / (model_dim // 2)
        )
        self.in_layer = nn.Linear(model_dim, time_dim, bias=True)
        self.out_layer = nn.Linear(time_dim, time_dim, bias=True)

    def __call__(self, time: mx.array) -> mx.array:
        args = time.astype(mx.float32)[:, None] * self._freqs[None, :]
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1)
        return self.out_layer(nn.silu(self.in_layer(emb)))


class GeneralEmbeddings(nn.Module):
    def __init__(self, dim: int, model_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, model_dim, bias=True)
        self.norm = nn.LayerNorm(model_dim, eps=1e-5, affine=True)

    def __call__(self, embed: mx.array) -> mx.array:
        x = self.in_layer(embed)
        orig_dtype = x.dtype
        return mx.fast.layer_norm(
            x.astype(mx.float32),
            self.norm.weight.astype(mx.float32),
            self.norm.bias.astype(mx.float32),
            1e-5,
        ).astype(orig_dtype)


class VisualEmbeddings(nn.Module):
    def __init__(self, visual_dim: int, model_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        self.patch_size = patch_size
        self.in_layer = nn.Linear(math.prod(patch_size) * visual_dim, model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        """``(T, H, W, C)`` -> ``(T/p0, H/p1, W/p2, model_dim)``."""
        t, h, w, c = x.shape
        p0, p1, p2 = self.patch_size
        x = (
            x.reshape(t // p0, p0, h // p1, p1, w // p2, p2, c)
            .transpose(0, 2, 4, 1, 3, 5, 6)
            .reshape(t // p0, h // p1, w // p2, p0 * p1 * p2 * c)
        )
        return self.in_layer(x)


class Modulation(nn.Module):
    def __init__(self, time_dim: int, model_dim: int, num_params: int):
        super().__init__()
        self.out_layer = nn.Linear(time_dim, num_params * model_dim, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        # Runs in fp32 for AdaLN precision parity (weights may be fp16/bf16 or fp32)
        w = self.out_layer.weight.astype(mx.float32)
        b = self.out_layer.bias.astype(mx.float32) if self.out_layer.bias is not None else None
        h = nn.silu(x.astype(mx.float32)) @ w.T
        return h + b if b is not None else h


class FeedForward(nn.Module):
    def __init__(self, dim: int, ff_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(dim, ff_dim, bias=False)
        self.out_layer = nn.Linear(ff_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.out_layer(nn.gelu(self.in_layer(x)))


class _QKVAttention(nn.Module):
    def __init__(self, num_channels: int, head_dim: int):
        super().__init__()
        if num_channels % head_dim != 0:
            raise ValueError(f"num_channels={num_channels} not divisible by head_dim={head_dim}")
        self.num_heads = num_channels // head_dim
        self.head_dim = head_dim

        self.to_query = nn.Linear(num_channels, num_channels, bias=True)
        self.to_key = nn.Linear(num_channels, num_channels, bias=True)
        self.to_value = nn.Linear(num_channels, num_channels, bias=True)
        self.query_norm = nn.RMSNorm(head_dim)
        self.key_norm = nn.RMSNorm(head_dim)
        self.out_layer = nn.Linear(num_channels, num_channels, bias=True)


class MultiheadSelfAttention(_QKVAttention):
    def __call__(
        self,
        x: mx.array,
        rope_cos: mx.array,
        rope_sin: mx.array,
        *,
        q_chunk_size: int = 0,
        sparse_attn_fn=None,
    ) -> mx.array:
        s = x.shape[0]
        q = self.to_query(x).reshape(s, self.num_heads, self.head_dim)
        k = self.to_key(x).reshape(s, self.num_heads, self.head_dim)
        v = self.to_value(x).reshape(s, self.num_heads, self.head_dim)

        q = fused_qknorm_rope(q, self.query_norm.weight, rope_cos, rope_sin)
        k = fused_qknorm_rope(k, self.key_norm.weight, rope_cos, rope_sin)

        if sparse_attn_fn is not None:
            out = sparse_attn_fn(q, k, v)
        else:
            out = dense_attention(q, k, v, q_chunk_size=q_chunk_size)
        return self.out_layer(out.reshape(s, -1))


class MultiheadCrossAttention(_QKVAttention):
    def project_audio_kv(
        self,
        audio_embed: mx.array,
        gather_idx: mx.array,
    ) -> tuple[mx.array, mx.array]:
        """Precompute grouped ``(duration, H, max_audio, D)`` K/V once per chunk."""
        s_a = audio_embed.shape[0]
        k = self.to_key(audio_embed).reshape(s_a, self.num_heads, self.head_dim)
        v = self.to_value(audio_embed).reshape(s_a, self.num_heads, self.head_dim)
        k = rms_norm_fp32(k, self.key_norm.weight)

        # Gather into (duration, max_len, H, D) -> transpose to (duration, H, max_len, D)
        k_g = k[gather_idx].transpose(0, 2, 1, 3)
        v_g = v[gather_idx].transpose(0, 2, 1, 3)
        return k_g, v_g

    def forward_dense(self, x: mx.array, cond: mx.array) -> mx.array:
        s_x, s_c = x.shape[0], cond.shape[0]
        q = self.to_query(x).reshape(s_x, self.num_heads, self.head_dim)
        k = self.to_key(cond).reshape(s_c, self.num_heads, self.head_dim)
        v = self.to_value(cond).reshape(s_c, self.num_heads, self.head_dim)
        q = rms_norm_fp32(q, self.query_norm.weight)
        k = rms_norm_fp32(k, self.key_norm.weight)
        out = dense_attention(q, k, v)
        return self.out_layer(out.reshape(s_x, -1))

    def forward_audio_cached(
        self,
        x_vis: mx.array,
        k_audio_grouped: mx.array,
        v_audio_grouped: mx.array,
        audio_mask: mx.array,
        duration: int,
    ) -> mx.array:
        s_x = x_vis.shape[0]
        q = self.to_query(x_vis).reshape(s_x, self.num_heads, self.head_dim)
        q = rms_norm_fp32(q, self.query_norm.weight)
        out = frame_aligned_audio_attention(q, k_audio_grouped, v_audio_grouped, audio_mask, duration)
        return self.out_layer(out.reshape(s_x, -1))


class TransformerTextEncoderBlock(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, ff_dim: int, head_dim: int):
        super().__init__()
        self.text_modulation = Modulation(time_dim, model_dim, 6)
        self.self_attention = MultiheadSelfAttention(model_dim, head_dim)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def __call__(self, x: mx.array, time_embed: mx.array, rope_cos: mx.array, rope_sin: mx.array) -> mx.array:
        sa_p, ff_p = mx.split(self.text_modulation(time_embed), 2, axis=-1)
        shift, scale, gate = mx.split(sa_p, 3, axis=-1)
        out = apply_scale_shift_norm_single(x, scale[0], shift[0])
        out = self.self_attention(out, rope_cos, rope_sin)
        x = apply_gate_sum_single(x, out, gate[0])

        shift, scale, gate = mx.split(ff_p, 3, axis=-1)
        out = apply_scale_shift_norm_single(x, scale[0], shift[0])
        out = self.feed_forward(out)
        return apply_gate_sum_single(x, out, gate[0])


class TransformerAudioEncoderBlock(nn.Module):
    """Time-independent pre-norm transformer block (computed ONCE per chunk!)."""

    def __init__(self, model_dim: int, ff_dim: int, head_dim: int):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(model_dim, eps=1e-5, affine=True)
        self.self_attention = MultiheadSelfAttention(model_dim, head_dim)
        self.feed_forward_norm = nn.LayerNorm(model_dim, eps=1e-5, affine=True)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def _ln(self, x: mx.array, norm: nn.LayerNorm) -> mx.array:
        return mx.fast.layer_norm(
            x.astype(mx.float32),
            norm.weight.astype(mx.float32),
            norm.bias.astype(mx.float32),
            1e-5,
        ).astype(x.dtype)

    def __call__(self, x: mx.array, rope_cos: mx.array, rope_sin: mx.array) -> mx.array:
        x = x + self.self_attention(self._ln(x, self.self_attention_norm), rope_cos, rope_sin)
        return x + self.feed_forward(self._ln(x, self.feed_forward_norm))


class TransformerDecoderBlock(nn.Module):
    """Visual DiT block with optional frame-aligned audio cross-attention adapter."""

    def __init__(
        self,
        model_dim: int,
        time_dim: int,
        ff_dim: int,
        head_dim: int,
        enable_audio: bool = False,
    ):
        super().__init__()
        self.visual_modulation = Modulation(time_dim, model_dim, 9)
        self.self_attention = MultiheadSelfAttention(model_dim, head_dim)
        self.cross_attention = MultiheadCrossAttention(model_dim, head_dim)
        self.enable_audio = enable_audio
        if enable_audio:
            self.cross_attention_norm_v2a = nn.LayerNorm(model_dim, eps=1e-5, affine=True)
            self.cross_attention_v2a = MultiheadCrossAttention(model_dim, head_dim)
        self.feed_forward = FeedForward(model_dim, ff_dim)

    def __call__(
        self,
        visual_embed_full: mx.array,
        text_embed: mx.array,
        time_embed_full: mx.array,
        rope_cos: mx.array,
        rope_sin: mx.array,
        split_idx: int,
        duration: int,
        audio_kv: tuple[mx.array, mx.array] | None = None,
        audio_mask: mx.array | None = None,
        *,
        q_chunk_size: int = 0,
        sparse_attn_fn=None,
    ) -> mx.array:
        sa_p, ca_p, ff_p = mx.split(self.visual_modulation(time_embed_full), 3, axis=-1)

        # 1. Self-Attention over [memory | ref | visual]
        shift, scale, gate = mx.split(sa_p, 3, axis=-1)
        out = apply_split_scale_shift_norm(visual_embed_full, scale, shift, split_idx)
        out = self.self_attention(
            out, rope_cos, rope_sin, q_chunk_size=q_chunk_size, sparse_attn_fn=sparse_attn_fn
        )
        visual_embed_full = apply_split_gate_sum(visual_embed_full, out, gate, split_idx)

        # 2. Text Cross-Attention
        shift, scale, gate = mx.split(ca_p, 3, axis=-1)
        out = apply_split_scale_shift_norm(visual_embed_full, scale, shift, split_idx)
        out = self.cross_attention.forward_dense(out, text_embed)
        visual_embed_full = apply_split_gate_sum(visual_embed_full, out, gate, split_idx)

        # 3. Frame-aligned Audio Cross-Attention (noisy visual tokens only; K/V cached per chunk!)
        if self.enable_audio:
            assert audio_kv is not None and audio_mask is not None
            head = visual_embed_full[:split_idx]
            vis = visual_embed_full[split_idx:]
            vis_norm = mx.fast.layer_norm(
                vis.astype(mx.float32),
                self.cross_attention_norm_v2a.weight.astype(mx.float32),
                self.cross_attention_norm_v2a.bias.astype(mx.float32),
                1e-5,
            ).astype(vis.dtype)
            out_a = self.cross_attention_v2a.forward_audio_cached(
                vis_norm, audio_kv[0], audio_kv[1], audio_mask, duration
            )
            visual_embed_full = mx.concatenate([head, vis + out_a], axis=0)

        # 4. Feed-Forward
        shift, scale, gate = mx.split(ff_p, 3, axis=-1)
        out = apply_split_scale_shift_norm(visual_embed_full, scale, shift, split_idx)
        out = self.feed_forward(out)
        return apply_split_gate_sum(visual_embed_full, out, gate, split_idx)


class OutLayer(nn.Module):
    def __init__(self, model_dim: int, time_dim: int, visual_dim: int, patch_size: tuple[int, int, int]):
        super().__init__()
        if patch_size[0] != 1:
            raise NotImplementedError(f"temporal patch size must be 1, got {patch_size[0]}")
        self.patch_size = patch_size
        self.visual_dim = visual_dim
        self.modulation = Modulation(time_dim, model_dim, 2)
        self.out_layer = nn.Linear(model_dim, math.prod(patch_size) * visual_dim, bias=True)

    def __call__(self, visual_embed: mx.array, time_embed: mx.array) -> mx.array:
        """``(T, H, W, model_dim)`` -> ``(T*p0, H*p1, W*p2, visual_dim)``."""
        shift, scale = mx.split(self.modulation(time_embed), 2, axis=-1)
        h = apply_scale_shift_norm_single(visual_embed, scale[0], shift[0])
        x = self.out_layer(h)
        t, ht, wt, _ = x.shape
        p0, p1, p2 = self.patch_size
        return (
            x.reshape(t, ht, wt, self.visual_dim, p0, p1, p2)
            .transpose(0, 4, 1, 5, 2, 6, 3)
            .reshape(t * p0, ht * p1, wt * p2, self.visual_dim)
        )


@dataclass
class PrecomputedChunkBranch:
    """Step-invariant tensors computed ONCE per chunk per CFG branch (saves 16x-50x work)."""

    text_projected: mx.array  # (S_text, D) after text_embeddings
    pooled_projected: mx.array  # (1, time_dim) after pooled_text_embeddings
    time_embed_clean: mx.array  # (1, time_dim) time_embeddings(0) + pooled_projected
    text_rope_cos: mx.array
    text_rope_sin: mx.array
    clean_prefix_embed: mx.array  # (num_clean, D) = [memory_embed | ref_embed]
    rope_cos_full: mx.array  # (N_full, 1, D_h//2)
    rope_sin_full: mx.array  # (N_full, 1, D_h//2)
    audio_kvs: dict[int, tuple[mx.array, mx.array]]  # block_idx -> (k_g, v_g)
    audio_mask: mx.array  # (duration, 1, 1, max_audio_per_frame)
    visual_shape: tuple[int, int, int]
    num_clean_tokens: int
    duration: int


class DiffusionTransformer3DS2VMLX(nn.Module):
    """Pure-MLX Speech-to-Video DiT with step-invariant ChunkCache."""

    def __init__(self, cfg: DiTConfig, out_visual_dim: int | None = None):
        super().__init__()
        self.cfg = cfg
        head_dim = sum(cfg.axes_dims)
        self.head_dim = head_dim
        self.model_dim = cfg.model_dim
        self.patch_size = cfg.patch_size
        self.enable_framepack = cfg.enable_framepack
        self.audio_inject_layers = tuple(cfg.audio_inject_layers)

        eff_out_dim = cfg.out_visual_dim if out_visual_dim is None else out_visual_dim
        self.time_embeddings = TimeEmbeddings(cfg.model_dim, cfg.time_dim)
        self.text_embeddings = GeneralEmbeddings(cfg.in_text_dim, cfg.model_dim)
        self.pooled_text_embeddings = GeneralEmbeddings(cfg.in_text_dim2, cfg.time_dim)
        self.audio_embeddings = GeneralEmbeddings(cfg.in_audio_dim, cfg.model_dim)

        self.visual_embeddings = VisualEmbeddings(cfg.in_visual_dim, cfg.model_dim, cfg.patch_size)
        for name, coef in (
            ("proj1x", cfg.patch_proj1x_coef),
            ("proj2x", cfg.patch_proj2x_coef),
            ("proj4x", cfg.patch_proj4x_coef),
        ):
            scaled = (
                cfg.patch_size[0] * coef[0],
                cfg.patch_size[1] * coef[1],
                cfg.patch_size[2] * coef[2],
            )
            setattr(self, f"visual_embeddings_{name}", VisualEmbeddings(cfg.in_visual_dim, cfg.model_dim, scaled))

        # 0 = visual, 1 = reference frame, 2 = memory
        self.mask_embeddings = nn.Embedding(3, cfg.model_dim)

        self.text_rope_embeddings = RoPE1DMLX(head_dim, max_pos=cfg.text_rope_max_pos)
        self.text_transformer_blocks = [
            TransformerTextEncoderBlock(cfg.model_dim, cfg.time_dim, cfg.ff_dim, head_dim)
            for _ in range(cfg.num_text_blocks)
        ]

        self.audio_rope_embeddings = RoPE1DMLX(head_dim)
        self.audio_transformer_blocks = [
            TransformerAudioEncoderBlock(cfg.model_dim, cfg.ff_dim, head_dim)
            for _ in range(cfg.num_audio_blocks)
        ]

        self.visual_rope_embeddings = RoPE3DMLX(cfg.axes_dims)
        self.visual_transformer_blocks = [
            TransformerDecoderBlock(
                cfg.model_dim,
                cfg.time_dim,
                cfg.ff_dim,
                head_dim,
                enable_audio=(i in self.audio_inject_layers),
            )
            for i in range(cfg.num_visual_blocks)
        ]

        self.out_layer = OutLayer(cfg.model_dim, cfg.time_dim, eff_out_dim, cfg.patch_size)

    def _embed_memory(
        self,
        memory_proj4x: mx.array,
        memory_proj2x: mx.array,
        memory_proj1x: mx.array,
        rope_pos_4x: list[mx.array],
        rope_pos_2x: list[mx.array],
        rope_pos_1x: list[mx.array],
        scale_factor: tuple[float, float, float],
    ) -> tuple[mx.array, mx.array, mx.array]:
        dtype = self.visual_embeddings.in_layer.weight.dtype
        parts = [(self.visual_embeddings_proj1x(memory_proj1x.astype(dtype)), rope_pos_1x)]
        if self.enable_framepack:
            parts = [
                (self.visual_embeddings_proj4x(memory_proj4x.astype(dtype)), rope_pos_4x),
                (self.visual_embeddings_proj2x(memory_proj2x.astype(dtype)), rope_pos_2x),
                *parts,
            ]
        embeds, cos_list, sin_list = [], [], []
        for emb, rpos in parts:
            rc, rs = self.visual_rope_embeddings(emb.shape[:-1], rpos, scale_factor)
            n = math.prod(emb.shape[:-1])
            embeds.append(emb.reshape(n, self.model_dim))
            cos_list.append(rc.reshape(n, 1, -1))
            sin_list.append(rs.reshape(n, 1, -1))
        return (
            mx.concatenate(embeds, axis=0),
            mx.concatenate(cos_list, axis=0),
            mx.concatenate(sin_list, axis=0),
        )

    def prepare_chunk_branch(
        self,
        *,
        latent_shape: tuple[int, int, int],
        ref: mx.array,
        memory_proj4x: mx.array,
        memory_proj2x: mx.array,
        memory_proj1x: mx.array,
        text_embed: mx.array,
        audio_embed: mx.array,
        pooled_text_embed: mx.array,
        visual_rope_pos: list[mx.array],
        ref_rope_pos: list[mx.array],
        memory_rope_pos_proj4x: list[mx.array],
        memory_rope_pos_proj2x: list[mx.array],
        memory_rope_pos_proj1x: list[mx.array],
        text_rope_pos: mx.array,
        audio_rope_pos: mx.array,
        scale_factor: tuple[float, float, float],
        duration: int,
    ) -> PrecomputedChunkBranch:
        """Precompute everything that stays constant across all denoising steps of a chunk."""
        dtype = self.visual_embeddings.in_layer.weight.dtype

        text_proj = self.text_embeddings(text_embed.astype(dtype))
        pooled_proj = self.pooled_text_embeddings(pooled_text_embed.astype(dtype))
        time_clean = self.time_embeddings(mx.zeros((1,), dtype=mx.float32)) + pooled_proj.astype(mx.float32)

        text_rc, text_rs = self.text_rope_embeddings(text_rope_pos)

        # Time-independent audio tower + per-layer K/V projections!
        aud = self.audio_embeddings(audio_embed.astype(dtype))
        aud_rc, aud_rs = self.audio_rope_embeddings(audio_rope_pos)
        for blk in self.audio_transformer_blocks:
            aud = blk(aud, aud_rc, aud_rs)

        gather_idx, audio_mask = build_audio_group_gather(aud.shape[0], duration)
        audio_kvs: dict[int, tuple[mx.array, mx.array]] = {}
        for i, blk in enumerate(self.visual_transformer_blocks):
            if blk.enable_audio:
                audio_kvs[i] = blk.cross_attention_v2a.project_audio_kv(aud, gather_idx)

        # Clean prefix: [memory | ref] + their RoPE tables
        vis_shape = (
            latent_shape[0] // self.patch_size[0],
            latent_shape[1] // self.patch_size[1],
            latent_shape[2] // self.patch_size[2],
        )
        vis_rc, vis_rs = self.visual_rope_embeddings(vis_shape, visual_rope_pos, scale_factor)
        n_vis = math.prod(vis_shape)
        vis_rc = vis_rc.reshape(n_vis, 1, -1)
        vis_rs = vis_rs.reshape(n_vis, 1, -1)

        ref_emb = self.visual_embeddings(ref.astype(dtype))
        ref_rc, ref_rs = self.visual_rope_embeddings(ref_emb.shape[:-1], ref_rope_pos, scale_factor)
        n_ref = math.prod(ref_emb.shape[:-1])
        ref_emb = ref_emb.reshape(n_ref, self.model_dim) + self.mask_embeddings(mx.array(1, dtype=mx.int32))
        ref_rc = ref_rc.reshape(n_ref, 1, -1)
        ref_rs = ref_rs.reshape(n_ref, 1, -1)

        mem_emb, mem_rc, mem_rs = self._embed_memory(
            memory_proj4x,
            memory_proj2x,
            memory_proj1x,
            memory_rope_pos_proj4x,
            memory_rope_pos_proj2x,
            memory_rope_pos_proj1x,
            scale_factor,
        )
        mem_emb = mem_emb + self.mask_embeddings(mx.array(2, dtype=mx.int32))

        clean_prefix = mx.concatenate([mem_emb, ref_emb], axis=0)
        rope_cos_full = mx.concatenate([mem_rc, ref_rc, vis_rc], axis=0)
        rope_sin_full = mx.concatenate([mem_rs, ref_rs, vis_rs], axis=0)

        branch = PrecomputedChunkBranch(
            text_projected=text_proj,
            pooled_projected=pooled_proj,
            time_embed_clean=time_clean,
            text_rope_cos=text_rc,
            text_rope_sin=text_rs,
            clean_prefix_embed=clean_prefix,
            rope_cos_full=rope_cos_full,
            rope_sin_full=rope_sin_full,
            audio_kvs=audio_kvs,
            audio_mask=audio_mask,
            visual_shape=vis_shape,
            num_clean_tokens=clean_prefix.shape[0],
            duration=duration,
        )
        mx.eval(
            branch.text_projected,
            branch.pooled_projected,
            branch.time_embed_clean,
            branch.clean_prefix_embed,
            branch.rope_cos_full,
            branch.rope_sin_full,
            branch.audio_mask,
            *[t for kv in branch.audio_kvs.values() for t in kv],
        )
        return branch

    def forward_cached(
        self,
        x: mx.array,
        time: mx.array,
        branch: PrecomputedChunkBranch,
        *,
        q_chunk_size: int = 0,
        sparse_attn_fn=None,
        eval_per_block: bool = True,
    ) -> mx.array:
        """Fast denoising step reusing ``PrecomputedChunkBranch``."""
        dtype = self.visual_embeddings.in_layer.weight.dtype
        time_embed = self.time_embeddings(time) + branch.pooled_projected.astype(mx.float32)
        time_embed_full = mx.concatenate([branch.time_embed_clean, time_embed], axis=0)  # (2, time_dim)

        text_embed = branch.text_projected
        for blk in self.text_transformer_blocks:
            text_embed = blk(text_embed, time_embed, branch.text_rope_cos, branch.text_rope_sin)

        vis_emb = self.visual_embeddings(x.astype(dtype))
        vis_shape = vis_emb.shape[:-1]
        n_vis = math.prod(vis_shape)
        vis_emb = vis_emb.reshape(n_vis, self.model_dim) + self.mask_embeddings(mx.array(0, dtype=mx.int32))

        visual_embed_full = mx.concatenate([branch.clean_prefix_embed, vis_emb], axis=0)
        split_idx = branch.num_clean_tokens
        if eval_per_block:
            mx.eval(visual_embed_full, text_embed, time_embed_full)

        for i, blk in enumerate(self.visual_transformer_blocks):
            visual_embed_full = blk(
                visual_embed_full,
                text_embed,
                time_embed_full,
                branch.rope_cos_full,
                branch.rope_sin_full,
                split_idx,
                branch.duration,
                audio_kv=branch.audio_kvs.get(i),
                audio_mask=branch.audio_mask if blk.enable_audio else None,
                q_chunk_size=q_chunk_size,
                sparse_attn_fn=sparse_attn_fn,
            )
            if eval_per_block:
                # Mandatory on macOS to bound Metal command buffer latency (<1.5s) & peak RAM
                mx.eval(visual_embed_full)

        vis_out = visual_embed_full[split_idx:].reshape(*vis_shape, self.model_dim)
        return self.out_layer(vis_out, time_embed)


class PiFlowDiffusionTransformer3DS2VMLX(DiffusionTransformer3DS2VMLX):
    """Widens the output head ``n_grid`` times with exact grid-major reshape."""

    def __init__(self, cfg: DiTConfig, n_grid: int = 5):
        if n_grid < 2:
            raise ValueError(f"PiFlow n_grid must be >= 2, got {n_grid}")
        super().__init__(cfg, out_visual_dim=cfg.out_visual_dim * n_grid)
        self.n_grid = int(n_grid)
        self.base_out_visual_dim = int(cfg.out_visual_dim)

    def forward_cached(self, *args, **kwargs) -> mx.array:
        velocity = super().forward_cached(*args, **kwargs)
        # Exact grid-major split matching upstream piflow_dit.py:32-33
        t, h, w, _ = velocity.shape
        return velocity.reshape(t, h, w, self.n_grid, self.base_out_visual_dim).transpose(0, 3, 1, 2, 4)


def load_dit_mlx(
    cfg: DiTConfig,
    weights_path: str,
    *,
    piflow_enabled: bool = False,
    n_grid: int = 5,
    dtype: mx.Dtype = mx.float16,
    quant_bits: int = 0,
    convrot: bool = False,
) -> DiffusionTransformer3DS2VMLX:
    """Load upstream or MLX safetensors directly with strict fp32 norm/time carve-outs."""
    model: DiffusionTransformer3DS2VMLX = (
        PiFlowDiffusionTransformer3DS2VMLX(cfg, n_grid=n_grid)
        if piflow_enabled
        else DiffusionTransformer3DS2VMLX(cfg)
    )

    raw, meta = mx.load(weights_path, return_metadata=True)
    is_prequant = bool(meta and meta.get("format") == "mlx_quantized")
    if is_prequant:
        from .quant import prepare_quantized_dit_for_load

        prepare_quantized_dit_for_load(
            model,
            raw,
            bits=int(meta["quant_bits"]),
            group_size=int(meta.get("group_size", "64")),
            convrot=meta.get("convrot", "false").lower() == "true",
            rot_block_size=int(meta.get("rot_block_size", "256")),
            dtype=dtype,
        )

    weights: list[tuple[str, mx.array]] = []
    for k, v in raw.items():
        # Never cast integer/packed quantized weight tensors (uint32)
        if not mx.issubdtype(v.dtype, mx.floating):
            weights.append((k, v))
            continue
        # Preserve exact upstream fp32 carve-outs (time_embeddings and every norm)
        target = mx.float32 if any(p in k for p in FP32_KEY_PARTS) else dtype
        weights.append((k, v.astype(target) if v.dtype != target else v))
    del raw

    model.load_weights(weights, strict=True)
    if not is_prequant and quant_bits in (4, 8):
        if convrot:
            from .quant import quantize_dit_convrot

            quantize_dit_convrot(model, bits=quant_bits, group_size=64, rot_block_size=256)
        else:
            def _quant_predicate(path: str, module: nn.Module) -> bool:
                if not isinstance(module, nn.Linear):
                    return False
                return "blocks." in path and "modulation" not in path

            nn.quantize(model, group_size=64, bits=quant_bits, class_predicate=_quant_predicate)

    eval_weights_chunked(model.parameters())
    return model
