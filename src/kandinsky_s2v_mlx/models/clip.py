"""Pure-MLX CLIP ViT-L/14 text encoder for S2V pooled text conditioning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn


@dataclass
class CLIPTextConfigMLX:
    vocab_size: int = 49408
    hidden_size: int = 768
    intermediate_size: int = 3072
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    max_position_embeddings: int = 77
    layer_norm_eps: float = 1e-5
    hidden_act: str = "quick_gelu"
    eos_token_id: int = 2

    @classmethod
    def from_json(cls, path: Path) -> CLIPTextConfigMLX:
        raw = json.loads(path.read_text(encoding="utf-8"))
        cfg = raw.get("text_config", raw)
        return cls(
            vocab_size=cfg.get("vocab_size", 49408),
            hidden_size=cfg.get("hidden_size", 768),
            intermediate_size=cfg.get("intermediate_size", 3072),
            num_hidden_layers=cfg.get("num_hidden_layers", 12),
            num_attention_heads=cfg.get("num_attention_heads", 12),
            max_position_embeddings=cfg.get("max_position_embeddings", 77),
            layer_norm_eps=cfg.get("layer_norm_eps", 1e-5),
            hidden_act=cfg.get("hidden_act", "quick_gelu"),
            eos_token_id=cfg.get("eos_token_id", 2),
        )


def _quick_gelu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(1.702 * x)


class CLIPTextEmbeddings(nn.Module):
    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.token_embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.position_embedding = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)

    def __call__(self, input_ids: mx.array) -> mx.array:
        seq_len = input_ids.shape[-1]
        pos_ids = mx.arange(seq_len, dtype=mx.int32)[None, :]
        return self.token_embedding(input_ids) + self.position_embedding(pos_ids)


class CLIPAttention(nn.Module):
    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.embed_dim = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)

    def __call__(self, x: mx.array, mask: mx.array | str | None = "causal") -> mx.array:
        b, s, d = x.shape
        q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(b, s, d)
        return self.out_proj(out)


class CLIPMLP(nn.Module):
    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.intermediate_size)
        self.fc2 = nn.Linear(cfg.intermediate_size, cfg.hidden_size)
        self.act = _quick_gelu if cfg.hidden_act == "quick_gelu" else nn.gelu

    def __call__(self, x: mx.array) -> mx.array:
        return self.fc2(self.act(self.fc1(x)))


class CLIPEncoderLayer(nn.Module):
    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.self_attn = CLIPAttention(cfg)
        self.layer_norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = CLIPMLP(cfg)

    def __call__(self, x: mx.array, mask: mx.array | str | None = "causal") -> mx.array:
        x = x + self.self_attn(self.layer_norm1(x), mask=mask)
        x = x + self.mlp(self.layer_norm2(x))
        return x


class CLIPEncoder(nn.Module):
    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.layers = [CLIPEncoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]

    def __call__(self, x: mx.array, mask: mx.array | str | None = "causal") -> mx.array:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return x


class CLIPTextModelMLX(nn.Module):
    """Pure-MLX CLIP text encoder matching HuggingFace ``CLIPTextModel``."""

    def __init__(self, cfg: CLIPTextConfigMLX):
        super().__init__()
        self.cfg = cfg
        self.embeddings = CLIPTextEmbeddings(cfg)
        self.encoder = CLIPEncoder(cfg)
        self.final_layer_norm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def __call__(
        self,
        input_ids: mx.array,
        attention_mask: mx.array | None = None,
    ) -> tuple[mx.array, mx.array]:
        """Return ``(last_hidden_state, pooler_output)``."""
        x = self.embeddings(input_ids)
        b, s, _ = x.shape

        # Causal mask, optionally combined with padding attention_mask
        if attention_mask is None:
            mask: mx.array | str = "causal"
        else:
            causal = mx.triu(mx.full((s, s), -1e9, dtype=x.dtype), k=1)
            pad = mx.where(attention_mask[:, None, None, :] == 1, 0.0, -1e9).astype(x.dtype)
            mask = causal[None, None, :, :] + pad

        x = self.encoder(x, mask=mask)
        last_hidden = self.final_layer_norm(x)

        if self.cfg.eos_token_id == 2:
            eos_idx = mx.argmax(input_ids, axis=-1)
        else:
            eos_idx = mx.argmax((input_ids == self.cfg.eos_token_id).astype(mx.int32), axis=-1)
        batch_idx = mx.arange(b, dtype=mx.int32)
        pooled = last_hidden[batch_idx, eos_idx]
        return last_hidden, pooled

    @classmethod
    def from_pretrained(cls, root: str | Path, dtype: mx.Dtype = mx.float32) -> CLIPTextModelMLX:
        root = Path(root)
        cfg = CLIPTextConfigMLX.from_json(root / "config.json")
        model = cls(cfg)

        sf_path = root / "model.safetensors"
        if not sf_path.is_file():
            raise FileNotFoundError(f"Expected CLIP safetensors at {sf_path}")
        raw = mx.load(str(sf_path))

        weights: list[tuple[str, mx.array]] = []
        for k, v in raw.items():
            if k.endswith("position_ids"):
                continue
            if k.startswith("text_model."):
                weights.append((k[len("text_model.") :], v.astype(dtype)))
            elif k.startswith(("embeddings.", "encoder.", "final_layer_norm.")):
                weights.append((k, v.astype(dtype)))
        del raw

        model.load_weights(weights, strict=True)
        mx.eval(model.parameters())
        return model
