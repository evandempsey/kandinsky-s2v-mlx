"""Pure-MLX Qwen2.5-Omni Thinker (text LLM) & Audio Tower + disk prompt cache.

Key optimizations over upstream PyTorch:
1. Selective loading: only ``thinker.model.*`` and ``thinker.audio_tower.*`` are read
   (Talker, token2wav, vision tower, and lm_head are completely skipped).
2. Causal text-only Thinker pass: user text precedes audio tokens and Thinker is
   strictly causal, so we run the 7B LLM only on the short text prefix (~180 tokens)
   instead of forwarding hundreds of audio tokens through 28 layers and throwing them away.
3. Direct Audio Tower pass: 0.6B Whisper-style encoder runs directly on 128-mel features.
4. Persistent prompt disk cache: repeated runs with the same prompt skip loading the
   14 GiB Thinker LLM and CLIP entirely!
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from ..weights import eval_weights_chunked, load_safetensors_filtered, resolve_qwen_omni_selective
from .clip import CLIPTextModelMLX

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating "
    "text and speech."
)
AUDIO_SAMPLE_RATE = 16000


# ---------------------------------------------------------------------------
# Qwen2.5-Omni Audio Tower (0.6B Whisper-style encoder)
# ---------------------------------------------------------------------------


@dataclass
class QwenOmniAudioConfig:
    num_mel_bins: int = 128
    d_model: int = 1280
    encoder_layers: int = 32
    encoder_attention_heads: int = 20
    encoder_ffn_dim: int = 5120
    max_source_positions: int = 1500
    n_window: int = 100
    output_dim: int = 3584
    activation_function: str = "gelu"

    @classmethod
    def from_dict(cls, d: dict) -> QwenOmniAudioConfig:
        return cls(
            num_mel_bins=d.get("num_mel_bins", 128),
            d_model=d.get("d_model", 1280),
            encoder_layers=d.get("encoder_layers", 32),
            encoder_attention_heads=d.get("encoder_attention_heads", 20),
            encoder_ffn_dim=d.get("encoder_ffn_dim", 5120),
            max_source_positions=d.get("max_source_positions", 1500),
            n_window=d.get("n_window", 100),
            output_dim=d.get("output_dim", 3584),
            activation_function=d.get("activation_function", "gelu"),
        )


def _sinusoids_pos_emb(length: int, channels: int, max_timescale: float = 10000.0) -> mx.array:
    half = channels // 2
    log_inc = math.log(max_timescale) / (half - 1)
    inv_timescales = mx.exp(-log_inc * mx.arange(half, dtype=mx.float32))
    scaled_time = mx.arange(length, dtype=mx.float32)[:, None] * inv_timescales[None, :]
    return mx.concatenate([mx.sin(scaled_time), mx.cos(scaled_time)], axis=1)


class QwenOmniAudioAttention(nn.Module):
    def __init__(self, cfg: QwenOmniAudioConfig):
        super().__init__()
        self.embed_dim = cfg.d_model
        self.num_heads = cfg.encoder_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)

    def __call__(self, x: mx.array, chunk_lens: list[int]) -> mx.array:
        seq_len, d = x.shape
        q = self.q_proj(x).reshape(seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).reshape(seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).reshape(seq_len, self.num_heads, self.head_dim)

        # Fast path when all chunks have identical length (e.g. exact multiples of 200 mel frames)
        if len(set(chunk_lens)) == 1:
            c = len(chunk_lens)
            l = chunk_lens[0]
            q_b = q.reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k_b = k.reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v_b = v.reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            out = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale)
            out = out.transpose(0, 2, 1, 3).reshape(seq_len, d)
            return self.out_proj(out)

        # General path: process uniform prefix chunks batched + ragged final chunk
        outs: list[mx.array] = []
        offset = 0
        if len(chunk_lens) > 1 and len(set(chunk_lens[:-1])) == 1:
            c = len(chunk_lens) - 1
            l = chunk_lens[0]
            n_pre = c * l
            q_b = q[:n_pre].reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            k_b = k[:n_pre].reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            v_b = v[:n_pre].reshape(c, l, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
            o_pre = mx.fast.scaled_dot_product_attention(q_b, k_b, v_b, scale=self.scale)
            outs.append(o_pre.transpose(0, 2, 1, 3).reshape(n_pre, d))
            offset = n_pre

        for length in chunk_lens[len(chunk_lens) - (1 if offset > 0 else len(chunk_lens)) :]:
            qi = q[offset : offset + length].transpose(1, 0, 2)[None]
            ki = k[offset : offset + length].transpose(1, 0, 2)[None]
            vi = v[offset : offset + length].transpose(1, 0, 2)[None]
            oi = mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=self.scale)
            outs.append(oi[0].transpose(1, 0, 2).reshape(length, d))
            offset += length

        return self.out_proj(mx.concatenate(outs, axis=0))


class QwenOmniAudioEncoderLayer(nn.Module):
    def __init__(self, cfg: QwenOmniAudioConfig):
        super().__init__()
        self.self_attn_layer_norm = nn.LayerNorm(cfg.d_model)
        self.self_attn = QwenOmniAudioAttention(cfg)
        self.final_layer_norm = nn.LayerNorm(cfg.d_model)
        self.fc1 = nn.Linear(cfg.d_model, cfg.encoder_ffn_dim)
        self.fc2 = nn.Linear(cfg.encoder_ffn_dim, cfg.d_model)

    def __call__(self, x: mx.array, chunk_lens: list[int]) -> mx.array:
        x = x + self.self_attn(self.self_attn_layer_norm(x), chunk_lens)
        h = self.final_layer_norm(x)
        h = self.fc2(nn.gelu(self.fc1(h)))
        x = x + h
        if x.dtype == mx.float16:
            x = mx.clip(x, -64504.0, 64504.0)
        return x


class QwenOmniAudioEncoderMLX(nn.Module):
    """Pure-MLX port of HuggingFace ``Qwen2_5OmniAudioEncoder``."""

    def __init__(self, cfg: QwenOmniAudioConfig):
        super().__init__()
        self.cfg = cfg
        self.n_window = cfg.n_window
        self.conv1 = nn.Conv1d(cfg.num_mel_bins, cfg.d_model, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=3, stride=2, padding=1)
        self.layers = [QwenOmniAudioEncoderLayer(cfg) for _ in range(cfg.encoder_layers)]
        self.ln_post = nn.LayerNorm(cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.output_dim)
        self._pos_emb = _sinusoids_pos_emb(cfg.max_source_positions, cfg.d_model)

    def __call__(self, input_features: mx.array) -> mx.array:
        """``input_features``: ``(num_mel_bins, total_frames)`` (unpadded single audio).

        Returns ``(S_audio, output_dim)`` matching ``audio_tower`` forward hook.
        """
        dtype = self.conv1.weight.dtype
        mel = input_features.astype(dtype)  # (C_mel, T)
        total_frames = mel.shape[1]
        win = self.n_window * 2

        num_chunks = math.ceil(total_frames / win)
        chunk_lengths = [win] * num_chunks
        rem = total_frames % win
        if rem != 0:
            chunk_lengths[-1] = rem
        max_len = max(chunk_lengths)

        # Chunk and right-pad into (num_chunks, max_len, C_mel) (MLX Conv1d expects NLC)
        mel_t = mel.T  # (T, C_mel)
        chunks = []
        offset = 0
        for clen in chunk_lengths:
            c = mel_t[offset : offset + clen]
            if clen < max_len:
                c = mx.pad(c, [(0, max_len - clen), (0, 0)])
            chunks.append(c)
            offset += clen
        padded = mx.stack(chunks, axis=0)  # (C, max_len, C_mel)

        # Mask after conv1 + gelu exactly as HuggingFace modeling_qwen2_5_omni.py:887
        lens_arr = mx.array(chunk_lengths, dtype=mx.int32)[:, None]
        padded_mask = (mx.arange(max_len, dtype=mx.int32)[None, :] < lens_arr)[:, :, None].astype(dtype)
        h = nn.gelu(self.conv1(padded)) * padded_mask
        h = nn.gelu(self.conv2(h))  # (C, L_after, d_model)

        pos = self._pos_emb[: h.shape[1], :].astype(dtype)[None, :, :]
        h = h + pos

        # Gather valid non-padded frames after stride-2 conv
        after_conv_lens = [(clen - 1) // 2 + 1 for clen in chunk_lengths]
        valid_parts = [h[i, : alen, :] for i, alen in enumerate(after_conv_lens)]
        hidden = mx.concatenate(valid_parts, axis=0)  # (total_after_conv, d_model)

        for layer in self.layers:
            hidden = layer(hidden, after_conv_lens)

        # Post-encoder stride-2 average pooling (matches get_pool_indices for batch=1)
        total_after_conv = (total_frames - 1) // 2 + 1
        num_pooled = (total_after_conv - 2) // 2 + 1
        pair_idx = mx.arange(num_pooled, dtype=mx.int32) * 2
        hidden = (hidden[pair_idx] + hidden[pair_idx + 1]) * 0.5
        return self.proj(self.ln_post(hidden))


# ---------------------------------------------------------------------------
# Qwen2.5-Omni Thinker Text LLM (7B Qwen2 causal transformer)
# ---------------------------------------------------------------------------


@dataclass
class QwenOmniTextConfig:
    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0

    @classmethod
    def from_dict(cls, d: dict) -> QwenOmniTextConfig:
        rope_params = d.get("rope_parameters") or {}
        rope_theta = rope_params.get("rope_theta", d.get("rope_theta", 1000000.0))
        return cls(
            vocab_size=d.get("vocab_size", 152064),
            hidden_size=d.get("hidden_size", 3584),
            intermediate_size=d.get("intermediate_size", 18944),
            num_hidden_layers=d.get("num_hidden_layers", 28),
            num_attention_heads=d.get("num_attention_heads", 28),
            num_key_value_heads=d.get("num_key_value_heads", 4),
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=float(rope_theta),
        )


class QwenOmniTextAttention(nn.Module):
    def __init__(self, cfg: QwenOmniTextConfig):
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // self.num_heads
        self.scale = self.head_dim**-0.5
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        b, s, _ = x.shape
        q = self.q_proj(x).reshape(b, s, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(b, s, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, s, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        # For pure-text prefixes, all 3 M-RoPE axes have identical positions 0..s-1,
        # which is mathematically identical to standard 1D NeoX RoPE.
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask="causal")
        out = out.transpose(0, 2, 1, 3).reshape(b, s, self.num_heads * self.head_dim)
        return self.o_proj(out)


class QwenOmniTextMLP(nn.Module):
    def __init__(self, cfg: QwenOmniTextConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class QwenOmniDecoderLayer(nn.Module):
    def __init__(self, cfg: QwenOmniTextConfig):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = QwenOmniTextAttention(cfg)
        self.post_attention_layernorm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = QwenOmniTextMLP(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x))
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class QwenOmniThinkerTextMLX(nn.Module):
    """Pure-MLX Qwen2.5-Omni Thinker text model (no lm_head, no vision)."""

    def __init__(self, cfg: QwenOmniTextConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = [QwenOmniDecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)]
        self.norm = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)

    def __call__(self, input_ids: mx.array) -> mx.array:
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


# ---------------------------------------------------------------------------
# High-Level S2V Conditioning Embedder (Staged + Prompt Disk Cache)
# ---------------------------------------------------------------------------


def _load_omni_configs(root: Path) -> tuple[QwenOmniTextConfig, QwenOmniAudioConfig, int]:
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    thinker_cfg = raw.get("thinker_config", raw)
    text_cfg = QwenOmniTextConfig.from_dict(thinker_cfg.get("text_config", thinker_cfg))
    audio_cfg = QwenOmniAudioConfig.from_dict(thinker_cfg["audio_config"])
    audio_start_id = int(thinker_cfg.get("audio_start_token_id", 151647))
    return text_cfg, audio_cfg, audio_start_id


def load_audio_tower_mlx(root: Path, dtype: mx.Dtype = mx.float16) -> QwenOmniAudioEncoderMLX:
    _, audio_cfg, _ = _load_omni_configs(root)
    model = QwenOmniAudioEncoderMLX(audio_cfg)
    raw = load_safetensors_filtered(root, ("thinker.audio_tower.", "audio_tower."), dtype=dtype)
    weights: list[tuple[str, mx.array]] = []
    for k, v in raw.items():
        if k.startswith("thinker.audio_tower."):
            nk = k[len("thinker.audio_tower.") :]
        else:
            nk = k[len("audio_tower.") :]
        if nk.endswith("audio_bos_eos_token.weight"):
            continue
        if nk in ("conv1.weight", "conv2.weight") and v.ndim == 3:
            # PyTorch Conv1d (O, I, K) -> MLX Conv1d (O, K, I)
            v = mx.transpose(v, (0, 2, 1))
        weights.append((nk, v))
    del raw
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model


def load_thinker_text_mlx(
    root: Path,
    dtype: mx.Dtype = mx.float16,
    quant_bits: int = 0,
) -> QwenOmniThinkerTextMLX:
    text_cfg, _, _ = _load_omni_configs(root)
    model = QwenOmniThinkerTextMLX(text_cfg)
    raw = load_safetensors_filtered(
        root,
        ("thinker.model.", "thinker.language_model.", "model."),
        dtype=dtype,
    )
    weights: list[tuple[str, mx.array]] = []
    for k, v in raw.items():
        for p in ("thinker.model.", "thinker.language_model.", "model."):
            if k.startswith(p):
                weights.append((k[len(p) :], v))
                break
    del raw
    model.load_weights(weights, strict=True)
    if quant_bits in (4, 8):
        nn.quantize(model, group_size=64, bits=quant_bits)
    eval_weights_chunked(model.parameters())
    return model


class S2VTextAudioEmbedderMLX:
    """Staged pure-MLX embedder with optional prompt disk caching.

    - Loads and unloads Thinker LLM + CLIP on demand (and skips both completely
      when the prompt embedding is already cached on disk!).
    - Runs only the 0.6B Audio Tower for speech features.
    """

    def __init__(
        self,
        qwen_omni_ref: str,
        clip_ref: str,
        *,
        dtype: mx.Dtype = mx.float16,
        clip_max_length: int = 77,
        thinker_quant_bits: int = 0,
        prompt_cache: bool = True,
        cache_dir: Path | None = None,
    ):
        self.qwen_omni_ref = qwen_omni_ref
        self.clip_ref = clip_ref
        self.dtype = dtype
        self.clip_max_length = clip_max_length
        self.thinker_quant_bits = thinker_quant_bits
        self.prompt_cache = prompt_cache
        self.cache_dir = cache_dir or (Path.home() / ".cache" / "kandinsky-s2v-mlx" / "prompts")

        self._omni_root: Path | None = None
        self._clip_root: Path | None = None
        self._processor = None
        self._clip_tokenizer = None

    def _ensure_omni_root(self) -> Path:
        if self._omni_root is None:
            self._omni_root = resolve_qwen_omni_selective(self.qwen_omni_ref)
        return self._omni_root

    def _ensure_processor(self):
        if self._processor is None:
            from transformers import Qwen2_5OmniProcessor
            from transformers.utils import logging as hf_logging

            prev = hf_logging.get_verbosity()
            hf_logging.set_verbosity_error()
            try:
                self._processor = Qwen2_5OmniProcessor.from_pretrained(str(self._ensure_omni_root()))
            finally:
                hf_logging.set_verbosity(prev)
        return self._processor

    @property
    def max_audio_seconds(self) -> float:
        ext = self._ensure_processor().feature_extractor
        return float(ext.n_samples / ext.sampling_rate)

    def _cache_path(self, text: str) -> Path:
        key_str = f"{self.qwen_omni_ref}|{self.clip_ref}|q{self.thinker_quant_bits}|{self.dtype}|{text}"
        digest = hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]
        return self.cache_dir / f"{digest}.safetensors"

    def _tokenize_prompt_prefix(self, text: str) -> tuple[np.ndarray, int, int]:
        """Build causal token IDs up to end of user text + (start, end) slice indices.

        Because Thinker is strictly causal and user text precedes any audio tokens,
        running only ``input_ids[:, :end]`` yields identical hidden states at ``[start:end]``
        to running the full multimodal conversation.
        """
        proc = self._ensure_processor()
        conv = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "text", "text": text}]},
        ]
        chat_text = proc.apply_chat_template([conv], add_generation_prompt=False, tokenize=False)
        ids = proc.tokenizer(chat_text, return_tensors="np", padding=False)["input_ids"]  # (1, S)
        seq_len = ids.shape[1]

        im_start_id = proc.tokenizer.convert_tokens_to_ids("<|im_start|>")
        user_role_len = len(proc.tokenizer("user\n", add_special_tokens=False).input_ids)
        im_starts = np.where(ids[0] == im_start_id)[0]
        last_im_start = int(im_starts[-1])
        start = last_im_start + 1 + user_role_len
        end = seq_len - 2  # strips trailing <|im_end|>\n exactly like upstream _slice_user_text
        return ids[:, :end].astype(np.int32), start, end

    def encode_text(self, text: str) -> tuple[mx.array, mx.array]:
        """Return ``(text_embeds (S_text, 3584), pooled_embed (1, 768))``."""
        cpath = self._cache_path(text)
        if self.prompt_cache and cpath.is_file():
            cached = mx.load(str(cpath))
            return cached["text_embeds"].astype(self.dtype), cached["pooled_embed"].astype(self.dtype)

        from ..weights import resolve_path

        omni_root = self._ensure_omni_root()
        clip_root = Path(resolve_path(self.clip_ref))

        # 1. Qwen2.5-Omni Thinker text-only prefix
        prefix_ids, start, end = self._tokenize_prompt_prefix(text)
        thinker = load_thinker_text_mlx(omni_root, dtype=self.dtype, quant_bits=self.thinker_quant_bits)
        hidden = thinker(mx.array(prefix_ids))  # (1, end, 3584)
        text_embeds = hidden[0, start:end, :]
        mx.eval(text_embeds)
        del thinker, hidden
        mx.clear_cache()

        # 2. CLIP ViT-L/14 pooled embedding (runs in fp32 for exact parity, ~20ms)
        from transformers import CLIPTokenizer

        if self._clip_tokenizer is None:
            self._clip_tokenizer = CLIPTokenizer.from_pretrained(str(clip_root))
        clip_inputs = self._clip_tokenizer(
            [text],
            max_length=self.clip_max_length,
            truncation=True,
            add_special_tokens=True,
            padding="max_length",
            return_tensors="np",
        )
        clip = CLIPTextModelMLX.from_pretrained(clip_root, dtype=mx.float32)
        _, pooled = clip(
            mx.array(clip_inputs["input_ids"].astype(np.int32)),
            mx.array(clip_inputs["attention_mask"].astype(np.int32)),
        )
        pooled_embed = pooled.astype(self.dtype)
        mx.eval(pooled_embed)
        del clip, pooled
        mx.clear_cache()

        if self.prompt_cache:
            cpath.parent.mkdir(parents=True, exist_ok=True)
            mx.save_safetensors(
                str(cpath),
                {
                    "text_embeds": text_embeds.astype(mx.float32),
                    "pooled_embed": pooled_embed.astype(mx.float32),
                },
            )
        return text_embeds, pooled_embed

    def encode_audio(self, waveform_16k: np.ndarray) -> mx.array:
        """Encode 16 kHz mono float32 waveform into ``(S_audio, 3584)`` speech features."""
        proc = self._ensure_processor()
        feats = proc.feature_extractor(
            [waveform_16k],
            sampling_rate=AUDIO_SAMPLE_RATE,
            return_attention_mask=True,
            padding="max_length",
            return_tensors="np",
        )
        # Match Qwen2_5OmniThinkerModel.get_audio_features masking (lines 1731-1734)
        input_features = feats["input_features"][0]  # (128, max_T)
        mask = feats["attention_mask"][0].astype(bool)  # (max_T,)
        valid_mel = input_features[:, mask]  # (128, valid_T)

        omni_root = self._ensure_omni_root()
        audio_tower = load_audio_tower_mlx(omni_root, dtype=self.dtype)
        audio_embeds = audio_tower(mx.array(valid_mel))
        mx.eval(audio_embeds)
        del audio_tower
        mx.clear_cache()
        return audio_embeds
