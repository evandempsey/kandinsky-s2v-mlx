"""Phase-1 numerical parity tests: MLX CLIP, Qwen2.5-Omni (Audio + Thinker), and Hunyuan 3D VAE vs PyTorch."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest
import torch
from diffusers import AutoencoderKLHunyuanVideo
from transformers import (
    CLIPTextConfig,
    CLIPTextModel,
    Qwen2_5OmniAudioEncoderConfig,
    Qwen2_5OmniTextConfig,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoder,
    Qwen2_5OmniThinkerTextModel,
)

from kandinsky_s2v_mlx.models.clip import CLIPTextConfigMLX, CLIPTextModelMLX
from kandinsky_s2v_mlx.models.qwen_omni import (
    QwenOmniAudioConfig,
    QwenOmniAudioEncoderMLX,
    QwenOmniTextConfig,
    QwenOmniThinkerTextMLX,
)
from kandinsky_s2v_mlx.models.vae_hunyuan import AutoencoderKLHunyuanVideoMLX, HunyuanVAEConfig


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a32, b32 = a.astype(np.float64), b.astype(np.float64)
    return float(np.linalg.norm(a32 - b32) / max(np.linalg.norm(b32), 1e-12))


def test_clip_text_parity():
    torch.manual_seed(0)
    pt_cfg = CLIPTextConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        hidden_act="quick_gelu",
        eos_token_id=2,
    )
    pt_model = CLIPTextModel(pt_cfg).eval()

    mlx_cfg = CLIPTextConfigMLX(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        hidden_act="quick_gelu",
        eos_token_id=2,
    )
    mlx_model = CLIPTextModelMLX(mlx_cfg)
    weights = [
        (k, mx.array(v.detach().numpy()))
        for k, v in pt_model.state_dict().items()
        if not k.endswith("position_ids")
    ]
    mlx_model.load_weights(weights, strict=True)
    mx.eval(mlx_model.parameters())

    input_ids_np = np.array([[10, 42, 17, 255, 255, 255, 255]], dtype=np.int64)
    attn_mask_np = np.array([[1, 1, 1, 1, 0, 0, 0]], dtype=np.int64)
    with torch.no_grad():
        pt_out = pt_model(
            input_ids=torch.from_numpy(input_ids_np),
            attention_mask=torch.from_numpy(attn_mask_np),
        )
    mlx_hidden, mlx_pooled = mlx_model(
        mx.array(input_ids_np.astype(np.int32)),
        mx.array(attn_mask_np.astype(np.int32)),
    )
    mx.eval(mlx_hidden, mlx_pooled)

    rel_h = _rel_l2(np.array(mlx_hidden), pt_out.last_hidden_state.numpy())
    rel_p = _rel_l2(np.array(mlx_pooled), pt_out.pooler_output.numpy())
    assert rel_h < 1e-5, f"CLIP hidden rel L2 too high: {rel_h}"
    assert rel_p < 1e-5, f"CLIP pooled rel L2 too high: {rel_p}"


@pytest.mark.parametrize("total_frames", [200, 350, 500])
def test_qwen_omni_audio_tower_parity(total_frames: int):
    torch.manual_seed(1)
    pt_cfg = Qwen2_5OmniAudioEncoderConfig(
        num_mel_bins=32,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        max_source_positions=256,
        n_window=50,  # window*2 = 100 frames per chunk
        output_dim=96,
    )
    pt_cfg._attn_implementation = "sdpa"
    pt_model = Qwen2_5OmniAudioEncoder(pt_cfg).eval()

    mlx_cfg = QwenOmniAudioConfig(
        num_mel_bins=32,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        max_source_positions=256,
        n_window=50,
        output_dim=96,
    )
    mlx_model = QwenOmniAudioEncoderMLX(mlx_cfg)
    weights = []
    for k, v in pt_model.state_dict().items():
        if k.endswith("audio_bos_eos_token.weight"):
            continue
        arr = v.detach().numpy()
        if k in ("conv1.weight", "conv2.weight"):
            arr = arr.transpose(0, 2, 1)
        weights.append((k, mx.array(arr)))
    mlx_model.load_weights(weights, strict=True)
    mx.eval(mlx_model.parameters())

    mel_np = np.random.default_rng(42).standard_normal((32, total_frames)).astype(np.float32)
    with torch.no_grad():
        pt_out = pt_model(
            input_features=torch.from_numpy(mel_np),
            feature_lens=torch.tensor([total_frames], dtype=torch.long),
        ).last_hidden_state.numpy()
    mlx_out = mlx_model(mx.array(mel_np))
    mx.eval(mlx_out)

    assert mlx_out.shape == pt_out.shape
    rel = _rel_l2(np.array(mlx_out), pt_out)
    assert rel < 1e-4, f"Qwen audio tower (T={total_frames}) rel L2 too high: {rel}"


def test_qwen_omni_thinker_text_parity():
    torch.manual_seed(2)
    pt_cfg = Qwen2_5OmniTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        layer_types=["full_attention", "full_attention"],
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0, "mrope_section": [4, 6, 6]},
    )
    pt_cfg._attn_implementation = "sdpa"
    pt_model = Qwen2_5OmniThinkerTextModel(pt_cfg).eval()

    mlx_cfg = QwenOmniTextConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
    )
    mlx_model = QwenOmniThinkerTextMLX(mlx_cfg)
    weights = [(k, mx.array(v.detach().numpy())) for k, v in pt_model.state_dict().items()]
    mlx_model.load_weights(weights, strict=True)
    mx.eval(mlx_model.parameters())

    # Verify causal text-only prefix ALSO matches full sequence with trailing tokens!
    full_ids = np.array([[1, 5, 19, 88, 12, 77, 3, 200, 201, 202]], dtype=np.int64)
    prefix_len = 6
    with torch.no_grad():
        pt_full = pt_model(input_ids=torch.from_numpy(full_ids)).last_hidden_state.numpy()

    mlx_prefix = mlx_model(mx.array(full_ids[:, :prefix_len].astype(np.int32)))
    mx.eval(mlx_prefix)

    rel = _rel_l2(np.array(mlx_prefix), pt_full[:, :prefix_len, :])
    assert rel < 1e-4, f"Qwen Thinker text causal prefix rel L2 too high: {rel}"


def test_hunyuan_vae_encode_and_temporal_decode_parity():
    torch.manual_seed(3)
    pt_vae = AutoencoderKLHunyuanVideo(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(16, 32, 32, 32),
        layers_per_block=1,
        norm_num_groups=8,
        scaling_factor=0.476986,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        mid_block_add_attention=True,
    ).eval()

    mlx_cfg = HunyuanVAEConfig(
        in_channels=3,
        out_channels=3,
        latent_channels=4,
        block_out_channels=(16, 32, 32, 32),
        layers_per_block=1,
        norm_num_groups=8,
        scaling_factor=0.476986,
        spatial_compression_ratio=8,
        temporal_compression_ratio=4,
        mid_block_add_attention=True,
    )
    mlx_vae = AutoencoderKLHunyuanVideoMLX(mlx_cfg)
    weights = []
    for k, v in pt_vae.state_dict().items():
        arr = v.detach().numpy()
        if arr.ndim == 5:
            arr = arr.transpose(0, 2, 3, 4, 1)
        weights.append((k, mx.array(arr)))
    mlx_vae.load_weights(weights, strict=True)
    mx.eval(mlx_vae.parameters())

    rng = np.random.default_rng(7)

    # 1. Single-frame reference image encode parity
    img_ncthw = rng.standard_normal((1, 3, 1, 32, 48)).astype(np.float32)
    with torch.no_grad():
        pt_post = pt_vae.encode(torch.from_numpy(img_ncthw)).latent_dist
        pt_mean = pt_post.mean.permute(0, 2, 3, 4, 1).numpy()
        pt_logvar = pt_post.logvar.permute(0, 2, 3, 4, 1).numpy()

    img_ndhwc = img_ncthw.transpose(0, 2, 3, 4, 1)
    mlx_mean, mlx_logvar = mlx_vae.encode_posterior(mx.array(img_ndhwc))
    mx.eval(mlx_mean, mlx_logvar)
    assert _rel_l2(np.array(mlx_mean), pt_mean) < 1e-4
    assert _rel_l2(np.array(mlx_logvar), pt_logvar) < 1e-4

    # 2. Multi-frame temporal-tiled decode parity (T=9 latent frames -> 33 pixel frames, exercises overlap blend!)
    z_thwc = rng.standard_normal((9, 4, 6, 4)).astype(np.float32)
    z_ncthw = (z_thwc[None] / 0.476986).transpose(0, 4, 1, 2, 3)
    with torch.no_grad():
        pt_dec = pt_vae.decode(torch.from_numpy(z_ncthw)).sample.permute(0, 2, 3, 4, 1).numpy()[0]

    mlx_dec = mlx_vae.decode_temporal_tiled(mx.array(z_thwc), to_uint8_cpu=False)
    mx.eval(mlx_dec)
    assert mlx_dec.shape == pt_dec.shape
    rel_dec = _rel_l2(np.array(mlx_dec), pt_dec)
    assert rel_dec < 1e-4, f"Hunyuan 3D VAE temporal-tiled decode rel L2 too high: {rel_dec}"

    # 3. Verify memory-bounded streaming Conv3d + GroupNorm3D path matches PyTorch identically!
    import kandinsky_s2v_mlx.models.vae_hunyuan as vae_mod

    orig_thresh = vae_mod._VAE_STREAM_ELEM_THRESHOLD
    try:
        vae_mod._VAE_STREAM_ELEM_THRESHOLD = 1
        mlx_dec_stream = mlx_vae.decode_temporal_tiled(mx.array(z_thwc), to_uint8_cpu=False)
        mx.eval(mlx_dec_stream)
    finally:
        vae_mod._VAE_STREAM_ELEM_THRESHOLD = orig_thresh
    rel_stream = _rel_l2(np.array(mlx_dec_stream), pt_dec)
    assert rel_stream < 1e-4, f"Streaming Hunyuan 3D VAE decode rel L2 too high: {rel_stream}"
