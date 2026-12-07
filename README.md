# Kandinsky S2V 1.0 — MLX

Native Apple Silicon (**MLX**) port of [kandinskylab/kandinsky-s2v](https://github.com/kandinskylab/kandinsky-s2v) (**Kandinsky S2V 1.0**, audio-driven full-body avatar speech-to-video generation), engineered for portable execution across Apple Silicon Macs (**M1–M5**, Base / Pro / Max / Ultra) with zero PyTorch runtime dependency.

## Highlights

- **Pure-MLX end-to-end pipeline** — CLIP ViT-L/14, Qwen2.5-Omni Audio Tower + causal Thinker LLM, HunyuanVideo 3D Causal VAE, and Kandinsky S2V DiT (base 50-step Euler + 16-step $\pi$-Flow distilled, Lite 2B & Pro 21B), plus PyAV H.264 + AAC muxing.
- **Verified numerical parity** — Every component (CLIP, Qwen Audio Tower, Qwen Thinker causal prefix, HunyuanVideo 3D VAE encode & temporal-tiled decode, base S2V DiT, $\pi$-Flow `DXPolicy` 128-substep sampler, Euler CFG sampler, Metal kernels, and quantized round-trip) is verified against upstream PyTorch in the `pytest` suite (`29` tests).
- **Portable Metal 3 kernels (`mx.fast.metal_kernel`)** — Single-pass fused split-segment AdaLN LayerNorm, split-gate residual addition, and QK-Norm + 3D RoPE supporting `float32`, `float16`, and `bfloat16` across M1–M5 with zero C++/CMake build dependencies.
- **Exact `dense` attention by default + optional `S2V-NABLA` block-sparse Metal FlashAttention** — Keeps upstream-exact dense self-attention as the default (`--attn dense`, watchdog-safe Q-chunked), and offers an opt-in reference/memory-preserving block-sparse mode (`--attn nabla`, **`~2.6×` faster**) using a register-resident `simdgroup_matrix` Metal kernel.
- **Selective Qwen2.5-Omni loading & persistent prompt cache** — Downloads and loads only the needed Thinker/Audio shards (skipping unused Talker/token2wav/Visual/`lm_head` weights) and caches prompt embeddings to `~/.cache/kandinsky-s2v-mlx/prompts/` so repeat runs skip the 7B LLM completely.
- **Memory-bounded HunyuanVideo 3D Causal VAE** — Native `NDHWC` layout with a sliding-window 3-tap `mx.conv2d` fast path, streamed `fp32` GroupNorm3D, temporal-only overlap tiling (zero spatial seams), and an automatic `2 GiB` allocator cache cap during decode (`14.5 GiB` peak vs `76+ GiB` unoptimized).
- **Pro 21B offline quantization** — Supports `int8` (~21 GiB) and Walsh-Hadamard $H_{256}$ **ConvRot `int4`** (~11.5 GiB) with automatic metadata detection on reload via `--dit-path`.

## Installation (`uv`)

Requires macOS on Apple Silicon (M1–M5) and Python `3.11–3.13`.

```bash
git clone https://github.com/evandempsey/kandinsky-s2v-mlx.git
cd kandinsky-s2v-mlx

# Lean pure-MLX install (no PyTorch or Diffusers)
uv sync --no-dev

# Or full dev install (includes PyTorch/Diffusers for running parity tests)
uv sync
```

## Quickstart

Weights download automatically from Hugging Face Hub on first run (if HF Xet stalls on large shards, set `HF_HUB_DISABLE_XET=1`).

### 1. Exact upstream-faithful generation (`dense`, default)

```bash
uv run kandy-s2v-mlx generate \
  --config configs/s2v_lite_distill.yaml \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --out outputs/avatar.mp4
```

### 2. Faster generation with opt-in S2V-NABLA sparse attention (`~2.6×` faster)

```bash
uv run kandy-s2v-mlx generate \
  --config configs/s2v_lite_distill.yaml \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --attn nabla \
  --nabla-keep 0.20 \
  --chunks 1 \
  --out outputs/avatar_nabla.mp4
```

> **Dense vs. NABLA:** Upstream `kandinskylab/kandinsky-s2v` implements only `dense` self-attention. `--attn nabla` is an optional MLX acceleration that keeps 100% of `[memory | reference]` tokens and local windows dense while selecting the top `--nabla-keep` fraction of visual `64`-token blocks per head. Outputs are not numerically identical to `dense`, so `dense` stays the default.

### 3. Faster preview presets

Because 3D self-attention scales quadratically with token count, choosing `512×512` (`36,736` tokens vs `55,104` at `512×768`) and/or fewer $\pi$-Flow steps cuts render time substantially:

```bash
uv run kandy-s2v-mlx generate \
  --config configs/s2v_lite_distill.yaml \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --attn nabla --nabla-keep 0.20 \
  --height 512 --width 512 \
  --steps 8 --chunks 1 \
  --out outputs/avatar_fast.mp4
```

### 4. Pro 21B offline quantization (`int8` or ConvRot `int4`)

Pre-quantize the 21B Pro checkpoint once to disk, then pass `--dit-path` directly (the loader auto-detects `mlx_quantized` safetensors metadata):

```bash
# Convert Pro 21B -> ConvRot 4-bit (~11.5 GiB) or plain 8-bit (~21 GiB)
uv run kandy-s2v-mlx convert \
  --config configs/s2v_pro_distill.yaml \
  --bits 4 --convrot \
  --out weights/s2v_pro_distill_q4_convrot.safetensors

# Generate using the pre-quantized checkpoint
uv run kandy-s2v-mlx generate \
  --config configs/s2v_pro_distill.yaml \
  --dit-path weights/s2v_pro_distill_q4_convrot.safetensors \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --attn nabla --nabla-keep 0.20 \
  --out outputs/avatar_pro.mp4
```

## Measured Benchmarks (Apple M2 Max, 64 GB)

Measured on real `Kandinsky-S2V-1.0-Lite-distill` weights (`512×768`, `32` latent frames = `5.0 s` / `125` frames @ `25 fps`, `N = 55,104` tokens, `bfloat16` DiT):

| Stage / Mode | Measured Time | Peak MLX Memory | Notes |
| --- | --- | --- | --- |
| HunyuanVideo VAE ref encode (`512×768`) | `1.29 s` | `4.42 GB` | `float16` |
| Qwen2.5-Omni Audio + cached prompt | `5.07 s` | `1.77 GB` | Prompt cached to disk after 1st run |
| Lite Distilled DiT — `dense` (`1` step) | `156.30 s / step` | `7.99 GB` | Exact upstream attention, contiguous Q-chunked |
| Lite Distilled DiT — `nabla` (`keep=0.20`, `16` steps) | `59.6 s / step` (`954.2 s` total) | `~8.0 GB` | **`2.62×` faster** than dense; visually verified 5.0 s MP4 |
| Lite Distilled DiT — `nabla` (`keep=0.15`, `1` step) | `67.10 s / step` | `7.99 GB` | Single-step audit (pre head-chunking); `~24%` total block density |
| HunyuanVideo 3D VAE temporal-tiled decode (`1` tile = `17` frames @ `512×768`) | `16.49 s / tile` | `14.48 GiB` | Sliding-window 3-tap `conv2d` + streamed `GroupNorm3D` + `2 GiB` cache cap |

> **Why `bfloat16` is the default DiT dtype on all Macs:** Auditing the real Lite Distilled weights showed the DiT residual stream peaks at **`82,432`** in visual blocks 14–17 (exceeding `float16`'s `65,504` ceiling and producing `NaN`), while post-norm `Q`/`K`/`V` inside self-attention never exceed **`75.5`**. Defaulting `--dtype auto` to `bfloat16` guarantees zero overflow across M1–M5, while M1/M2 (`g13`/`g14`) automatically execute long-sequence attention in native `fp16` MMA (`fp32` accumulators) to avoid software-bf16 GPU watchdog timeouts and M3–M5 (`g15`+) remain 100% native `bfloat16`.

## Memory Requirements (Guidelines)

- **Lite (`s2v_lite_distill.yaml` / `s2v_lite.yaml`):** ~`8 GiB` DiT + ~`14.5 GiB` peak during `512×768` VAE decode (runs comfortably on **24–32 GB+** Macs; on **16 GB** Macs use `--height 512 --width 512 --thinker-quant 4`).
- **Pro 21B (`s2v_pro_distill.yaml` / `s2v_pro.yaml`):** Requires **64 GB+** for `bf16` (~40 GiB weights) or **32 GB+** with ConvRot `int4` (~11.5 GiB weights) / `int8` (~21 GiB weights).

## Running Tests & Linter

```bash
uv run ruff check src tests
uv run pytest -v
```

## License

Code in this repository is licensed under the MIT License (matching upstream `kandinskylab/kandinsky-s2v`). Pretrained model weights retain their respective Hugging Face licenses.
