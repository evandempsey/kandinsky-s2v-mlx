# Kandinsky S2V 1.0 — MLX

Native Apple Silicon (**MLX**) port of [kandinskylab/kandinsky-s2v](https://github.com/kandinskylab/kandinsky-s2v) (**Kandinsky S2V 1.0**, audio-driven full-body avatar speech-to-video generation), engineered for portable execution across Apple Silicon Macs (**M1–M5**, Base / Pro / Max / Ultra) with zero PyTorch runtime dependency.

## Sample Output (Apple M2 Max, Pure MLX)

Generated locally from a single reference portrait and 5.0 s speech track (using the MIT-licensed example inputs from upstream `kandinskylab/kandinsky-s2v`) with `Kandinsky-S2V-1.0-Lite-distill` at `768×512` (`125` frames @ `25 fps`, 16 $\pi$-Flow steps):

![Dense vs S2V-NABLA side-by-side preview](assets/lite_dense_vs_nabla.webp)

- **Exact Dense (`--attn dense`):** [Play / Download MP4 with 44.1 kHz AAC audio (616 KB)](assets/lite_dense_512x768.mp4)
- **Opt-in S2V-NABLA (`--attn nabla --nabla-keep 0.20`, `2.01×` faster end-to-end):** [Play / Download MP4 with 44.1 kHz AAC audio (609 KB)](assets/lite_nabla_512x768.mp4)

## Highlights

- **Pure-MLX end-to-end pipeline** — CLIP ViT-L/14, Qwen2.5-Omni Audio Tower + causal Thinker LLM, HunyuanVideo 3D Causal VAE, and Kandinsky S2V DiT (base 50-step Euler + 16-step $\pi$-Flow distilled, **Lite 2B** & **Pro 21B**), plus PyAV H.264 + AAC muxing.
- **Verified numerical parity** — Every component (CLIP, Qwen Audio Tower, Qwen Thinker causal prefix, HunyuanVideo 3D VAE encode & streaming temporal-tiled decode, base S2V DiT, $\pi$-Flow `DXPolicy` 128-substep sampler, Euler CFG sampler, Metal kernels, and streaming quantized conversion) is verified against upstream PyTorch (`29` passing tests).
- **Portable Metal 3 kernels (`mx.fast.metal_kernel`)** — Single-pass fused split-segment AdaLN LayerNorm, split-gate residual addition, and QK-Norm + 3D RoPE supporting `float32`, `float16`, and `bfloat16` across M1–M5 with zero C++/CMake build dependencies.
- **Exact `dense` attention by default + optional `S2V-NABLA` block-sparse Metal FlashAttention** — Keeps upstream-exact dense self-attention as the default (`--attn dense`, watchdog-safe bounded Q-chunking), and offers an opt-in reference/memory-preserving block-sparse mode (`--attn nabla`, **`2.17×` faster DiT**) using a register-resident `simdgroup_matrix` Metal kernel (`D=64` Lite and `D=128` Pro).
- **Selective Qwen2.5-Omni loading & persistent prompt cache** — Downloads and loads only the needed Thinker/Audio shards (skipping unused Talker/token2wav/Visual/`lm_head` weights) and caches prompt embeddings to `~/.cache/kandinsky-s2v-mlx/prompts/` so repeat runs skip the 7B LLM completely.
- **Memory-bounded HunyuanVideo 3D Causal VAE** — Native `NDHWC` layout with a sliding-window 3-tap `mx.conv2d` fast path, streamed `fp32` GroupNorm3D, temporal-only overlap tiling (zero spatial seams), and an automatic `2 GiB` allocator cache cap during decode (`14.54 GiB` peak vs `57 GiB` upstream PyTorch).
- **Streaming Pro 21B offline quantization** — Converts the `42.7 GB` Pro 21B checkpoint tensor-by-tensor into **`14.46 GiB`** Walsh-Hadamard $H_{256}$ **ConvRot `int4`** (in **`23 s`**) or `int8`, with automatic metadata detection on reload (`2.35 s`, `strict=True`) via `--dit-path`.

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

Weights download automatically from Hugging Face Hub on first run (if HF Xet stalls on multi-GB shards, prefix with `HF_HUB_DISABLE_XET=1`).

### 1. Exact upstream-faithful generation (`dense`, default)

```bash
uv run kandy-s2v-mlx generate \
  --config configs/s2v_lite_distill.yaml \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --out outputs/avatar.mp4
```

### 2. Faster generation with opt-in S2V-NABLA sparse attention (`~2×` faster)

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

> **Dense vs. NABLA:** Upstream `kandinskylab/kandinsky-s2v` implements only `dense` self-attention. `--attn nabla` is an optional MLX acceleration that keeps 100% of `[memory | reference]` tokens and local windows dense while selecting the top `--nabla-keep` fraction of visual `64`-token blocks per head. Outputs are not numerically identical to `dense` (producing slightly different blink/head-tilt dynamics while preserving sharpness, identity, and lip-sync), so `dense` stays the default.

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

### 4. Pro 21B streaming quantization (`int8` or ConvRot `int4`)

Stream-quantize the `42.7 GB` Pro 21B checkpoint once to disk (`23 s` on M2 Max, low RAM), then pass `--dit-path` directly (the loader auto-detects `mlx_quantized` safetensors metadata):

```bash
# Convert Pro 21B (42.7 GB -> 14.46 GiB ConvRot 4-bit)
HF_HUB_DISABLE_XET=1 uv run kandy-s2v-mlx convert \
  --config configs/s2v_pro_distill.yaml \
  --bits 4 --convrot \
  --out weights/s2v_pro_distill_q4_convrot.safetensors

# Generate using the pre-quantized Pro 21B checkpoint (~19.6 GiB peak RAM!)
uv run kandy-s2v-mlx generate \
  --config configs/s2v_pro_distill.yaml \
  --dit-path weights/s2v_pro_distill_q4_convrot.safetensors \
  --audio path/to/speech.wav \
  --image path/to/portrait.png \
  --height 512 --width 512 \
  --attn nabla --nabla-keep 0.20 \
  --chunks 1 \
  --out outputs/avatar_pro.mp4
```

## Measured Benchmarks (Apple M2 Max, 64 GB)

All numbers below were measured directly on real Hugging Face checkpoints (`32` latent frames = `5.0 s` / `125` frames @ `25 fps`, `16` $\pi$-Flow steps, `bfloat16` DiT):

| Model & Mode | Resolution | DiT Time | 3D VAE Decode | **Total (5.0 s clip)** | **Peak GPU RAM** |
| --- | --- | --- | --- | --- | --- |
| **Lite 2B Distilled — `--attn dense`** | `512×768` (`N=55,104`) | `2177.7 s` (`136.1 s/step`) | `153.2 s` | **`39m 00s`** | **`18.79 GiB`**\* |
| **Lite 2B Distilled — `--attn nabla` (`0.20`)** | `512×768` (`N=55,104`) | `1001.5 s` (`62.6 s/step`) | `155.6 s` | **`19m 25s` (`2.01×`)** | **`18.79 GiB`**\* |
| **Pro 21B Distilled — ConvRot 4-bit + `nabla` (`0.20`)** | `512×512` (`N=36,736`) | `342.7 s / step` *(1-step audit)* | — | — | **`19.58 GiB`** |
| **Pro 21B Stream Convert (`42.7 GB` → `14.46 GiB` Q4)** | — | — | — | **`23 s`** (`2.35 s` load) | **`14.46 GiB`** |
| **HunyuanVideo 3D VAE temporal-tiled decode (`125` f)** | `512×768` | — | `153.2 s` | `2m 33s` | **`14.54 GiB`** |

*\*Peak memory before freeing DiT on the final chunk (`4.5 GiB` DiT + `14.5 GiB` VAE); freeing the DiT prior to final VAE decode bounds single-chunk Lite peak memory to `~14.5 GiB` and Pro 21B Q4 ConvRot to `~19.6 GiB`.*

> **Why `bfloat16` is the default DiT dtype on all Macs:** Auditing the real Lite Distilled weights showed the DiT residual stream peaks at **`82,432`** in visual blocks 14–17 (exceeding `float16`'s `65,504` ceiling and producing `NaN`), while post-norm `Q`/`K`/`V` inside self-attention never exceed **`75.5`**. Defaulting `--dtype auto` to `bfloat16` guarantees zero overflow across M1–M5, while M1/M2 (`g13`/`g14`) automatically run long-sequence attention in native `fp16` MMA (`fp32` accumulators) to avoid software-bf16 GPU watchdog timeouts and M3–M5 (`g15`+) remain 100% native `bfloat16`.

> **Scaling across Apple Silicon:** Video diffusion is strongly compute-bound (`~15,100 TFLOPs` per 5 s dense chunk). An M2 Max peaks at `~12 TFLOPS` FP16; newer Macs with native BF16 and per-core GPU Neural Accelerators (M3 Ultra `~54 TFLOPS`, M5 Max `~70 TFLOPS`, M5 Ultra `~140 TFLOPS`) scale substantially faster.

## Memory Requirements (Guidelines)

- **Lite 2B (`s2v_lite_distill.yaml` / `s2v_lite.yaml`):** `~8 GiB` DiT, `~14.5 GiB` peak during `512×768` 3D VAE decode (fits **24–32 GB+** Macs comfortably; on **16 GB** Macs use `--height 512 --width 512 --thinker-quant 4`).
- **Pro 21B (`s2v_pro_distill.yaml` / `s2v_pro.yaml`):** **`19.58 GiB`** peak in ConvRot `int4` (`14.46 GiB` weights — fits **32 GB+** Macs!), or **64 GB+** for `bf16` (~43 GB weights).

## Running Tests & Linter

```bash
uv run ruff check src tests
uv run pytest -v
```

## License

Code in this repository is licensed under the MIT License (matching upstream `kandinskylab/kandinsky-s2v`). Pretrained model weights retain their respective Hugging Face licenses.
