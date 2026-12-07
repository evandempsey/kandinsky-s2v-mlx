# Kandinsky S2V 1.0 — MLX

Native Apple Silicon (**MLX**) port of [kandinskylab/kandinsky-s2v](https://github.com/kandinskylab/kandinsky-s2v) (**Kandinsky S2V 1.0**, audio-driven full-body avatar video generation), optimized for M-series unified memory and Metal compute.

> **Status:** Active port in progress.

## Key Apple Silicon Optimizations
- **Native `float16` GEMMs + strict `fp32` critical paths** (norms, time embeddings, AdaLN, RoPE, ODE rollout) — avoids M1/M2 `bfloat16` software emulation overhead.
- **Reference-aware S2V-NABLA block-sparse self-attention** on Metal — accelerates the 55k-token self-attention bottleneck (~80% of Lite FLOPs) while keeping `[memory | ref]` tokens 100% dense.
- **Fused Metal kernels** (`mx.fast.metal_kernel`) for split-segment AdaLN LayerNorm, split-gate residual, and QK-Norm + 3D RoPE.
- **Chunk-invariant precomputation** (`ChunkCache`) for audio transformer blocks, audio K/V projections, RoPE tables, and reference/memory embeddings.
- **Selective Qwen2.5-Omni loading & prompt disk cache** — skips unused Talker/Visual/`lm_head` weights, runs causal text-only Thinker once and caches prompt embeddings to disk so repeat runs load only the 0.6B `audio_tower`.
- **Temporal-only 3D Causal VAE tiling** — cuts HunyuanVideo VAE decode memory from ~33 GiB to ~6–8 GiB with **zero spatial seams**.
- **Pro 21B quantization** (`int8` and Hadamard ConvRot `int4`) for 64 GB Macs.

## License
Code in this repository is MIT (matching upstream `kandinskylab/kandinsky-s2v`). Model weights carry their respective Hugging Face licenses.
