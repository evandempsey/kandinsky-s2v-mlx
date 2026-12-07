"""Phase-0 Apple Silicon / MLX microbenchmarks for Kandinsky S2V 1.0.

Measures real M2 Max performance on the exact tensor shapes of S2V Lite (2B)
and Pro (21B) before locking in dtype, attention, quantization, and Conv3d paths.

Run with:
    uv run python benchmarks/bench_primitives.py
"""

from __future__ import annotations

import inspect
import time

import mlx.core as mx
import mlx.nn as nn


def _sync_time(fn, warmup: int = 2, iters: int = 5) -> float:
    for _ in range(warmup):
        out = fn()
        mx.eval(out)
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
        mx.eval(out)
    return (time.perf_counter() - t0) / iters


def bench_device_info() -> None:
    print("=" * 72)
    print(f"MLX version: {mx.__version__}")
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    for k, v in sorted(info.items()):
        if isinstance(v, int) and v > 1024**2:
            print(f"  {k}: {v / 1024**3:.2f} GiB ({v})")
        else:
            print(f"  {k}: {v}")


def bench_gemm_and_quant() -> None:
    print("\n" + "=" * 72)
    print("1. DiT FFN GEMM: fp16 vs bf16 vs int8(g64) vs int4(g64)")
    for label, n, d_in, d_out in [
        ("Lite 512x768 FFN", 55104, 1792, 7168),
        ("Pro  512x512 FFN", 36736, 4096, 16384),
    ]:
        flops = 2.0 * n * d_in * d_out
        print(f"\n  [{label}] X=({n}, {d_in}) @ W=({d_out}, {d_in})^T  ({flops/1e12:.2f} TFLOPs)")
        for dtype_name, dtype in [("float16", mx.float16), ("bfloat16", mx.bfloat16)]:
            x = mx.random.normal((n, d_in)).astype(dtype)
            w = mx.random.normal((d_out, d_in)).astype(dtype)
            mx.eval(x, w)
            dt = _sync_time(lambda: x @ w.T, warmup=2, iters=5)
            print(f"    dense {dtype_name:<8}: {dt*1000:7.2f} ms  ({flops / dt / 1e12:5.2f} TFLOPS)")
            del x, w
            mx.clear_cache()

        for bits in (8, 4):
            x = mx.random.normal((n, d_in)).astype(mx.float16)
            lin = nn.Linear(d_in, d_out, bias=False)
            lin.weight = mx.random.normal((d_out, d_in)).astype(mx.float16)
            qlin = nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits)
            mx.eval(x, qlin.parameters())
            dt = _sync_time(lambda: qlin(x), warmup=2, iters=5)
            print(f"    q{bits}    fp16+g64 : {dt*1000:7.2f} ms  ({flops / dt / 1e12:5.2f} TFLOPS)")
            del x, lin, qlin
            mx.clear_cache()


def bench_attention() -> None:
    print("\n" + "=" * 72)
    print("2. Self-Attention: MLX SDPA (fp16 vs bf16) & mlx-mfa (dense + block-sparse)")

    try:
        import mlx_mfa

        print(f"  mlx-mfa imported: {getattr(mlx_mfa, '__version__', 'unknown')}")
        exports = [name for name in dir(mlx_mfa) if not name.startswith("_")]
        print(f"  mlx-mfa exports: {exports[:25]}")
        if hasattr(mlx_mfa, "flash_attention_sparse"):
            print(f"  flash_attention_sparse sig: {inspect.signature(mlx_mfa.flash_attention_sparse)}")
    except Exception as exc:
        mlx_mfa = None
        print(f"  mlx-mfa unavailable: {exc}")

    # Test Lite (H=28, D=64) at 512x512 (36736) and 512x768 (55104)
    # Use small head subset? No, test exact Lite full heads so timings are real!
    for label, n, h, d in [
        ("Lite 512x512 (N=36736, H=28, D=64)", 36736, 28, 64),
        ("Lite 512x768 (N=55104, H=28, D=64)", 55104, 28, 64),
    ]:
        flops = 4.0 * n * n * h * d
        scale = d**-0.5
        print(f"\n  [{label}]  ({flops/1e12:.2f} TFLOPs dense)")

        for dtype_name, dtype in [("float16", mx.float16), ("bfloat16", mx.bfloat16)]:
            q = mx.random.normal((1, h, n, d)).astype(dtype)
            k = mx.random.normal((1, h, n, d)).astype(dtype)
            v = mx.random.normal((1, h, n, d)).astype(dtype)
            mx.eval(q, k, v)

            if n <= 40000 or dtype == mx.float16:
                dt = _sync_time(
                    lambda: mx.fast.scaled_dot_product_attention(q, k, v, scale=scale),
                    warmup=1,
                    iters=2,
                )
                print(f"    mx.fast.sdpa {dtype_name:<8}: {dt*1000:7.1f} ms  ({flops/dt/1e12:5.2f} TFLOPS)")
            else:
                print(f"    mx.fast.sdpa {dtype_name:<8}: skipped single-dispatch (exceeds ~4.5s Metal watchdog)")

            # Also test 4-way Q-chunked SDPA (watchdog safety test)
            if n == 55104:
                chunk = n // 4

                def q_chunked():
                    outs = []
                    for i in range(0, n, chunk):
                        o = mx.fast.scaled_dot_product_attention(q[:, :, i : i + chunk, :], k, v, scale=scale)
                        mx.eval(o)
                        outs.append(o)
                    return mx.concatenate(outs, axis=2)

                dt_c = _sync_time(q_chunked, warmup=1, iters=2)
                print(
                    f"    mx.fast.sdpa {dtype_name:<8} Q-chunk4: {dt_c*1000:7.1f} ms  ({flops/dt_c/1e12:5.2f} TFLOPS)"
                )

            if mlx_mfa is not None and dtype == mx.float16:
                try:
                    dt_mfa = _sync_time(
                        lambda: mlx_mfa.flash_attention(q, k, v, scale=scale),
                        warmup=1,
                        iters=2,
                    )
                    print(
                        f"    mlx_mfa.dense fp16   : {dt_mfa*1000:7.1f} ms  ({flops/dt_mfa/1e12:5.2f} TFLOPS)"
                    )
                except Exception as exc:
                    print(f"    mlx_mfa.dense error  : {exc}")

                # Test block-sparse S2V-NABLA pattern (100% dense first 11% + 15% visual = ~25% total)
                if hasattr(mlx_mfa, "flash_attention_sparse"):
                    for block_sz in (64, 32):
                        try:
                            nq_b = (n + block_sz - 1) // block_sz
                            nk_b = nq_b
                            dense_prefix = int(0.11 * nk_b)
                            rng_mask = mx.random.uniform(shape=(1, h, nq_b, nk_b)) < 0.16
                            prefix = mx.arange(nk_b)[None, None, None, :] < dense_prefix
                            bmask = mx.logical_or(rng_mask, prefix)
                            mx.eval(bmask)
                            density = float(bmask.mean().item())

                            sig = inspect.signature(mlx_mfa.flash_attention_sparse)
                            kwargs = {"scale": scale}
                            if "block_size" in sig.parameters:
                                kwargs["block_size"] = block_sz
                            elif "block_q" in sig.parameters:
                                kwargs["block_q"] = block_sz
                                kwargs["block_k"] = block_sz

                            dt_sp = _sync_time(
                                lambda: mlx_mfa.flash_attention_sparse(q, k, v, bmask, **kwargs),
                                warmup=1,
                                iters=2,
                            )
                            speedup = dt / dt_sp
                            print(
                                f"    mlx_mfa.sparse B={block_sz} ({density*100:.0f}%): "
                                f"{dt_sp*1000:7.1f} ms  ({speedup:.2f}x vs dense SDPA)"
                            )
                            break
                        except Exception as exc:
                            print(f"    mlx_mfa.sparse B={block_sz} error: {exc}")

            del q, k, v
            mx.clear_cache()


def bench_conv3d_vae() -> None:
    print("\n" + "=" * 72)
    print("3. HunyuanVideo 3D VAE Final UpBlock Conv3d (1, T=9, 512, 768, 128) k=(3,3,3)")
    t_len, h, w, c_in, c_out = 9, 512, 768, 128, 128
    # Causal padding: +2 frames on left, +1 spatial on each side
    x = mx.random.normal((1, t_len + 2, h, w, c_in)).astype(mx.float16)
    w3 = mx.random.normal((c_out, 3, 3, 3, c_in)).astype(mx.float16)
    mx.eval(x, w3)

    mx.reset_peak_memory()
    dt_3d = _sync_time(lambda: mx.conv3d(x, w3, padding=(0, 1, 1)), warmup=1, iters=3)
    peak_3d = mx.get_peak_memory() / 1024**3
    print(f"  mx.conv3d (NDHWC fp16)   : {dt_3d*1000:7.1f} ms  peak={peak_3d:.2f} GiB")

    # Compare against explicit 3-tap temporal decomposition using mx.conv2d
    w_t0, w_t1, w_t2 = w3[:, 0], w3[:, 1], w3[:, 2]
    mx.eval(w_t0, w_t1, w_t2)

    def conv3d_via_2d():
        x0 = x[0, :-2]
        x1 = x[0, 1:-1]
        x2 = x[0, 2:]
        return (
            mx.conv2d(x0, w_t0, padding=1)
            + mx.conv2d(x1, w_t1, padding=1)
            + mx.conv2d(x2, w_t2, padding=1)
        )[None]

    mx.reset_peak_memory()
    dt_2d = _sync_time(conv3d_via_2d, warmup=1, iters=3)
    peak_2d = mx.get_peak_memory() / 1024**3
    print(f"  3-tap mx.conv2d (fp16)   : {dt_2d*1000:7.1f} ms  peak={peak_2d:.2f} GiB")

    # Verify numerical parity
    y3 = mx.conv3d(x, w3, padding=(0, 1, 1))
    y2 = conv3d_via_2d()
    mx.eval(y3, y2)
    rel = float((mx.linalg.norm(y3.astype(mx.float32) - y2.astype(mx.float32)) / mx.linalg.norm(y3.astype(mx.float32))).item())
    print(f"  conv3d vs 3-tap conv2d rel L2 diff: {rel:.3e}")
    del x, w3, w_t0, w_t1, w_t2, y3, y2
    mx.clear_cache()


def bench_adaln_bandwidth() -> None:
    print("\n" + "=" * 72)
    print("4. AdaLN Split-Segment vs Upstream index_select on (55104, 1792)")
    n, d, split = 55104, 1792, 5952
    x = mx.random.normal((n, d)).astype(mx.float16)
    scale = mx.random.normal((2, d)).astype(mx.float32)
    shift = mx.random.normal((2, d)).astype(mx.float32)
    idx = mx.concatenate([mx.zeros((split,), dtype=mx.int32), mx.ones((n - split,), dtype=mx.int32)])
    mx.eval(x, scale, shift, idx)

    def upstream_style():
        xn = mx.fast.layer_norm(x.astype(mx.float32), None, None, 1e-5)
        return (xn * (scale[idx] + 1.0) + shift[idx]).astype(mx.float16)

    @mx.compile
    def compiled_split(x_, scale_, shift_):
        x_clean = mx.fast.layer_norm(x_[:split].astype(mx.float32), None, None, 1e-5)
        x_vis = mx.fast.layer_norm(x_[split:].astype(mx.float32), None, None, 1e-5)
        y_clean = (x_clean * (scale_[0] + 1.0) + shift_[0]).astype(mx.float16)
        y_vis = (x_vis * (scale_[1] + 1.0) + shift_[1]).astype(mx.float16)
        return mx.concatenate([y_clean, y_vis], axis=0)

    dt_up = _sync_time(upstream_style, warmup=3, iters=10)
    dt_sp = _sync_time(lambda: compiled_split(x, scale, shift), warmup=3, iters=10)
    print(f"  upstream index_select : {dt_up*1000:6.2f} ms  (x96/step = {dt_up*96*1000:6.1f} ms/step)")
    print(f"  compiled 2-seg split  : {dt_sp*1000:6.2f} ms  (x96/step = {dt_sp*96*1000:6.1f} ms/step, {dt_up/dt_sp:.2f}x)")


if __name__ == "__main__":
    bench_device_info()
    bench_gemm_and_quant()
    bench_attention()
    bench_conv3d_vae()
    bench_adaln_bandwidth()
