from __future__ import annotations

import glob
import threading
import time

import torch
import torch.nn.functional as F

import neon_kernels as nk


def _hwmon_paths() -> tuple[str | None, str | None]:
    freqs = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input"))
    powers = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_average"))
    # Prefer discrete GPU card1 when iGPU card0 is also present
    freq = freqs[-1] if freqs else None
    power = powers[-1] if powers else None
    return freq, power


def measure_with_clock(
    call_fn,
    flops: float,
    peak_per_ghz: float,
    warmup: int = 20,
    iters: int = 50,
) -> tuple[float, float, float, float, float]:
    freq_path, power_path = _hwmon_paths()
    for i in range(warmup):
        call_fn(i)
    torch.cuda.synchronize()

    running = [True]
    clocks: list[float] = []
    powers: list[float] = []

    def poll() -> None:
        while running[0]:
            try:
                if freq_path:
                    clocks.append(int(open(freq_path).read().strip()) / 1e9)
                if power_path:
                    powers.append(int(open(power_path).read().strip()) / 1e6)
            except OSError:
                pass
            time.sleep(0.003)

    thread = threading.Thread(target=poll)
    thread.start()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for i in range(iters):
        call_fn(i)
    end.record()
    torch.cuda.synchronize()
    running[0] = False
    thread.join()

    ms = start.elapsed_time(end) / iters
    tflops = flops / (ms * 1e-3) / 1e12
    sclk = sum(clocks) / len(clocks) if clocks else 0.0
    power = sum(powers) / len(powers) if powers else 0.0
    pct = (100.0 * tflops / (peak_per_ghz * sclk)) if sclk > 0 else 0.0
    return ms, tflops, sclk, power, pct


def main() -> None:
    arch = nk.detect_architecture()
    props = torch.cuda.get_device_properties(0)
    # 64 SIMD32s on gfx1200 (RX 9060 XT), 128 on gfx1201 (RX 9070 / XT)
    bf16_peak_per_ghz = 65.536 if (arch and arch.value == "gfx1201") else 32.768
    i8_peak_per_ghz = bf16_peak_per_ghz * 2.0
    print(f"GPU: {props.name} ({props.gcnArchName})")
    print("=" * 92)
    print("GEMM (Cold Rotating Pool > 128 MiB, Gaussian N(0,1) Inputs)")
    print("=" * 92)

    gemm_shapes = [
        (4096, 4096, 4096),
        (8192, 2048, 8192),
        (4096, 2048, 2048),
        (4096, 3072, 3072),
    ]
    pool = 6
    for m, n, k in gemm_shapes:
        flops = 2.0 * m * n * k
        a_flat = [torch.randn(m, k, device="cuda", dtype=torch.bfloat16) * 0.5 for _ in range(pool)]
        b_flat = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.5 for _ in range(pool)]
        a_tiled = [nk.pack_tile128(x, 64) for x in a_flat]
        b_tiled = [nk.pack_tile128(w, 64) for w in b_flat]

        ms_pt, tf_pt, clk_pt, pwr_pt, pct_pt = measure_with_clock(
            lambda i: F.linear(a_flat[i % pool], b_flat[i % pool]), flops, bf16_peak_per_ghz
        )
        ms_nk, tf_nk, clk_nk, pwr_nk, pct_nk = measure_with_clock(
            lambda i: nk.linear(a_tiled[i % pool], b_tiled[i % pool]), flops, bf16_peak_per_ghz
        )

        # INT8 tiled
        a_i8 = [nk.pack_tile128(torch.randint(-127, 127, (m, k), device="cuda", dtype=torch.int8), 128) for _ in range(pool)]
        b_i8 = [nk.pack_tile128(torch.randint(-127, 127, (n, k), device="cuda", dtype=torch.int8), 128) for _ in range(pool)]
        sa = torch.ones(m, device="cuda", dtype=torch.float32)
        sb = torch.ones(n, device="cuda", dtype=torch.float32)
        ms_i8, tf_i8, clk_i8, pwr_i8, pct_i8 = measure_with_clock(
            lambda i: nk.quantized_linear(a_i8[i % pool], b_i8[i % pool], sa, sb), flops, i8_peak_per_ghz
        )

        print(f"Shape {m}x{n}x{k}:")
        print(f"  PyTorch BF16 (hipBLASLt): {ms_pt:6.3f} ms | {tf_pt:6.2f} TF    | {clk_pt:.3f} GHz | {pwr_pt:5.1f} W | {pct_pt:5.1f}% peak")
        print(f"  Neon    BF16 (Tile128)  : {ms_nk:6.3f} ms | {tf_nk:6.2f} TF    | {clk_nk:.3f} GHz | {pwr_nk:5.1f} W | {pct_nk:5.1f}% peak ({ms_pt/ms_nk:.2f}x)")
        print(f"  Neon    INT8 (Tile128)  : {ms_i8:6.3f} ms | {tf_i8:6.2f} TOP/s | {clk_i8:.3f} GHz | {pwr_i8:5.1f} W | {pct_i8:5.1f}% peak ({ms_pt/ms_i8:.2f}x)")

    print("\n" + "=" * 92)
    print("Attention (B=1, H=16, S=4096, D=128 & D=64, Gaussian N(0,1) Inputs)")
    print("=" * 92)
    for d, causal in [(128, False), (128, True), (64, False)]:
        b, h, s = 1, 16, 4096
        flops = (4.0 * b * h * s * s * d) * (0.5 if causal else 1.0)
        q = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(b, h, s, d, device="cuda", dtype=torch.bfloat16)

        ms_pt, tf_pt, clk_pt, pwr_pt, pct_pt = measure_with_clock(
            lambda _: F.scaled_dot_product_attention(q, k, v, is_causal=causal), flops, bf16_peak_per_ghz, warmup=8, iters=20
        )
        ms_fa, tf_fa, clk_fa, pwr_fa, pct_fa = measure_with_clock(
            lambda _: nk.flash_attention(q, k, v, is_causal=causal), flops, bf16_peak_per_ghz, warmup=10, iters=30
        )
        ms_sg, tf_sg, clk_sg, pwr_sg, pct_sg = measure_with_clock(
            lambda _: nk.sage_attention(q, k, v, is_causal=causal), flops, bf16_peak_per_ghz, warmup=10, iters=30
        )
        print(f"SDPA D={d:3d} causal={str(causal):5s}:")
        print(f"  PyTorch SDPA         : {ms_pt:6.3f} ms | {tf_pt:6.2f} TF | {clk_pt:.3f} GHz | {pct_pt:5.1f}% BF16 peak")
        print(f"  Neon FlashAttention-2: {ms_fa:6.3f} ms | {tf_fa:6.2f} TF | {clk_fa:.3f} GHz | {pct_fa:5.1f}% BF16 peak ({ms_pt/ms_fa:.2f}x)")
        print(f"  Neon SageAttention-2 : {ms_sg:6.3f} ms | {tf_sg:6.2f} TF | {clk_sg:.3f} GHz | {pct_sg:5.1f}% BF16 peak ({ms_pt/ms_sg:.2f}x)")


if __name__ == "__main__":
    main()
