# Strata 0.2.23 + Tesla PG500-216 (V100 32GB, `sm_70`) Single-Stream Performance & Bottleneck Report

## Executive Summary

Profiling **Strata 0.2.23** (engine `0.1.69`, CUDA 12.9) running **`Qwen3.8-Flash-Next-abliterated-UD-IQ3_XXS`** on your **Tesla PG500-216 (72-SM Volta V100 32GB)** + **AMD Ryzen 5 5600 / 62.7 GiB DDR4** using **NVIDIA Nsight Systems (`nsys`)**, **NVIDIA Nsight Compute (`ncu`)** (full hardware counters), `cuobjdump`, and Strata's internal stage profilers revealed five major bottlenecks for single-stream chat:

1. **`--mmap-experts` is the #1 end-to-end bottleneck on both prefill and decode.** Even with 62.7 GiB RAM available, `--mmap-experts` forces missed experts through the Linux file tier and disables pinned PCIe offload (`PCIe = 0.00`), causing **32.6% of total decode GPU time (`1.13 s / 3.47 s`)** to be spent spinning in `wait_flag_ge_kernel` (up to **19.5 ms** per single spin!) and causing cold 32K prefill to collapse to **635.9 tok/s** (58.8 GB SSD reads, 26% GPU idle bubbles). Switching to **`--resident-experts`** + Volta switches + **`STRATA_PF_WMMA=1 STRATA_PF_WMMA2=1`** + **`--ple-io mmap`** jumped **cold 32K prefill from 635.9 → 1,536.3 tok/s HTTP / 1,554.8 tok/s engine (2.42×, +141.6%; +11.9% faster than even the warm baseline!)** and **2K decode from 63.3–68.5 → 79.0 tok/s** (80.9–83.3 tok/s reasoning, 73.8 tok/s answer; **+15.3% to +24.8%**) with **zero code changes**. Adding `STRATA_ADAPT_OVERLAP_RESIDENT=1` eliminates the remaining `2.15–3.78 ms/window` adaptive swap wait (~85–88 tok/s on MTP alone).
2. **Prefill MoE kernels (`i8h_kernel` on Volta FP16 Tensor Cores) are 89–92% L1/Shared-Memory MIO-throttled**, utilizing only **26–32% of SM compute** and **2–8% of HBM2 bandwidth**. Enabling **`STRATA_PF_WMMA=1 STRATA_PF_WMMA2=1`** cuts `IQ2_S` gate/up kernel time by **29.2% (`1.44 → 1.02 ms`, 1.41×)** and `IQ4_NL` down by **21.5% (`659 → 517 µs`, 1.27×)** on `ncu`, lifting full 32K engine prefill by **+14.1% (`1,268.6 → 1,447.4 tok/s`)** end-to-end — while revealing a clear code-level gap: `gemm_iq_f16_w2_kernel` only covers `IQ2_S` and `IQ4_NL`, falling back to a 1-block/SM (`246 regs`, `85 KB SMEM`) kernel for the 21 `IQ3_XXS` layers.
3. **Decode pure GPU work (`~25 ms/window`) is dominated by low-bandwidth dense `Q6_K` GEMVs (~30% of real GPU time), `Q8_0` Hyper-Connections (18.6% at only 14.8% HBM2 BW), and wave-quantized VRAM MoE kernels (17.1% at only 14–17% HBM2 BW).** Several Volta-specific Strata switches (`STRATA_MMVQ_IL_PF=1`, `STRATA_Q8_INPLACE=1`, `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_ATTN_MERGE_V2=1`, `STRATA_GDN_SPLIT=1` with `--lookup-max-t 8`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`) are off by default (or silently dropped by `--lookup-max-t 12`) and cut verify window time from **30.85 ms → 23.80 ms (-22.9%)**.
4. **DFlash2 speculative drafting is unused.** Your config runs the older sequential MTP drafter (`--spec 4`, 2.15–2.42 accepted tokens/window, ~3.0–3.7 ms/window). Switching from `--mmap-experts` to `--resident-experts` unlocks **DFlash2** (`--draft dflash2 --spec 6`), which drafts up to 6 tokens in parallel (+20–37% decode speedup on V100/single-stream workloads).
5. **Your current `SC117 UD-IQ3_XXS` file is strictly suboptimal for V100 32GB + 62.7 GB RAM.** It consumes **46.8 GiB** of experts (identical byte count to **ISTA-DASLab `IQ3_S`**!) plus **3.6 GiB** of heavy `Q6_K` dense weights, while delivering `IQ3_XXS`-tier quality (Mean KL `~0.20` vs `IQ3_S`'s `0.144`).

---

## 1. Hardware Architecture Profile (`Tesla PG500-216` + Host)

Measured directly via CUDA runtime, custom bandwidth probes (`hw_probe.cu`, `ram_bw.c`), and `nvidia-smi`:

| Component | Measured / Exact Specification | Architectural Implication for Strata |
| --- | --- | --- |
| **GPU Model / Arch** | **Tesla PG500-216** (Volta `sm_70`) | **72 SMs** (binned GV100 vs 80 SMs on standard V100) — wave boundaries are multiples of `72 × blocks/SM`. |
| **SM Clock / Power Cap** | Max **1380 MHz** (base 1260 MHz), **250 W** cap *(was 200 W prior to reboot)* | Peak **101.7 TFLOPS FP16 Tensor Core**, **12.7 TFLOPS FP32**, **50.9 TOPS INT8 `dp4a`** (2× slower than FP16 TC; **no INT8/FP4 Tensor Cores**, **no `cp.async`**, **no BF16 TC**). |
| **VRAM / HBM2 Bandwidth** | **31.73 GiB** usable (32 GiB, ECC On), **1107 MHz** × 4096-bit = **1133.6 GB/s** peak, **983.0 GB/s** measured copy (**86.7%**) | **26% higher HBM2 clock** than standard 877 MHz V100-SXM2 (900 GB/s). Paired with 72 SMs, this card is **exceptionally bandwidth-rich per SM** (`15.7 GB/s/SM`). |
| **Caches / SM Resources** | **6.00 MiB L2**, **96 KiB SMEM/SM**, **65,536 regs/SM**, 7 Async Copy Engines | `>48 KiB` SMEM/block drops occupancy to 1 block/SM (12.5%); `>64 regs/thr` caps 256-thread blocks to `<=3` blocks/SM. |
| **PCIe Interconnect** | PCIe Gen3 x16: **13.09 GB/s** pinned H2D, **13.18 GB/s** pinned D2H | Streaming 24–36 GiB of non-resident experts per 32K chunk takes **1.8–2.8 s** hard floor over PCIe. |
| **CPU & System RAM** | AMD Ryzen 5 5600 (6C / 10 online vCPUs, **AVX2 only**, no AVX-512), **62.7 GiB DDR4** (**41.5 GB/s** read at 5–6 threads) | Strata runs 5 pool workers + 1 host thread (~22–26 GB/s effective expert throughput on AVX2). Plenty of RAM (**53 GiB available**) to pin the 23–37 GiB non-VRAM expert complement. |
| **Storage** | Kioxia BG4 512GB NVMe (LVM `dm-*`): ~50K–63K direct PLE rows/s | Strata assumes `dm-*` is SATA (0.45 GB/s). Direct PLE reads cost **~5.58 s** on a 32K prompt. |

---

## 2. Baseline Performance (32K Prompt + 2K Decode, Single Stream)

Measured on untouched production config (`strata-iq3_xxs.json`): Strata `0.2.23` (`strata` `0.1.69`), `Qwen3.8-Flash-Next-abliterated-UD-IQ3_XXS`, `--mmap-experts --kv int8 --spec 4 --spec-min-p 0.5 --max-context 131072 --vision`, `parallel=1`, greedy (`temperature=0`), realistic non-repetitive technical documentation prompt (~32,768 tokens) → 2,048 decode tokens (`1,536` reasoning + `494–512` answer):

| Run | Prompt Tokens (`cache_n=0`) | Prefill Speed | TTFT | 2K Decode Speed (Overall / Reason / Answer) | MTP Acceptance | GPU Cache Hit Rate | Storage Read / Decode File Wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline Run 1 (Cold page cache)** | 32,809 | **635.9 tok/s** | 51.26 s | **63.3 tok/s** *(64.6 / 59.6)* | 71.4% (1164/1631) | 95.2% | **58.8 GB SSD** / **14.16 s** wait |
| **Baseline Run 2 (Warm page cache)** | 32,819 | **1,372.9 tok/s** *(1,398.1 engine)* | 23.59 s | **68.5 tok/s** *(75.6 / 53.0)* | 75.8% (1264/1668) | 95.5% / 94.2% | **3.83 GB SSD** / **7.03 s** wait |
| **Internal Profiler Run (`STRATA_*_TIMING`)** | 32,768 | 744.0 tok/s *(cold after `cache_drop`)* | 43.70 s | 59.2 tok/s *(profiler event overhead)* | 70.8% (1083/1530) | 96.3% / 96.0% | **58.1 GB SSD** / **14.05 s** wait |

> [!IMPORTANT]
> On every server start with `--mmap-experts`, Strata's memory guard (`cache_drop.py`) intentionally evicts the OS page cache (`freed 47 GB`), guaranteeing that **the first 32K prompt after every start runs cold at ~636 tok/s**. Even on the warm Run 2, page-cache pressure still caused **9,543 major page faults (3.83 GB SSD reads)** and **7.03 seconds of decode file-tier wait** out of 29.6 seconds!

---

## 3. Nsight Systems (`nsys`) Timeline & Strata Stage Breakdown

### 3.1 Prefill (32K Prompt)

Captured via `nsys` (`--trace=cuda,nvtx --cuda-event-trace=false`) over 6s of steady-state 32K prefill (`nsys_prefill.nsys-rep`) and full 32,768-token `STRATA_PREFILL_TIMING=1`:

- **GPU Duty Cycle:** Only **74.0%** active (`3.284 s` busy / `4.437 s` span), with **26.0% (`1.153 s`) pure GPU idle bubbles** across 39 gaps >1 ms (max single gap: **124.3 ms**) waiting on host file-tier expert staging.
- **PCIe H2D Streaming:** `6,073 MB` over `473 ms` (**12.84 GB/s**, 98% of PCIe 3.0 x16 peak), `3,004` transfers averaging `2.02 MB`.
- **PLE SSD Reads:** **`5,582 ms`** (**~23.8% of warm 23.5s 32K prefill!**) spent in `--ple-io direct` random reads against the 26.8 GiB PLE table.
- **Top GPU Prefill Kernels (`nsys` % of active GPU compute time):**

| Rank | Kernel | Share of GPU Compute | Avg Time | Role |
| ---: | --- | ---: | ---: | --- |
| 1 | `i8h_kernel<22, true>` (`IQ2_S` gate/up) | **32.2%** | 3.35 ms | MoE experts on Volta FP16 TC (26/48 layers) |
| 2 | `cutlass_70_tensorop_s884gemm_f16_128x128` | **15.4%** | 1.22 ms | Dense FP16 Tensor Core GEMMs |
| 3 | `i8h_kernel<20, false>` (`IQ4_NL` down) | **12.7%** | 1.52 ms | MoE down projections on Volta FP16 TC (45/48 layers) |
| 4 | `prompt_attn_v70_kernel<1>` (int8 KV) | **12.3%** | **202.6 ms** | QSA sparse prompt attention (`mma.m8n8k4`, 12 layers = **2.43 s**) |
| 5 | `gdn_rec_cols_pipe_kernel` | **6.1%** | **33.4 ms** | GDN DeltaNet recurrence (FP32 SIMT, 36 layers = **1.20 s**) |
| 6 | `bf16_to_f16_kernel` | **2.9%** | 106 µs (×886) | Unvectorized scalar 16-bit BF16→FP16 conversion |
| 7 | `block_scores_thread_kernel` | **2.8%** | 363 µs (×256) | QSA indexer block scoring (FP32 SIMT, tiny grid) |
| 8 | `gr_write_norm_rs_kernel` + `gr_mix_r_kernel` | **4.7%** | 4.1–5.8 ms | Hyper-connection residual write/mix |
| 9 | `volta_s884gemm_fp16_128x256` / `256x128` | **2.8%** | 1.6–4.5 ms | cuBLAS FP16 GEMMs |

### 3.2 Decode (2K Single-Stream Token Generation)

Captured via `nsys --cuda-graph-trace=node` over 4.02s of steady-state decode (`nsys_decode.nsys-rep`) and `STRATA_DECODE_TIMING=1 STRATA_VERIFY_PROFILE=1`:

- **#1 Single Kernel in Entire Decode Trace:** `wait_flag_ge_kernel` = **32.6% of total GPU time (`1,131.6 ms` / `3,469 ms`)**, 12,130 launches, **max single spin = 19.54 ms**!
- **Per-Window Wall Breakdown (`35.93 ms/window`, avg `T=2.56`, `2.15 tok/window`):**
  - `verify`: **30.85 ms** (`waitCPU` **7.93 ms** [5.55 GDN + 2.38 QSA], per-layer host `jobs` **4.75 ms** + CPU **3.64 ms**, `PCIe = 0.00`)
  - `draft` (MTP): **3.33–3.69 ms**
  - `adapt join`: **1.65–2.37 ms** (file-tier swap reads!)
- **Pure GPU Work Inside Verify Window (`25.01 ms/window`, excluding `waitCPU`) vs 983 GB/s HBM2 Roofline:**

| Decode Stage (48 layers) | Measured (ms/win) | % of Pure GPU | Weight Bytes Read | HBM2 Floor (983 GB/s) | Effective HBM2 % |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Dense `Q6_K`/`Q8_0` (`qkv`, `out`, `shared`, `router`)** | **9.49 ms** | **37.9%** | ~2.71 GB | 2.76 ms | **29.1%** |
| **Hyper-Connections (`hc0` + `hc1` Q8_0)** | **4.64 ms** | **18.6%** | 0.68 GB | 0.69 ms | **14.8%** |
| **VRAM Resident Experts (`mode 8`)** | **4.52 ms** | **18.1%** | ~2.43 GB | 2.47 ms | **54.6%** |
| **Sync / Empty PCIe (`waitA`+`waitB`+`plan`+`PCIe grp`)** | **2.15 ms** | **8.6%** | ~0 GB | 0.00 ms | **Pure overhead** |
| **QSA Attention + Scores + TopK (`12L`)** | **1.15 ms** | **4.6%** | ~0.25 GB | 0.25 ms | **22%** |
| **LM Head (`Q6_K`, 106K active vocab)** | **1.02 ms** | **4.1%** | 0.52 GB | 0.53 ms | **52.0%** |
| **GDN Mixer (`conv + ab + z + rec`, `36L`)** | **1.00 ms** | **4.0%** | — | — | Latency/launch |
| **Copy + Combine** | **0.79 ms** | **3.2%** | — | — | Bandwidth/sync |

---

## 4. Nsight Compute (`ncu`) Hardware Counter Deep Dive

Full 20-pass hardware counter profiles collected via `ncu` (`SpeedOfLight`, `ComputeWorkloadAnalysis`, `MemoryWorkloadAnalysis`, `Occupancy`, `LaunchStats`, `SchedulerStats`, `WarpStateStats`, `InstructionStats`) across `ncu_prefill.ncu-rep`, `ncu_moe_dec.ncu-rep`, and `ncu_wmma2.ncu-rep`:

| Kernel | Phase | Duration | SM % | DRAM % (GB/s) | L1/SMEM % | Regs / SMEM | Ach Occ % (Waves/SM) | IPC / Issue Busy | Primary Hardware Bottleneck (`ncu`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| `i8h_kernel<22,1>` (`IQ2_S` GU) | Prefill | **1.44 ms** | 32.1% | 5.0% (57) | **89.4%** | 128 / 42.2 KB | 24.6% (8.33) | 1.32 / 33.1% | **MIO queue throttle (3.9 cyc/inst)** from 3 `LDS.64` per 2 `HMMA` + per-32 scale epilogue |
| `i8h_kernel<18,1>` (`IQ3_XXS` GU) | Prefill | **514.5 µs** | 26.5% | 2.3% (26) | **91.8%** | 105 / 43.3 KB | 24.0% (2.78) | 1.27 / 31.6% | **MIO throttle (5.1 cyc/inst)** + wave tail (2.78 waves) |
| `i8h_kernel<20,0>` (`IQ4_NL` D) | Prefill | **659.3 µs** | 29.7% | 8.6% (97) | **86.7%** | 105 / 40.2 KB | 24.5% (16.7) | 1.23 / 30.6% | **MIO throttle (5.0 cyc/inst)**, TC only 22.3% active |
| **`gemm_iq_f16_w2<22>`** (`PF_WMMA2`) | Prefill | **1.02 ms (-29%)** | **43.5%** | 6.2% (70) | 77.3% | 128 / 46.7 KB | 24.4% (15.6) | **1.91 / 47.8%** | **1.41× faster than `i8h<22>`**; 32×32 warp tile relieves MIO throttle |
| **`gemm_iq_f16_w2<20>`** (`PF_WMMA2`) | Prefill | **517.4 µs (-22%)** | **34.5%** | 13.9% (159) | 86.0% | 128 / 38.4 KB | 24.2% (31.1) | **1.43 / 35.7%** | **1.27× faster than `i8h<20>`** |
| `gemm_iq_f16_grouped<256>` (`IQ3_XXS`) | Prefill | **1.16 ms** | 25.4% | 3.8% (43) | 69.0% | **246 / 85.0 KB** | **12.5%** (6.67) | 1.25 / 31.4% | **1 block/SM occupancy cliff** (`246 regs`, `85 KB SMEM`) — missing `w2_kernel<18>`! |
| `cutlass_70_s884gemm_128x128` | Prefill | **250.9 µs** | 58.3% | 18.6% (207) | 63.2% | 236 / 32.8 KB | 12.2% (3.97) | 1.67 / 41.8% | Latency-limited at 12.5% occ (2 warps/sched); Shared/TC pipe 61.9% |
| `prompt_attn_v70_kernel<1>` | Prefill | **74.67 ms** *(12K)* | 41.1% | 1.4% (16) | 50.2% | **218 / 47.6 KB** | **12.5%** (171) | 1.65 / 41.2% | **12.5% occ (218 regs, 47.6 KB SMEM from hi+lo Q split)** + 1.74B non-fused FP32 ops |
| `gdn_rec_cols_pipe_kernel` | Prefill | **12.59 ms** *(12K)* | 58.1% | 6.4% (72) | 61.3% | 78 / 1.5 KB | **16.7%** (**0.44**) | 1.95 / 48.8% | **Grid=(192) = 0.44 waves/SM!** Only 16.7% achieved occ; FP32 SIMT (`gdn_tc.cuh` is `sm_80+` only) |
| `block_scores_thread_kernel` | Prefill | **101.5 µs** | **3.2%** | 0.5% (6) | 35.9% | 168 / 25.3 KB | 12.5% (**0.06**) | 1.73 / 43.3% | **Grid=(1,4,1) = 4 blocks on 72 SMs (94.4% GPU idle!)** |
| `gr_write_norm_rs_kernel` | Prefill | **2.16 ms** | 20.8% | **81.2% (916)** | 55.9% | 48 / 10.4 KB | 57.3% (137) | 0.83 / 20.8% | **Healthy HBM2-bound (916 GB/s = 93% of measured copy peak!)** |
| `native_gu_fused_kernel<22>` | Decode | **206.3 µs** | 41.1% | **13.8% (155)** | 62.0% | **72 / 20.7 KB** | 29.8% (**1.48**) | 2.32 / 58.1% | **Wave tail (1.48 waves -> 52% SMs idle on wave 2)** + ALU 52.7% + 72 regs caps to 3 blk/SM |
| `native_down_lds_kernel<20>` | Decode | **98.7 µs** | 43.4% | **16.8% (181)** | **78.1%** | 64 / 2.9 KB | 41.0% (**2.22**) | 2.18 / 54.8% | **L1/SMEM-bound (78.1%)** + wave tail (**2.22 waves**) |

---

## 5. Validated Optimization Results (Zero Code Changes)

All three A/B arms were validated end-to-end on the exact **32,768-token prompt (`cache_n=0`, fresh cold engine start) → 2,048-token decode** workload (`temperature=0`, single stream; full data in `ab_tuned_results.json`):

| Configuration | 32K Prefill Speed (HTTP / Engine) | TTFT | 2K Decode Speed (Overall / Reason / Answer) | Total Wall (32K+2K) | Verify Window | `jobs` / `adapt wait` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline (Cold, `--mmap-experts`)** | 635.9 tok/s | 51.26 s | 63.3 tok/s *(64.6 / 59.6)* | 83.6 s | 30.85 ms | 4.75 ms / 0.03 ms |
| **Baseline (Warm, `--mmap-experts`)** | 1,372.9 / 1,398.1 tok/s | 23.59 s | 68.5 tok/s *(75.6 / 53.0)* | 53.5 s | ~28 ms | ~3.5 ms / 0.03 ms |
| **Arm A (`--resident-experts` + Volta flags)** | 1,256.3 / 1,268.6 tok/s *(cold)* | 26.44 s | **78.7 tok/s** *(83.3 / 67.1)* | 52.45 s | **23.80 ms** | **0.22 ms** / 2.15–3.44 ms* |
| **Arm B (Arm A + `PF_WMMA=1 PF_WMMA2=1`)** | **1,425.2 / 1,447.4 tok/s** *(cold, +14%)* | **22.75 s** | **77.4 tok/s** *(80.6 / 68.9)* | 49.28 s | 25.21–26.70 ms | **0.25 ms** / 3.19–3.78 ms* |
| **Arm C (Arm B + `--ple-io mmap`)** | **1,536.3 / 1,554.8 tok/s** *(cold, **2.42×**)* | **21.19 s** | **79.0 tok/s (+15–25%)** *(80.9 / **73.8**)* | **47.08 s** | **24.75–25.15 ms** | **0.23 ms** / 2.50–2.69 ms* |

> [!TIP]
> **Two key discoveries from the A/B validation logs:**
> 1. **Missing `STRATA_ADAPT_OVERLAP_RESIDENT=1`:** In all three arms, Strata logged `STRATA_ADAPT_OVERLAP=1 is off: not in the resident RAM mode unless STRATA_ADAPT_OVERLAP_RESIDENT=1`, leaving **2.15–3.78 ms/window** sitting idle in `adapt wait`. Adding `STRATA_ADAPT_OVERLAP_RESIDENT=1` (bitwise exact) recovers another **~2.5 ms/window**, projecting **~85–88 tok/s** on MTP alone (before DFlash2!).
> 2. **Why Arm C (`--ple-io mmap`) won both prefill AND decode:** Switching PLE from `direct` to `mmap` shaved **1.56 seconds** off cold 32K prefill (`22.64 s → 21.08 s`, **1,554.8 tok/s** engine!), while adding only `0.75 ms/window` to decode `stage` time — easily absorbed inside the 79.0 tok/s decode run (with the answer phase jumping from **53.0–59.6 tok/s → 73.8 tok/s**). Startup time in `--resident-experts` mode is ~156 s (one-time load to pin 39.35 GiB complement into RAM; zero SSD expert reads thereafter).

---

## 6. Quantization Research for V100 32GB + 62.7 GB RAM + Ryzen 5 5600

| Quantization | Routed Experts | Dense Weights | VRAM Cache % (32GB V100) | Non-VRAM RAM Needed | Fits Pinned RAM (62.7G)? | Top-1 vs Q8_0 | Mean KL vs Q8_0 | Volta FP16 TC Prefill (`i8h_volta`) | Verdict for Your V100 Rig |
| --- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | --- |
| **ISTA-DASLab `Q2_0`** | 34.0 GiB | ~2.3 GiB | **~74%** | 8.8 GiB | Yes | 80.6% | 0.315 | Yes | Fastest possible (~95–115+ tok/s), weakest quality |
| **ISTA-DASLab `IQ2_XS`** | 35.5 GiB | ~2.5 GiB | **~70%** | 10.5 GiB | Yes | ~82.5% | ~0.240 | **Yes + full `W2`** | **Best pure-speed single-stream pick** (>98% VRAM hit rate, 34L `IQ2_S` + 48L `Q2_0`) |
| **ISTA-DASLab `IQ3_XXS`** | 40.0 GiB | ~2.7 GiB | **~62%** | 15.2 GiB | Yes | 84.5% | 0.202 | Yes | Strictly faster & 7 GiB smaller than your current file at same quality |
| **Your `SC117 UD-IQ3_XXS`** | 46.8 GiB | **3.6 GiB (`Q6_K`)** | **49.6%** | 23.6 GiB | Yes | ~84.5% | ~0.200 | Yes (mixed) | **Strictly dominated**: `IQ3_S` footprint + heavy `Q6_K` dense weights at `IQ3_XXS` quality |
| **ISTA-DASLab `IQ3_S`** | **46.8 GiB** | **~2.9 GiB** | **~52.6%** | 22.2 GiB | **Yes** | **87.7%** | **0.144** | **Yes** | **Best overall sweet spot** (same size as current, -29% KL, lighter dense, +350 VRAM slots) |
| **Unsloth `UD-IQ4_XS`** | 55.4 GiB | 4.5 GiB (`Q8_0`) | **~42%** | 32.4 GiB | **Yes** | **88.9%** | **0.101** | **Yes** | **Best quality that stays 100% in RAM + Volta TC** (pairs with `STRATA_Q8_INPLACE=1`) |
| **Unsloth `UD-Q4_K_XL`** | 71.7 GiB | 4.8 GiB (`Q8_0`) | **~32%** | **49.0 GiB** | **NO (SSD!)** | 93.1% | 0.056 | **NO (DP4A/FP16!)** | **Avoid on this box**: spills to SSD + loses Volta FP16 Tensor Core prefill (`i8_min_type`) |
| **Gyro-M (`TQ2_T`)** | 30.0 GiB | 4.5 GiB (`Q8_0`) | **~77%** | 7.0 GiB | Yes | ~85.5% | 0.157 | No (trellis) | Slower than `Q2_0`/`IQ3_S` on CUDA due to ALU-heavy trellis decode + `Q8_0` dense |

---

## 7. Prioritized Engineering Roadmap (Config Wins → Code-Level Kernel Wins)

### Tier 1 — Immediate Configuration & Runtime Wins (Zero Code Changes)
1. **Replace `--mmap-experts` with `--resident-experts` + `--ple-io mmap` + `--lookup-max-t 8`**: Eliminates SSD faults, 32.6% GPU spin-wait, and `1.56 s` of PLE direct I/O overhead (validated: **1,536.3 tok/s cold 32K prefill**, **79.0 tok/s 2K decode**).
2. **Add Volta single-stream `env` switches** to `strata-iq3_xxs.json`:
   - `STRATA_ADAPT_OVERLAP_RESIDENT=1` (overlaps adaptive RAM↔VRAM swaps in resident mode — bitwise exact, recovers `2.5–3.8 ms/window` → **~85–88 tok/s** on MTP)
   - `STRATA_PF_WMMA=1` + `STRATA_PF_WMMA2=1` (Volta FP16 TC `w2_kernel` — validated **+14.1% 32K prefill**)
   - `STRATA_MMVQ_IL_PF=1` (Volta hoisted-load `Q6_K` dense/head GEMVs — bitwise exact)
   - `STRATA_Q8_INPLACE=1` (in-place split-plane `Q8_0` dense packing at +0 MiB VRAM)
   - `STRATA_VERIFY_DEVICE_HITS=1` (on-device VRAM hit planning — bitwise exact)
   - `STRATA_ATTN_MERGE_V2=1` (batched-load QSA decode attention merge — bitwise exact)
   - `STRATA_GDN_SPLIT=1` (restores Volta's dropped split-GDN switch once `--lookup-max-t 8` is set)
   - `STRATA_GDN_REC_WARP=2` (chain-split GDN prefill recurrence)
   - `STRATA_Q8_GATHER_WIDE=0` (+11% V100 int8 KV gather)
3. **Enable DFlash2 (`--draft dflash2 --spec 6`) + `--draft-vocab en`** (if primarily English/code): Parallel 6-token drafting (+20–37% decode → **~100–115+ tok/s** projected on single stream) + 110 MiB VRAM freed for extra expert slots.
4. **Move Vision to CPU (`--vision cpu`)** if images are occasional: Reclaims **2,048 MiB VRAM** in `--resident-experts` mode = **+1,050 extra resident expert slots** (lifting VRAM hit rate from ~95% → ~97%+!).
5. **Switch model quant to ISTA-DASLab `IQ3_S`** (best balance) or **`IQ2_XS`** (max speed) or **Unsloth `UD-IQ4_XS`** (max quality without SSD/Volta-TC penalty).

### Tier 2 — High-Impact C++/CUDA Kernel Optimizations for Strata on V100 (`sm_70`)
1. **Add `IQ3_XXS` (`TY=18`) and `IQ3_S` (`TY=19`) to `gemm_iq_f16_w2_kernel` (`iq_kernels.cu:7716`):** Eliminates the 1-block/SM (`246 regs`, `85 KB SMEM`) fallback in `gemm_iq_f16_grouped_kernel`, giving the full 1.3–1.4× FP16 TC speedup across all 48 layers of `UD-IQ3_XXS`, `IQ3_S`, and `UD-IQ4_XS`.
2. **Widen `i8h_volta.cuh` warp tile from `16×32` to `32×32` (`2×2` `HMMA.884`) + double-buffer shared memory (`i8h_volta.cuh:14-227`):** Cuts LDS-to-HMMA ratio by 2×, relieving the 89–92% L1/SMEM MIO queue bottleneck proven by `ncu` while keeping bit-exact integer semantics.
3. **Extend `STRATA_Q8_INPLACE` split-plane packing to the 194 `hc_q8` Hyper-Connection matrices (`644 MiB`) + use `dp4a` (`fused_gr.cu:3053-3225`):** Targets the **18.6% pure-GPU decode hotspot** (`4.64 ms/window` currently running at only **14.8% of HBM2 bandwidth**!).
4. **Port `gdn_tc.cuh` chunked DeltaNet recurrence to Volta `mma.m8n8k4` (~64 KB SMEM) (`gdn_tc.cuh:32`):** Replaces the 0.44-wave FP32 SIMT recurrence (`1.20 s` per 32K prompt) with FP16 Tensor Cores.
5. **Fix `prompt_attn_v70_kernel` 12.5% occupancy (`218 regs`, `47.6 KB SMEM`) and `block_scores_thread_kernel` 4-block grid (`qsa_prompt_attn.cu:1519`, `qsa_select.cu:2263`):** Offering an opt-in single-FP16-Q mode (cutting Q SMEM in half and doubling occupancy to 25%) + Volta `m8n8k4` block scorer eliminates `~1.0–1.5 s` per 32K prompt.
6. **Vectorize `bf16_to_f16_kernel` (`uint4` 8-halves/thread) + pre-convert static BF16 weights on Volta load (`gemm.cu:905`):** Eliminates 886+ scalar launches (~3% of prefill GPU time).
7. **Eliminate 72-SM wave tail quantization in `native_gu_fused_kernel` (`1.48` waves, `72 regs`) & `native_down_lds_kernel` (`2.22` waves):** Reducing `native_gu_fused_kernel<22>` from `72 → <=64 regs/thr` raises occupancy from 3→4 blocks/SM (37.5%→50%) and smooths the 72-SM tail effect.

---

## 8. Deployed Upgrades: ISTA-DASLab `IQ3_S` + Vision CPU + DFlash2 + Custom `sm_70` Volta CUDA Kernels

### 8.1 Platform & Model Changes Applied
- **ISTA-DASLab `IQ3_S` (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, rev `ed59f92082b1e93c0e96d60a8b11aab089b52f09`):** Downloaded both GGUF shards (`54.82 GB` + `28.80 GB`) + `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (`0.91 GB`) into `/root/Strata-data/models/IQ3_S/`, verified all three SHA-256 digests, packed into `/root/Strata-data/packs/iq3_s/` with `expert-profile.bin`, and confirmed exact layer quant map (`20L IQ2_S`, `17L IQ3_XXS`, `10L IQ3_S`, `1L IQ4_XS` gate/up; `39L IQ4_NL`, `9L Q2_0` down).
- **DFlash2 Speculative Drafting:** Downloaded & SHA-256-verified `/root/Strata-data/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack` (`339.7 MB`, `625 MiB` VRAM + `212.9 MiB` draft head vs `952–1,082 MiB` for MTP) and `draft_vocab.bin`. Tuned `--draft-conf 0.50` for Volta single-stream decode (lifting draft acceptance from `57.4%` at default `0.35` to `68.4%` and decisively beating MTP).
- **Engine Room (`engine-control.service`, port `8090`) Vision GPU/CPU Toggle + `IQ3_S` Variant:**
  - Updated `server.py`, `index.html`, `app.js`, `style.css`, `selected.json`, `test_variants.py`, and `start.sh`.
  - Added allowlisted `vision_mode ∈ {gpu, cpu}` (default `cpu`). Selecting **CPU** sets `vision.gpu = false` and removes the `2,048 MiB` `--vram-reserve-mib` / `vram_elastic` holdback in resident mode, freeing ~1.8–2.0 GiB VRAM for additional resident experts.
  - Added **ISTA `IQ3_S`** (`iq3_s`, default `strata-iq3_s-1-131072`, `drafting: dflash2`) while retaining `sc117` (`UD-IQ3_XXS`, `drafting: mtp`) and `inkling`. All 3 unit tests in `test_variants.py` pass.
- **Resident Overlap Discovery:** Engine logs revealed `STRATA_VERIFY_DEVICE_HITS=1` automatically disables `STRATA_ADAPT_OVERLAP_RESIDENT=1` (`device-planned layers are on`). Setting `STRATA_VERIFY_DEVICE_HITS=0` unlocked `STRATA_ADAPT_OVERLAP_RESIDENT=1`, cutting adaptive swap wait from `2.5–3.8 ms/window` down to **`0.06 ms/window`**. Together with Vision CPU + DFlash2 + `STRATA_HC_Q8=1`, resident VRAM capacity rose from `11,507` slots (46.8%) to **`12,594` slots (51.2%, +1,087 experts)** and decode hit rate reached **`96.6–96.8%`**.

### 8.2 Native `sm_70` Build & Verified Volta CUDA Kernel Optimizations
Compiled natively for `sm_70-real` + host Zen 3 (`-DSTRATA_PORTABLE=OFF`, CUDA 12.9, GCC 14.2) into `/root/strata-release-0.2.23/build-sm70/strata` (**`54.0 MB`** vs `395.5 MB` 8-arch release binary, **7.3× smaller**; unmodified baseline preserved at `/root/strata-release-0.2.23/build-sm70/strata.baseline`, original `.cu` backups in `/root/strata-release-0.2.23/source/engine/.orig_backups/`):

| # | Kernel / File | Optimization | Microbenchmark Parity | Measured Speedup (V100 `sm_70`) |
| --- | --- | --- | --- | --- |
| **1** | `gemm_iq_f16_w2_kernel<21>` (`IQ3_S`) & `<18>` (`IQ3_XXS`) (`iq_kernels.cu`) | Added `w2_traits<21>`/`<18>`, `w2_dq_iq3_s`/`w2_dq_iq3_xxs`, and SMEM grid/sign table init (`44.6 KB` / `41.7 KB` SMEM → 2 blocks/SM on Volta), expanding `w2_kernel` gate/up coverage on `IQ3_S` from `20/48 (42%)` → **`47/48 (98%)`**. | `IQ3_S`: `max_abs=1.049e-3`, `rel_rms=1.711e-6`<br>`IQ3_XXS`: `max_abs=1.070e-3`, `rel_rms=1.692e-6` | **`IQ3_S`: `1.785 → 1.350 ms` (+32.2%, `22.55 → 29.82 TFLOPS`)**<br>**`IQ3_XXS`: `1.574 → 1.211 ms` (+30.0%, `25.58 → 33.25 TFLOPS`)** |
| **2** | `bf16_to_f16_vec8_kernel` (`gemm.cu`) | Vectorized scalar 2-byte/thread `bf16_to_f16_kernel` to 16-byte/thread `uint4` (8 elements/thread) when aligned and `n % 8 == 0`, preserving exact `±65504.0f` clamp & `__floats2half2_rn` rounding. | Bit-exact vs scalar `bf16_to_f16_kernel` | 8× fewer transactions & launches overhead across 886+ prefill conversions |
| **3** | `gr_down_q8_sm70_tc_kernel` & `gr_up_q8_sm70_tc_kernel` (`fused_gr.cu`, `STRATA_GR_Q8_SM70_TC=1`) | Volta FP16 Tensor Core (`wmma::mma_sync<16,16,16,__half,float>`, `0` stack spill, `63/76` regs, `20/25 KB` SMEM) path for `hc_q8` Hyper-Connections, gated to `T >= 5` so `T <= 4` keeps faster `sm70_v2`. *(Note: an earlier `dp4a` prototype was abandoned because Volta `I2F.S32` runs on the 1/4-rate XU pipe.)* | `cos = 0.9999993`, `rel_rms = 1.0–1.2e-3` vs `sm70_v2` | **`T=6`: `57.03 → 51.36 µs` (-10.0%)**<br>**`T=8`: `67.82 → 56.51 µs` (-16.7%)** |

### 8.3 End-to-End 5-Arm 32K Prompt (`32,768` exact, cold `cache_n=0`) + 2K Single-Stream Decode Benchmark

All 5 arms ran with cold process start (`cache_n=0`), `32,768` exact prompt tokens, `2,048` completion tokens (`1,553` reasoning + `495` answer), greedy (`temperature=0`), Vision CPU, `--resident-experts --ple-io mmap --lookup-max-t 8`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_VERIFY_DEVICE_HITS=0`, `STRATA_PF_WMMA=1`, `STRATA_PF_WMMA2=1` (raw logs in `iq3s_full_bench_results.json`):

| Configuration | Binary & Key Settings | Load Time | 32K Prefill (HTTP) | TTFT | 2K Decode (Overall) | Draft Acceptance | VRAM Hit Rate | Total Wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Baseline (Cold)** | `sc117 UD-IQ3_XXS`, shipped `0.1.69`, `--mmap-experts`, MTP, GPU Vision | — | `635.9 tok/s` | `51.26 s` | `63.3 tok/s` | `71.4%` (`1164/1631`) | `95.2%` | `83.60 s` |
| **Original Baseline (Warm)** | `sc117 UD-IQ3_XXS`, shipped `0.1.69`, `--mmap-experts`, MTP, GPU Vision | — | `1,372.9 tok/s` | `23.59 s` | `68.5 tok/s` | `75.8%` (`1264/1668`) | `95.5%` | `53.50 s` |
| **Arm 1 (`IQ3_S`, Shipped + DFlash2)** | Shipped `0.1.69`, DFlash2 `conf=0.35`, `HC_Q8=0` | `176.15 s` | `1,420.4 tok/s` | `22.99 s` | `76.5 tok/s` | `57.4%` (`1206/2102`) | `96.8%` | `49.67 s` |
| **Arm 2 (`IQ3_S`, Shipped + MTP)** | Shipped `0.1.69`, MTP `--spec 4`, `HC_Q8=0` | `165.61 s` | `1,430.9 tok/s` | `24.51 s` | `78.2 tok/s` | `74.3%` (`1154/1554`) | `96.5%` | `50.62 s` |
| **Arm 3 (`IQ3_S`, Custom `sm_70` + DFlash2)** | Custom `sm_70`, `SELECT_SIMT=2`, `GR_Q8_SM70_TC=1`, `HC_Q8=0`, DFlash2 `conf=0.35` | `149.18 s` | **`1,599.3 tok/s`** *(1,615.9 eng)* | **`20.40 s`** | `76.0 tok/s` | `57.4%` (`1201/2094`) | `96.5%` | `47.27 s` |
| **Arm 4 (`IQ3_S`, Custom `sm_70` + `HC_Q8` + DFlash2 `0.50`) — DEPLOYED** | Custom `sm_70`, **`STRATA_HC_Q8=1`**, `GR_Q8_SM70_TC=1`, `SELECT_SIMT=2`, **DFlash2 `--draft-conf 0.50`** | **`143.12 s`** | **`1,492.0 tok/s`** *(1,507.7 eng)* | **`21.86 s`** | **`82.0 tok/s`** *(85.2 reason / 73.5 ans)* | **`68.4%`** (`1193/1745`) | **`96.6%`** (`12,594` slots) | **`46.79 s`** |
| **Arm 5 (`IQ3_S`, Custom `sm_70` + `HC_Q8` + MTP)** | Custom `sm_70`, `STRATA_HC_Q8=1`, MTP `--spec 4` | `151.13 s` | `1,483.2 tok/s` | `22.06 s` | `79.0 tok/s` | `71.7%` (`1110/1549`) | `96.7%` | `47.84 s` |

> [!TIP]
> **Round-1 Deployed Configuration (`strata-iq3_xxs.json`):** **Arm 4** reached `1,492.0 tok/s` prefill, `82.0 tok/s` decode, and `46.79 s` total wall time. **Superseded by Round 2 (Arm 6b) below.**

---

## 9. Round-2 Volta `sm_70` Prefill & Decode CUDA Kernel Optimizations

Re-profiling **Arm 4** with `nsys` (`nsys_arm4_prefill.nsys-rep`, `nsys_arm4_decode.nsys-rep`) and `ncu` exposed five additional Volta-specific bottlenecks across prefill and decode:
- **Prefill:** `prompt_attn_v70_kernel<1>` (`16.9%`, `200.8 ms × 12 layers = 2.41 s`, 1 block/SM due to `47.6 KB` SMEM and redundant `qh+ql` / `ph+pl` 22-bit split passes against 7-bit INT8 KV); `gemm_iq_f16_grouped_kernel` fallback (`3.1%`) on the remaining `9L Q2_0` + `1L IQ4_XS` MoE layers; and `STRATA_EXPERIMENTAL_SM60=ON` silently disabling `Gemm::bf16_converts_x()` (`m.xn_f16`), forcing 20 sliced split-K GEMMs + duplicate BF16→FP16 conversions on every HC projection.
- **Decode:** `gr_down_q8_sm70_v2` + `gr_up_q8_split_v2` (`12.0%` of decode GPU time, only `14–16%` of HBM2 BW due to 34-byte unaligned `Q8_0` shuffles and Volta 1/4-rate `I2F.S32` XU stalls); and missing `Q6_K` `ncols=1` (`kIl1Rows_70`) and suboptimal `cls=1` `T=4` (`kIlPf_70`) entries in Volta's MMVQ dispatch tables.

### 9.1 Round-2 Kernel Implementations & Microbenchmark Verification

| # | Area | Kernel / File | Optimization | Microbenchmark Parity | Measured Speedup (V100 `sm_70`) |
| --- | --- | --- | --- | --- | --- |
| **1** | **Prefill** | `prompt_attn_v70_f16q_kernel` (`qsa_prompt_attn.cu`, `STRATA_QSA_PF_F16Q=1`) | Drops redundant `S.ql` / `ph+pl` split on INT8 KV (`KV_MODE==1`), unions disjoint `k`/`s` and `part`/`v` SMEM lifetimes (`47.6 KB → 28.1 KB`), prefetches `V` under softmax, and lifts occupancy **1 → 3 blocks/SM** (`REG: 140`, `STACK: 0`). | `cos = 0.999999821`, `rel_rms = 2.278e-4`, `max_abs = 2.910e-5` vs split `hi+lo` | **`25.01 → 14.95 ms`** (**+67.3% / 1.67×**; `200.1 → 119.6 ms` per 32K layer, **`-0.97 s`** across 12 QSA layers) |
| **2** | **Prefill** | `gemm_iq_f16_w2_kernel<23>` (`IQ4_XS`) & `<42>` (`Q2_0`) (`iq_kernels.cu`) | Adds `w2_traits<23>/<42>` (`46.6 KB` / `32.3 KB` SMEM → 2 blocks/SM) and LUT/register-mux dequant, bringing `w2_kernel` coverage on `IQ3_S` to **`96/96 = 100%`** of all MoE layers. | `IQ4_XS`: `rel_rms = 1.662e-6`<br>`Q2_0`: `rel_rms = 6.596e-7` (identical to ref) | **`IQ4_XS`: `1.710 → 1.344 ms` (+27.2%, `23.55 → 29.97 TFLOPS`)** |
| **3** | **Prefill** | `Gemm::bf16_converts_x()` & `Gemm::bf16()` (`gemm.cu`) | Re-enables `m.xn_f16` on Volta (`bf16_path() == 1`, still `false` on Pascal) and skips `kXSliceElems` slicing when `x_f16 == true`, turning 20 sliced `hc_down`/`hc_inject` GEMMs into 1 un-sliced FP16 Tensor Core GEMM. | Bit-exact FP16 GEMM path | Eliminates 100% of `xn16` BF16→FP16 conversions & 19× `W` re-reads (erases the entire `1.45 s` `HC_Q8` prefill gap!) |
| **4** | **Decode** | `gr_down_q8_sp_dp4a_kernel` + `gr_up_q8_sp_dp4a_kernel` (`native_dense.cpp`, `fused_gr.cu`, `STRATA_HC_Q8_SP=1`) | Repacks `hc_q8` weights at load into split-plane layout (`int8 qs[nb*32]` + `fp16 d[nb]`, **`+0.0 MiB` VRAM**), replacing unaligned 34B shuffles + XU `I2F.S32` with 16-byte coalesced `uint4` loads + in-SMEM `Q8_1` `__dp4a` (`REG: 32`, `STACK: 0` on `up`). | `mixed`: `cos = 0.99998569`, `rel_rms = 5.38e-3`<br>`inject`: `cos = 1.00000000`, `rel_rms = 1.57e-7` | Full `fused_gr_read_multi` (`down+mid+up`): **`T=1`: `32.7 → 24.2 µs` (-25.9%)**, **`T=4`: `45.5 → 36.3 µs` (-20.2%)**, **`T=6`: `56.8 → 43.3 µs` (-23.7%)**, **`T=8`: `67.5 → 51.5 µs` (-23.8%)** |
| **5** | **Decode** | Volta `Q6_K` MMVQ tables `kIl1Rows_70` & `kIlPf_70` (`native_mmvq.cu`) | Adds `Q6_K` `ncols=1` (`R=2, pf=4`) to `kIl1Rows_70` / `il_pf_table`, and tunes `ncols=4, cls=1` (`2560 × 2560`) to `R=1, pf=4`. | Bit-exact vs baseline `native_mmvq` | **106K `Q6_K` head `T=1`: `385.2 → 277.5 µs` (`804.5 GB/s`, +38.8%)**<br>**`2560 × 2560` `T=4`: `15.49 → 12.83 µs` (+20.7%)** |

*(Note: we also tested forcing `native_gu_fused_kernel<22>` to 4 blocks/SM via `__launch_bounds__(256, 4)`, which lowered regs `72 → 64` but introduced a `STACK: 32` local-memory spill across 20 layers and limited Arm 6 decode to `82.8 tok/s`. Reverting that constraint to `STACK: 0` in Arm 6b immediately jumped decode from `82.8 → 86.9 tok/s`!)*

### 9.2 End-to-End 32K Prompt (`32,768` exact, cold `cache_n=0`) + 2K Single-Stream Decode Progression

Raw results stored in `round2_bench_results.json` and `round2_arm6b_result.json`:

| Configuration | Load Time | 32K Prefill (HTTP / Engine) | TTFT (HTTP / Engine) | 2K Decode (Overall / Reason / Answer) | Draft Acceptance | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original Baseline (Cold, `sc117`)** | — | `635.9 tok/s` | `51.26 s` | `63.3 tok/s` *(64.6 / 59.6)* | `71.4%` (MTP) | `83.60 s` |
| **Original Baseline (Warm, `sc117`)** | — | `1,372.9 tok/s` *(1,398.1)* | `23.59 s` | `68.5 tok/s` *(75.6 / 53.0)* | `75.8%` (MTP) | `53.50 s` |
| **Arm 1 (`IQ3_S`, Shipped `0.1.69` + DFlash2)** | `176.15 s` | `1,420.4 tok/s` *(1,433.3)* | `22.99 s` | `76.5 tok/s` *(76.8 / 75.6)* | `57.4%` (`1206/2102`) | `49.67 s` |
| **Arm 4 (Round 1 Custom `sm_70`, `HC_Q8=1`)** | `143.12 s` | `1,492.0 tok/s` *(1,507.7)* | `21.86 s` / `21.76 s` | `82.0 tok/s` *(85.2 / 73.5)* | `68.4%` (`1193/1745`) | `46.79 s` |
| **Arm 7 (Round 2 Custom `sm_70`, `HC_Q8=0`)** | `155.15 s` | `1,711.5 tok/s` *(1,729.8)* | `19.08 s` / `18.97 s` | `77.7 tok/s` *(76.9 / 80.2)* | `68.2%` (`1177/1726`) | `45.36 s` |
| **Arm 6 (Round 2 Custom `sm_70`, `HC_Q8_SP=1` w/ spill)** | `157.13 s` | **`1,726.0 tok/s` *(1,747.2)*** | **`19.18 s` / `19.09 s`** | `82.8 tok/s` *(85.5 / 75.3)* | `66.8%` (`1201/1799`) | `43.88 s` |
| **Arm 6b (Round 2 Zero-Spill — DEPLOYED)** | **`143.09 s`** | **`1,718.5 tok/s` *(1,739.6)*** | **`20.28 s` / `18.87 s`** | **`86.9 tok/s` *(92.4 / 73.2)*** | **`71.7%`** (`1285/1792`) | **`43.83 s`** |

> [!NOTE]
> Round-2 Arm 6b has been superseded by **Round 3 (`r3a`)** below.

---

## 10. Round-3 Volta `sm_70` Tensor Core GDN, Split-K QSA Decode & CPU/PCIe Tail Tuning

Profiling Arm 6b's remaining hotspots uncovered two high-impact Volta Tensor Core opportunities and clarified the CPU vs PCIe Gen3 x16 offload trade-off:
- **Prefill GDN Recurrence FP32 Wall (`1.10 s` across 36 GDN layers):** Microbenchmarking `gdn_rec_cols_pipe_fast` (`28.0–29.7 ms/layer`), a 2-barrier `float4` variant (`27.9 ms`), `gdn_rec_kh_kernel` (`41.1 ms` due to 1 block/SM), and a 0-barrier warp-shuffle variant (`31.2 ms`) proved token-by-token FP32 recurrence hits V100's 12.7 TFLOPS FP32 ALU floor (`~180 GFLOPs/layer`). Moving the WY chunked DeltaNet scan (`GCH=32`) onto Volta's `112 TFLOPS` FP16 Tensor Cores (`mma.sync.aligned.m8n8k4`) breaks that wall by **`2.16×`**.
- **Decode QSA Attention (`attn_chunk_kernel_pre75`) & `hc_q8_sp` `T=4` Spill:** Volta lacked a split-K Tensor Core decode attention path (`qsa_decode_attn_split` gated on `cc >= 80`), and `gr_down_q8_sp_dp4a_kernel<4>` still carried a `STACK: 16` spill under `__launch_bounds__(256, 4)`.
- **Decode CPU vs PCIe Expert Split:** On this host, 6-core Ryzen 5 5600 AVX2 CPU experts run at **`20.5–22.2 GB/s` (`92–100 µs/expert`)**, faster than PCIe Gen3 x16 (`13.1 GB/s`, fetched synchronously on the compute stream in `pcie_mode=2`). Meanwhile `STRATA_VERIFY_DEVICE_HITS=1` disables `STRATA_ADAPT_OVERLAP_RESIDENT`, adding `+2.0–2.8 ms/window` of `adapt wait`. Keeping `STRATA_VERIFY_DEVICE_HITS=0` with auto `pcie_frac` (`0.30–0.35`) and 6 physical cores remains optimal.

### 10.1 Round-3 Kernel Implementations & Microbenchmark Verification

| # | Area | Kernel / File | Optimization | Microbenchmark Parity | Measured Speedup (V100 `sm_70`) |
| --- | --- | --- | --- | --- | --- |
| **1** | **Prefill** | `gdn_tc70_prep_kernel` + `gdn_tc70_scan_kernel` (`gdn_tc_v70.cuh`, `kernels.cu`, `STRATA_GDN_TC_V70=1`) | Volta `mma.sync.aligned.m8n8k4` chunked DeltaNet (`GCH=32`, 48 blocks = 1 wave, 8 warps/block): quadpair-split state `s[8][8]` in registers (`0` spills), `f16x3` Gram + pre-transposed `K^T` in `prep`, 2-shuffle `tile_to_a8`, dynamic `2^e` exponent scaling, and software-pipelined `ch+1` register loads overlapped with state update (`~30.5 MB` scratch). | `out`: `cos = 0.999999925`, `rel_rms = 3.87e-4`<br>`state`: `cos = 0.999999933`, `rel_rms = 3.66e-4` | **`27.98 → 12.97 ms/layer`** (**2.16× / -53.7%**; `1.007 → 0.467 s` across 36 layers, **`-540 ms`**) |
| **2** | **Prefill** | `gdn_conv_w_kernel` (`kernels.cu`, `STRATA_GDN_CONVL2=2`) | Enables Strata's fused warp-vectorized `float4` causal conv1d + L2-norm kernel (`82 KB` vs `114 KB/tok` HBM2 traffic). | FP32-level (warp-shuffle L2 sum order) | **`5.13 → 2.95 ms/layer`** (**-42.5%**; **`-79 ms`** across 36 layers) |
| **3** | **Prefill** | `gr_mix_r_vec4_kernel` (`kernels.cu`) | 16-byte `float4` vectorized `gr_mix_r` with `uint2` packed BF16/FP16 output stores, auto-dispatched when aligned. | **Bit-exact** (`0` mismatches across `32768 × 2560`) | **`4.04 → 3.56 ms`** (**-12.0%**, **`944 GB/s` = 96% HBM2 peak**, **`-47 ms`** across 96 halves) |
| **4** | **Decode** | `prompt_attn_v70_f16q_kernel<true>` + `decode_attn_merge_kernel` (`qsa_prompt_attn.cu`, `STRATA_QSA_SPLIT_ATTN=1`) | Enables Volta `m8n8k4` split-K INT8-KV decode attention for `T >= 2` (up to 20 splits targeting 3 blocks/SM; `T=1` stays on `attn_chunk_kernel_pre75`). | `cos = 0.99999997`, `rel_rms = 2.25e-4`, `max_abs = 2.1e-5` | **`T=2`: `-12.4%` (`43.3 → 38.0 µs`)**<br>**`T=4`: `-44.0%` (`79.1 → 44.3 µs`)**<br>**`T=6`: `-49.2%` (`104.3 → 53.0 µs`)**<br>**`T=8`: `-54.8%` (`134.6 → 60.8 µs`)** |
| **5** | **Decode** | `gr_down_q8_sp_dp4a_kernel<4>` (`fused_gr.cu`) | Tightened launch bounds `(T <= 4) ? 4 : 3` → `(T <= 3) ? 4 : 3`, eliminating the `STACK: 16` spill at `T=4` (`REG: 80, STACK: 0`). | Bit-exact vs Round-2 `sp_dp4a` | **`T=4`: `34.12 → 33.25 µs`** (`-2.5%`) |

### 10.2 End-to-End 32K Cold Prompt (`32,768` exact, `cache_n=0`) + 2K Decode Progression

Raw results stored in `round3_bench_results.json` and `round3b_bench_results.json`:

| Configuration | 32K Prefill (HTTP / Engine) | TTFT (HTTP) | Per-Window Decode (Reason / Answer) | 2K Decode (Overall / Reason / Answer) | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Original Baseline (Cold, `sc117`)** | `635.9 tok/s` | `51.26 s` | — | `63.3 tok/s` *(64.6 / 59.6)* | `83.60 s` |
| **Arm 6b (Round-2 Winner)** | `1,718.5` / `1,739.6 tok/s` | `20.28 s` | `32.22` / `29.46 ms/win` | `86.9 tok/s` *(92.4 / 73.2)* | `43.83 s` |
| **Arm `r3a` (Round-3 GPU Kernels — DEPLOYED)** | **`1,793.3` / `1,813.7 tok/s`** | **`18.19 s`** | **`29.21` / `26.56 ms/win`** | `81.3 tok/s` *(81.8 / **79.8**)* *(avg T 3.08)* | **`43.32 s`** |
| **Arm `r3b` (`r3a` + 9T SMT + `--pcie-frac 0.65`)** | **`1,801.1` / `1,821.4 tok/s`** | **`18.12 s`** | `31.31` / `29.19 ms/win` | `79.7 tok/s` *(81.4 / 75.0)* | `43.74 s` |
| **Arm `r3c` (`r3a` + 9T SMT + `--pcie-frac 1.0`)** | `1,746.0` / `1,780.6 tok/s` | `18.56 s` | `40.83` / `34.83 ms/win` | `72.2 tok/s` *(76.5 / 61.7)* | `46.95 s` |
| **Arm `r3d` (`r3a` + `VERIFY_DEVICE_HITS=1`)** | `1,744.0` / `1,757.6 tok/s` | `18.78 s` | `29.45` / `27.90 ms/win` | `82.0 tok/s` *(80.2 / **88.1**)* | `43.62 s` |
| **Arm `r3e` (`r3d` + `QSA_SPLIT_ATTN=0`)** | `1,793.4` / `1,818.1 tok/s` | `21.60 s` | `33.00` / `31.32 ms/win` | `82.7 tok/s` *(84.5 / 77.7)* | `46.34 s` |

> [!IMPORTANT]
> **Deployed Production Winner — Round 3 (`r3a`) (`strata-iq3_xxs.json`):** Runs `/root/strata-release-0.2.23/build-sm70/strata` with all Round-1/2/3 Volta `sm_70` kernels enabled (`STRATA_GDN_TC_V70=1`, `STRATA_GDN_CONVL2=2`, `STRATA_QSA_SPLIT_ATTN=1`, `STRATA_QSA_PF_F16Q=1`, `STRATA_HC_Q8=1`, `STRATA_HC_Q8_SP=1`, `STRATA_PF_WMMA=1`, `STRATA_PF_WMMA2=1`, `STRATA_SELECT_SIMT=2`, `STRATA_SM70_TABLE=1`, `STRATA_MMVQ_IL_PF=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_VERIFY_DEVICE_HITS=0`, Vision CPU, DFlash2 `--draft-conf 0.50`).
> - **32K Cold Prefill:** **`1,813.7–1,821.4 tok/s` engine / `1,793.3–1,801.1 tok/s` HTTP** (`18.12–18.19 s` TTFT) — **`2.82×` faster than original cold baseline (`635.9 tok/s`)** and **`+4.3–4.8%` (`-769 to -845 ms`) faster than Round-2 Arm 6b**.
> - **Per-Window Decode Latency:** Dropped **`-9.3%` in reasoning (`32.22 → 29.21 ms/win`)** and **`-9.8%` in answer (`29.46 → 26.56 ms/win`, lifting answer decode `+9.0%` from `73.2 → 79.8 tok/s` at matched `avg T = 2.76–2.79`)**. *(Reasoning tok/s varies between `81.8` and `92+ tok/s` across runs with DFlash2's accepted tokens/window: `2.39` in `r3a` vs `2.98` in Arm 6b; at `2.98 tok/win`, `29.21 ms/win` corresponds to `~100 tok/s`.)*
> - **End-to-End 32K + 2K Wall Time:** **`43.32 s`** — new all-time best (**`1.93×` faster than the `83.60 s` cold baseline**).

---

## 11. 30-Minute Live Production Workload Profile (`2026-12-01`)

A non-invasive 30-minute synchronized capture (`1,801.4 s`, `884` 2-second samples, `107` completed real requests) was recorded against the live deployed Round-3 production instance (`--max-context 262144`, `kv=int8`, `11,669` GPU expert slots / `22.14 GiB` VRAM + `39.08 GiB` page-locked RAM complement, `--ple-io mmap`, DFlash2 `--spec 6 --draft-conf 0.50`) using `live_profile_30m.py`. Raw data is stored in `live_profile_30m_summary.json`, `live_profile_30m_samples.jsonl`, and `live_profile_30m_metrics_reqs.json`.

### 11.1 Real-Workload Time Budget & Throughput

| Metric | 30-Minute Live Production Measurement |
| --- | --- |
| **State Time Split** | **`68.3%` `generating`** (`1,269.92 s` = **`89.2%`** of active engine time) / **`9.7%` `reading`** (`154.51 s` = `10.8%` active) / **`21.9%` `idle`** |
| **Requests & Stability** | `107 / 107` clean `stop` finishes, `0` reasoning recoveries, `0` ECC errors (`corr=0`, `uncorr=0`), `0` expert file reads (`file_blobs=0`) |
| **Context Distribution** | `38,664 – 243,238` tokens (`p25 = 66.3K`, `p50 = 180.3K`, `p75 = 220.6K`); **`53.3%` (`57/107`) > 128K** (256K preset required) |
| **KV Prefix Reuse** | **`98.70%`** (`15,447,217 / 15,651,205` prompt tokens reused; `203,988` new tokens read) |
| **Decode Speed (Weighted)** | **`76.64 tok/s`** (`97,332` tokens in `1,269.92 s`; per-req `p10 = 62.5`, `p50 = 72.7`, `p90 = 85.5`, `max = 99.1 tok/s`) |
| **DFlash2 + Suffix Drafting** | **`64.07%`** overall acceptance (`62,145 / 96,990`, `~2.75 tok/win`); suffix drafts accepted `9,041 / 11,600` (`77.9%` across `2,832` windows) |
| **Prefill Speed (Weighted)** | **`1,320.2 tok/s`** overall; cold `109.7K` prompt hit **`2,220.3 tok/s`** (`49.39 s`), cold `38.7K` hit **`1,887.6 tok/s`** (`20.48 s`), `12.2K` @ `203.5K` ctx hit **`1,727.9 tok/s`** (`7.09 s`) |
| **Interactive TTFT** | `p50 = 0.74 s`, `p90 = 1.42 s` (`50 ms` median gap from `prompt_ms` to first token); short turns (`<4K`, `104/107` reqs) fit `450 ms + 0.707 ms/tok` |

**Flat Decode Scaling Across Context (`32K → 243K`, `gen >= 200`):**

| Context Bucket | Requests | Generated Tokens | ~ms/window | tok/window | Weighted Decode | Avg VRAM Hit Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `32K – 64K` | 16 | 14,294 | `34.56 ms` | 2.59 | **`74.96 tok/s`** | `94.12%` |
| `64K – 128K` | 19 | 24,031 | `35.77 ms` | 2.67 | **`74.70 tok/s`** | `94.01%` |
| `128K – 192K` | 8 | 25,654 | `35.02 ms` | 2.93 | **`83.76 tok/s`** | `95.07%` |
| `192K – 256K` | 34 | 30,665 | `37.25 ms` | 2.76 | **`74.05 tok/s`** | `92.63%` |

### 11.2 Synchronized GPU & Host Telemetry by Engine State

| State | Time % | GPU Power (avg / max) | GPU / HBM Temp (max) | SM Clock (min / med) | Power Throttle | CPU Host0 / 5 Workers / 4 SMT | Kernel `sys` % | IRQs/sec (med / avg) | NVMe Read (avg / max) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`generating`** | `68.3%` | `135.8 W / 168.7 W` | `69 °C / 69 °C` | `1380 / 1380 MHz` | `0 / 604` (**0%**) | `97.2% / 97.5% / 32.3%` | `7.4%` (`9.9%` in storm) | `1,253K / 959K` | `3.11 / 9.68 MB/s` |
| **`reading`** | `9.7%` | `167.3 W / 304.6 W` | `76 °C / 74 °C` | `1237 / 1380 MHz` | `9 / 86` (`1.0%` total) | `84.0% / 46.5% / 19.2%` | `7.9%` | `357K / 416K` | `5.22 / 101.8 MB/s` |
| **`idle`** | `21.9%` | `47.5 W / 70.4 W` | `63 °C / 63 °C` | `1260 / 1260 MHz` | `0 / 194` (0%) | `18.3% / 24.1% / 17.1%` | `7.1%` | `10K / 97K` | `0.63 / 23.5 MB/s` |

### 11.3 Real-Workload Bottlenecks & Actionable Findings

1. **Primary Decode Bottleneck — CPU AVX2 Expert Misses at 47.5% VRAM Coverage (`11,669 / 24,576` slots):**
   - During decode (`89.2%` of active engine time), the 5 AVX2 CPU workers (`2,4,5,7,9`) + host (`0`) sit pinned at **`97–100%` user CPU**, while the V100 runs at only `135.8 W` (`54%` of TDP), `25.6%` HBM2 util, and `1380 MHz` locked.
   - Live VRAM expert cache hit rate averaged **`92.91%`** (`min 84.9%`, `max 96.5%`), with `1.35%` PCIe miss share, **`4,396,599` RAM expert blobs** computed on CPU, and **`297,938` VRAM↔RAM adaptive swaps** (`165.5 swaps/s`, `2,811/req` avg).
   - Window latency tracks hit rate directly (`gen >= 200`): **`33.40 ms/win` at `HR >= 95%`** → `36.27 ms/win` (`93–95%`) → `43.27 ms/win` (`90–93%`) → **`56.15 ms/win` at `HR < 90%`** (~`+3–4 ms/win` per `-1%` hit rate).
   - **Optimization levers (next restart):** Reclaim unused VRAM reserve (`--vram-reserve-mib 400` vs default `700`, since `828 MiB` sits free on headless Linux → `~+160` slots), test `--kv-grow` (elastic KV gives unused VRAM to the expert cache on the `46.7%` of turns below 128K), or evaluate `--kv k8v4` / `--kv q4_0` (frees `~0.85–1.8 GiB` = `~+450–950` slots; note Round-3 `STRATA_QSA_SPLIT_ATTN=1` targets `int8` KV).

2. **Host Kernel Discovery — Linux `kcompactd0` Proactive Compaction TLB Shootdown Storm (`1.26B` IPIs in 30 min):**
   - `/proc/interrupts` captured **`1,263,453,464` `TLB` shootdown IPIs (`701.9K/s` avg; `1.34M/s` across `71%` of decode samples)** hitting **exclusively Strata's 6 active CPUs (`0, 2, 4, 5, 7, 9`)** at `~150K–223K` interrupts/sec per core.
   - Root cause verified in `/proc/vmstat`: `vm.compaction_proactiveness = 20` + `THP defrag = defer` repeatedly wakes `kcompactd0` (`compact_daemon_wake = 19,721`, `compact_daemon_migrate_scanned = 1.24B`, `compact_isolated = 997M`) to defragment `~7–8 GiB` of remaining free RAM fragmented around Strata's `39.08 GiB` of unmovable `cudaHostRegister`-pinned 4 KiB pages. Live checks showed `140K–235K` pages/s isolated with **`96–100%` compaction failure (`compact_ok=0..2, fail=48`)**, raising host `sys` CPU from **`1.32%` (`LO_IRQ`) to `9.87%` (`HI_IRQ`)** (~1 full logical CPU core wasted).
   - **Zero-restart host fix:** Set `sysctl -w vm.compaction_proactiveness=0` and `echo never > /sys/kernel/mm/transparent_hugepage/defrag` on the Linux host (Proxmox host if inside LXC).

3. **Minor SMT Thread Contention (`strata-lookahead` on Worker Sibling CPUs `10`/`11`):**
   - `strata-lookahead` consumed `31–48%` CPU on logical CPUs `10` and `11`, which are SMT siblings of AVX2 workers `strata-pool-1` (`cpu4`) and `strata-pool-2` (`cpu5`). Passing `--aux-cpus 6` (next restart) pins auxiliary/CUDA threads onto `cpu6` (sibling of `strata-host` on core `0`, which has idle headroom).

4. **Confirmed Non-Bottlenecks:**
   - **GPU Power & Thermals:** `0%` throttling during decode; `SW Power Cap (0x4)` appeared in only `9 / 884` samples (`1.0%` of wall time, only during the `109.7K` and `38.7K` cold prefills; max `76 °C` GPU / `74 °C` HBM2). Confirms a 350W VBIOS mod would yield `<0.5%` real-world gain.
   - **PLE `--ple-io mmap` & Swap:** Steady-state `5,026 MB` NVMe reads across 30 min (`3.11 MB/s` decode avg, only `33` major faults, `0.1%` iowait), `MemAvailable` stable at `7.11–8.71 GiB`, `swap_used` flat at `1.71–1.77 GiB`, and conversation SSD spill holding `4` parked sessions (`749.6 MiB`).

### 11.4 Post-Compaction Fix & 256K (`--kv int8`) A/B Tuning Verification

Applying `vm.compaction_proactiveness=0` and `THP defrag=never` on the Linux host immediately reduced active-decode TLB shootdown IPIs from **`1,340,375/s` → `53–82/s` (`-99.99%`)**, `kcompactd0` isolated pages from `140K–235K/s` → **`0/s`**, and host kernel `sys` CPU from **`9.87%` → `0.5–0.8%`**.

With the workload idle, a 6-arm controlled 256K (`--max-context 262144 --kv int8`, cold 32K prompt + 2K decode) A/B sweep (`run_256k_ab.py`, `run_256k_ab2.py`; raw results in `ab_256k_results.json` and `ab_256k_round2_results.json`) tested every non-KV-quantization lever:

| Arm (all `--max-context 262144 --kv int8`) | Expert Slots / Free VRAM | 32K Prefill (HTTP / Engine) | 19-tok Turn | Per-Window Decode (Reason / Answer) | 2K Decode (HTTP Overall / Eng Reason / Ans) | Wall Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **`c1_256k_base`** *(reserve 700, `HC_Q8=1`, `conf 0.50`, post-`kcompactd`)* | `11,669` / `698 MiB` | `1,741.7` / `1,767.4 tok/s` | `274 ms` | `31.37` / `30.32 ms/win` | **`89.3 tok/s`** *(95.3 / 74.7)* | **`41.62 s`** |
| **`c2_256k_res350_aux6`** *(reserve 350, `--aux-cpus 6` ignored)* | `11,845` / `348 MiB` | `1,409.4` / `1,424.9 tok/s` | `253 ms` | `32.17` / `31.11 ms/win` | `82.9 tok/s` *(86.5 / 73.5)* | `49.64 s` |
| **`c3_256k_res350_aux6_hcq8off`** *(reserve 350, `HC_Q8=0`)* | `11,644` / `348 MiB` | `1,455.0` / `1,471.3 tok/s` | `250 ms` | `33.49` / `39.26 ms/win` | `74.0 tok/s` *(80.3 / 59.4)* | `51.74 s` |
| **`c4_256k_hc1_conf45`** *(reserve 350, `HC_Q8=1`, `conf 0.45`)* | `11,845` / `348 MiB` | `1,329.8` / `1,344.2 tok/s` | `263 ms` | `31.14` / `34.86 ms/win` | `86.5 tok/s` *(88.6 / 80.5)* | `49.84 s` |
| **`c5_256k_auxauto_conf50`** *(reserve 700, **`STRATA_AUX_CPUS=auto`**, `conf 0.50` — **DEPLOYED**)* | `11,669` / `698 MiB` | **`1,865.6` / `1,889.0 tok/s`** | **`218 ms`** | **`29.82` / `28.53 ms/win`** | `82.0 tok/s` *(84.0 / **76.3**)* *(2.51 tok/win)* | `43.63 s` |
| **`c6_256k_auxauto_conf45`** *(reserve 700, `STRATA_AUX_CPUS=auto`, `conf 0.45`)* | `11,669` / `698 MiB` | `1,516.7` / `1,533.6 tok/s` | `238 ms` | `32.20` / `32.76 ms/win` | `87.2 tok/s` *(92.4 / 74.3)* *(2.98 tok/win)* | `46.58 s` |

**Key Conclusions Deployed to `strata-iq3_xxs.json`:**
- **Added `"STRATA_AUX_CPUS": "auto"` (`c5`):** Automatically pins 12 auxiliary/lookahead/CUDA threads onto the host core's spare SMT sibling (`cpu6` or `cpu8`, never colliding with workers), cutting per-window decode latency **`-4.9%` in reasoning (`31.37 → 29.82 ms/win`)** and **`-5.9%` in answer (`30.32 → 28.53 ms/win`)**, lifting 32K cold prefill to a **new all-time record of `1,889.0 tok/s` engine / `1,865.6 tok/s` HTTP (`17.35 s`)**, and cutting short 19-token incremental turns by **`-20.4%` (`274 → 218 ms`)**.
- **Kept `--vram-reserve-mib 700` (default):** Dropping below `512 MiB` free VRAM (`--vram-reserve-mib 350` → `330 MiB` free) triggered NVIDIA driver memory pressure, slowing CUDA graph capture `6.5×` (`0.75 → 4.92 s`) and 32K prefill by `-20%` (`+4.5–5.8 s`).
- **Kept `STRATA_HC_Q8=1` + `STRATA_HC_Q8_SP=1`:** Turning it off (`c3`) actually *lost* `201` expert slots (`11,845 → 11,644`) because Q8_0 replaces larger BF16 weights, and regressed decode `-17%` (`89.3 → 74.0 tok/s`).
- **Kept `--draft-conf 0.50` and `--kv int8`:** `--draft-conf 0.45` (`c6`) widened windows (`avg T 3.12 → 3.77`), increasing per-layer CPU expert misses (`1.08 → 1.37`) and regressing per-window latency (`29.82 → 32.20 ms/win`).

### 11.5 Post-Tuning 30-Minute Live Comparison (`Run 1 Before` vs `Run 2 After`)

A second 30-minute synchronized capture (`1,801.4 s`, `885` samples, `34` completed requests) was recorded on the newly tuned production stack (`vm.compaction_proactiveness=0`, `THP defrag=never`, `STRATA_AUX_CPUS=auto`, `--kv int8`, `--max-context 262144`) via `live_profile_30m_after.py` (`live_profile_30m_after_summary.json`, `live_profile_30m_after_samples.jsonl`, `live_profile_30m_after_metrics_reqs.json`):

| Metric | Run 1 (Before Tuning) | Run 2 (After Tuning) | Delta / Notes |
| --- | ---: | ---: | --- |
| **Total TLB Shootdown IPIs (30 min)** | `1,263,453,464` (`701.9K/s`) | **`56,061,498` (`31.1K/s`)** | **`-95.6%` (`22.5×` fewer IPIs)** |
| **Decode Median IRQs/sec** | `1,253,122 / s` | **`20,581 / s`** | **`-98.4%` (`60.9×` lower)** |
| **Decode Time in IRQ Storm (`>500K/s`)** | `70.7%` (`427 / 604`) | **`6.9%` (`16 / 232`)** | **`10.2×` rarer** *(remaining `2.1%` total from `khugepaged/defrag=1`)* |
| **Decode Host Kernel `sys` CPU %** | `7.43%` (`9.87%` in storm) | **`3.62%`** (`1.7%` when host clean) | **`-51%` avg / `-83%` clean** |
| **Strata Aux Thread Pinning** | Unpinned (`cpu10/11` worker SMT) | **Pinned (`cpu8`, `55.6%` util)** | Offloaded from all 5 AVX2 workers (`cpu3-7`) |
| **Workload Mix & Context** | `107` reqs (`38.7K–243.2K`, `68.3%` gen) | `34` reqs (`128.1K–174.7K`, `26.2%` gen, `72.3%` idle) | Run 2 was `91%` >128K ctx with `99.70%` KV reuse |
| **VRAM Expert Hit Rate (avg / min)** | `92.91%` / `84.9%` | **`93.81%` / `90.4%`** | `+0.90%` avg, `+5.5%` min; `0` file blobs |
| **DFlash2 Accept Rate / tok/win** | `64.07%` (`2.77 tok/win`) | `60.89%` (`2.57 tok/win`) | Harder/less predictable tokens (`-7.2%` tok/win) |
| **Weighted Decode Speed (`ms/win`)** | `76.64 tok/s` (`36.09 ms/win`) | `69.12 tok/s` (`37.13 ms/win`) | Lower `tok/win` (`-7.2%`) + concurrent host I/O on sibling CPUs (`-4.6%`) |
| **Interactive TTFT (`p50` / `max`)** | `0.74 s` / `49.43 s` | **`0.82 s` / `1.51 s`** | `100%` clean `stop` finishes, `0` recoveries |
| **GPU Power / Temp / Throttling / ECC** | `135.8 W` / `76 °C` max / `9` pwr-cap / `0` ECC | **`129.8 W` / `61 °C` max / `0` throttle / `0` ECC** | `100%` `1380 MHz` locked during decode |
| **Host `MemAvailable` Min** | `7.11 GiB` | **`10.24 GiB`** | `+3.13 GiB` healthier RAM headroom |

**Two Remaining Host Observations in Run 2:**
1. **Concurrent Host/Other-Workload Activity (`ahci5` + CPUs `9,10,11`):** Unlike Run 1 (`2.6` major faults/s, `0.1%` iowait), Run 2 saw bursts of external SATA (`ahci5`) disk I/O (`up to 316.8 MB/s`, `1,125–2,777` major faults/s, `101–335` swap-ins/s) and **`68.1%` CPU load on `cpu9,10,11`** (the SMT siblings of Strata AVX2 workers `cpu3,4,5`), trimming live decode by **`-4.6%` (`71.62 → 68.29 tok/s`)** during those bursts.
2. **Remaining `2.1%` (`19/885` samples) Compaction Bursts:** Caused by `/sys/kernel/mm/transparent_hugepage/khugepaged/defrag = 1` (still enabled on host), which woke `kcompactd0` `1,946` times (`40.5M` isolated pages vs `~1B` before). Adding `w /sys/kernel/mm/transparent_hugepage/khugepaged/defrag - - - - 0` to `/etc/tmpfiles.d/strata-thp.conf` eliminates the final `2.1%`.

---

## 12. Round-4 Low-RAM Mode (`--resident-experts`, 256K, `--kv int8`) Bottleneck Analysis & Optimizations

Running `STRATA_PREFILL_TIMING=1` + `STRATA_DECODE_TIMING=1` against the deployed 256K low-RAM (`--resident-experts` + `--ple-io mmap`) stack (`prof_lowram_baseline.json`) exposed three previously hidden low-RAM bottlenecks:

1. **Prefill `PLE` (`5,394 ms` = `28.5%` of the entire 32K cold prefill!):**
   - `prefill.cpp` pinned `ple_next` (`ple_gather`) onto a single logical CPU (`strata::aux_cpus::pin_current_thread()` or inherited from `strata-host`), forcing all 8 PLE worker threads to fight over **1 single CPU** while the 5-core CPU expert pool sat idle during `T > 3072` prefill.
   - `PleTable::gather_raw_iq4nl()` (required for `STRATA_PLE_COMPACT=1`) was a single-threaded serial loop with zero `MADV_WILLNEED` prefetch (`40.1 s` cold on the `28.8 GB` Shard 2 PLE table!), blocking compact raw IQ4_NL uploads (`47 MB` vs `335 MB` FP32).
   - Linux `--ple-io mmap` decode lacked `MADV_WILLNEED` in `PleTable::prefetch_rows`, `issue`, and `gather` (previously `#if defined(_WIN32)` only), causing serial NVMe page faults on cold decode tokens.
2. **Low-RAM Startup Complement Copy (`116 s` = `75%` of the `155.5 s` boot time + PLE page-cache eviction):**
   - `FileExpertSource` (`expert_source.cpp`) only dropped mapped file pages per layer for `experts.bin` (`role_ptr_.empty()`), skipping GGUF-in-place (`--resident-experts`). Copying `39.08 GiB` of Shard 1 filled all remaining RAM by layer 8–16, collapsing copy speed `4×` (`842 → 211 MB/s`) AND evicting the `28.8 GB` Shard 2 PLE table out of the OS page cache (`8,866` major faults on the next prompt).
3. **Decode CPU Miss Path & Untested Switches:**
   - `quant_bench` proved `IQ3_S` AVX2 is `98%` compute-bound (`4.27 GB/s` DRAM vs `4.35 GB/s` L2). Although standalone 9T SMT hit `28.9 GB/s`, end-to-end A/B testing showed 9T SMT (`lr2`) and `QFUSE`/`FUSE_WAIT`/`ADAPT_NOWAIT` (`lr3`) both regressed live decode (`85.8 → 69.2` and `63.5 tok/s`); `STRATA_HC_UPMIX=1` (`lr4`) is `sm_80+` only (no-op on V100 `sm_70`).

### 12.1 Implemented Bit-Exact Low-RAM Optimizations

| # | File | Optimization | Parity | Measured Impact |
| --- | --- | --- | --- | --- |
| **1** | `aux_cpus.hpp`, `prefill.cpp` | Added `aux_cpus::unpin_to_allowed()` and unpinned `ple_next` for large chunks (`T > 3072`) so all 6 cores run PLE gather in parallel when the CPU expert pool is idle. | Bit-exact (affinity only) | Eliminates single-CPU serialization of PLE gather |
| **2** | `ngram.cpp` | Upgraded `gather_raw_iq4nl` & `gather_batch` (`n >= 2048`) to **sorted-unique ascending-offset + overlapped page-level `MADV_WILLNEED` (`win=16384`) + 6T parallel scatter**, unlocking `STRATA_PLE_COMPACT=1` + `STRATA_PLE_COPY_STREAM=1`; added Linux `MADV_WILLNEED` to `prefetch_rows`/`issue`/`gather`. | **100% bitwise identical** (`test_ple_parity` + `ple_iq4nl_dequant_test: OK`) | Cold 32K PLE: **`5,394 → 2,354 ms` (`2.29×` faster)**; warm PLE: **`154 ms` (`35×` faster)**; decode `stage`: **`1.32 → 0.39 ms/win`** |
| **3** | `expert_source.cpp` | Added GGUF-in-place (`!role_ptr_.empty()`) per-layer `madvise(MADV_DONTNEED)` + `posix_fadvise(POSIX_FADV_DONTNEED)` strictly on each layer's 3 expert tensors right after copying into the `39.08 GiB` complement. | Bit-exact (page-cache drop only) | Complement copy: **`92 → 56–65 s`** (`116 → 89–100 s` w/ pin); total boot: **`155.5 → 119–132 s`**; **preserves Shard 2 PLE in OS page cache across restarts (`8,866 → 47` major faults)** |

### 12.2 256K Low-RAM (`--resident-experts --kv int8`) End-to-End A/B Results

Raw results in `prof_lowram_baseline.json` and `lowram_opt_bench_results.json`:

| Arm (`--max-context 262144 --kv int8 --resident-experts`) | Ready Time (Copy / Total) | PLE Time | 32K Prefill (HTTP / Engine) | 19-tok Turn | Decode Latency (Reason / Ans) | 2K Decode (HTTP Overall / Eng Reason / Ans) | Total Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`prof_lowram_baseline`** *(Round-3 binary, pre-opt)* | `92 s` / `155.5 s` | `5,394 ms` | `1,609.4` / `1,632.4 tok/s` | `287 ms` | `32.69` / `35.94 ms/win` | `76.0 tok/s` *(77.0 / 73.1)* | `48.52 s` |
| **`lr1_newbin_ple_compact`** *(Round-4 binary + `PLE_COMPACT` + `PLE_COPY_STREAM`, **cold PLE** — **DEPLOYED**)* | `65 s` / `144.1 s` | **`2,354 ms`** | **`1,917.0` / `1,940.9 tok/s`** | **`211 ms`** | **`30.02` / `30.14 ms/win`** | `85.8 tok/s` *(89.6 / **75.9**)* | `42.28 s` |
| **`lr2_smt9_auto_pcie`** *(Arm 1 + 9T SMT)* | `59 s` / `123.1 s` | `2,765 ms` | `1,868.4` tok/s | — | regressed (`138 µs/exp`) | `69.2 tok/s` | `46.94 s` |
| **`lr3_decode_switches`** *(Arm 1 + `QFUSE`/`FUSE_WAIT`/`ADAPT_NOWAIT`)* | `56 s` / `119.1 s` | — | `1,762.2` / `1,789.1 tok/s` | `280 ms` | `36.14` / `36.11 ms/win` | `63.5 tok/s` *(64.5 / 60.5)* | `50.66 s` |
| **`lr4` (Deployed Stack, warm PLE preserved in RAM)** *(`HC_UPMIX` no-op on `sm_70`)* | **`56 s` / `132.2 s`** | **`154 ms`** | **`2,193.1` / `2,230.6 tok/s`** | `251 ms` | `31.64` / `30.38 ms/win` *(CPU `86 µs/exp` = `23.8 GB/s`)* | **`90.1 tok/s`** *(**96.9** / 73.9)* | **`37.54 s`** |

> [!IMPORTANT]
> **Deployed Round-4 Low-RAM Winner (`strata-iq3_xxs.json`):** Rebuilt `/root/strata-release-0.2.23/build-sm70/strata` with all bit-exact low-RAM PLE & GGUF complement fixes plus `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, and `STRATA_AUX_CPUS=auto` (keeping `--kv int8`, `--vram-reserve-mib 700`, `STRATA_HC_Q8=1`, `--draft-conf 0.50`, and 6T physical-core CPU pool).
> - **32K Prefill:** **`1,917.0 tok/s` HTTP / `1,940.9 tok/s` engine cold** (`-3.19 s` vs baseline) and **`2,193.1 tok/s` HTTP / `2,230.6 tok/s` engine warm** (`14.81 s` TTFT — **`3.45×` faster than the `635.9 tok/s` original cold baseline**!).
> - **2K Decode at 256K:** **`85.8 – 90.1 tok/s` HTTP** (`89.6 – 96.9 tok/s` reasoning, `30.0–31.6 ms/win`, `CPU 86–97 µs/exp`, `stage 0.39–0.43 ms/win`).
> - **End-to-End 32K + 2K Wall Time:** **`42.28 s` cold / `37.54 s` warm** (**`2.23×` faster than original `83.60 s` baseline**), with **`-23 to -36 s` faster low-RAM startup** (`155.5 → 119–132 s`).









---

## Qwen4-35B-A3B (`q4_lite`, PR #7774, `UD-Q4_K_XL`) on V100 32GB

### Setup & Model Preparation
- **PR #7774** ported into `/root/strata-release-0.2.23/source/` and compiled as a dedicated Volta `sm_70` `q4_lite` binary: `build-sm70-q4lite/strata` (leaving the existing Flash-Next `build-sm70/strata` intact and verified).
- **Quantization:** `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_XL` (100% K-quant experts: L0–15 `Q4_K/Q5_K`, L16–23 `Q4_K/Q6_K`, L24–39 `Q5_K/Q6_K`; `19.92 GiB` experts across `40 × 256 = 10,240` pairs + `10.73 GiB` `IQ4_NL` PLE/engram table in Shard 2).
- **Residency:** **100% GPU-resident (`10,240 / 10,240` slots, zero-doorbell CUDA decode graph)** with 256K `--kv int8` (`~29.2 GiB` VRAM used, **`2,574 MiB` free**), `--ple-io ram` (`13.5 GiB` total system RAM with `--resident-experts`, `0.00 GiB` redundant RAM expert arena).

### Bottlenecks Found & Volta `sm_70` Kernel Optimizations Implemented
1. **Prefill MoE SIMT bottleneck (`52.3%` of 32K prefill = `5,304 ms`):** `STRATA_PF_OWN_ONLY` routed all 40 K-quant layers to Volta SIMT `__dp4a` (`i8_kernel`) while `pf_wmma()` only matched `Q2_0`/`IQ4_NL` down formats.
   - **Fix:** Extended `pf_wmma()` in `prefill.cpp` for K-quant down layers when `kFF % 256 == 0` (`q4_lite` `kFF = 512`), added **FP16x2 LUT `__hfma2` + `128×128×64` (`CB=128`) Volta FP16 Tensor Core `WMMA2` kernels** for `Q4_K`/`Q5_K`/`Q6_K` in `iq_kernels.cu`, and added **zero-copy direct expert pointer tables** (`gemm_iq_f16_grouped_ptrs`) to eliminate `copy16_group_kernel` (`363 ms → 5 ms` at 32K).
   - Paired with `--prefill 8192 --expert-cache 10240 --no-prefill-borrow` + `STRATA_QSA_PF_F16Q=1` + `STRATA_GDN_TC_V70=1` + `STRATA_SELECT_SIMT=2`, cutting 32K GPU timeline from **`11,882 ms` → `7,692 ms` (`-35.3%`)**.
2. **Decode serial FP64 router (`8.1%` of decode = `17.0 us × 40`):** `router_top10_fast_kernel` was `#if defined(__HIPCC__)`-gated.
   - **Fix:** Enabled the bit-exact 32-lane warp-shuffle router on CUDA (`STRATA_CUDA_ROUTER_FAST=1`, `PER=8` specialization for `n_expert <= 256`) in `router_top10.cu`.
3. **Decode HC Q8, MoE sub-warp, and `q8sm60` tuning:**
   - Generalized Volta split-plane `__dp4a` HC kernels (`STRATA_HC_Q8_SP=1`) in `fused_gr.cu` to `q4_lite` (`Q8_KC=512, LR=256`).
   - Added bit-exact 16-lane dual-row hoisted `row_dot2_64_sub16` to `native_gu_fused_kernel` in `iq_kernels.cu` for `q4_lite`'s `n_embd = 2048` (`64` items/row).
   - Re-enabled `STRATA_GDN_SPLIT=1` via `--lookup-max-t 8`, enabled `STRATA_QFUSE=1`, `STRATA_FUSE_WAIT=1`, `STRATA_DEQUANT_SIDE=1`, `STRATA_Q8_SM60_BPS=8`, and `STRATA_PLE_COMPACT=1`.

### Measured Progression (Single Tesla PG500-216 V100 32GB, 256K `--kv int8`, Thinking Off)

| Arm | Chat 128 Decode (eng / HTTP) | 4K Cold Prompt (eng) | 16K Cold Prompt (eng) | 32K Cold Prompt (eng) | 32K Decode 512t (eng / HTTP) | Load Time | System RAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`arm0_baseline`** (stock PR #7774) | `98.7` / `99.4 tok/s` | `2,277.6 tok/s` | `2,617.4 tok/s` | `2,699.7 tok/s` | `103.1` / `103.5 tok/s` | `72.1 s` | `32.97 GiB` |
| **`arm1_volta_flags`** (existing sm_70 + resident) | `111.3` / `112.1 tok/s` | `2,989.8 tok/s` | `3,159.6 tok/s` | `3,192.0 tok/s` | `111.8` / `112.3 tok/s` | `44.0 s` | `13.09 GiB` |
| **`arm5_wmma2_router`** (+ WMMA2 KQ + fast router + QFUSE) | `116.2` / `117.1 tok/s` | `3,242.4 tok/s` | `3,548.8 tok/s` | `3,606.9 tok/s` | `124.2` / `124.8 tok/s` | `29.0 s` | `11.83 GiB` |
| **`arm6_zerocopy_cb128`** (+ zero-copy CB=128 + sub16 GU) | `116.8` / `117.6 tok/s` | `3,351.2 tok/s` | `3,688.3 tok/s` | `3,761.4 tok/s` | `117.7` / `118.2 tok/s` | `28.0 s` | `12.66 GiB` |
| **`arm8_prefill8192_10240`** (**FINAL**, `--prefill 8192 --expert-cache 10240`) | **`117.6` / `118.4 tok/s`** | **`3,978.0 tok/s`** | **`4,084.5 tok/s`** | **`4,194.9 tok/s`** | **`123.9` / `124.8 tok/s`** | **`25.0 s`** | **`13.47 GiB`** |
| **Total Gain vs Stock Baseline** | **+19.2%** (`0.201s` TTFT) | **+74.7%** (`1.11s`) | **+56.1%** (`4.22s`) | **+55.4%** (`7.81s`) | **+20.2%** | **2.9× faster** | **-19.5 GiB** |
| *PR #7774 Ref: 1x V100-16GB (`UD-Q4_K_M`)* | *77.8 tok/s* | *2,498 tok/s* | *2,606 tok/s* | *—* | *—* | *—* | *—* |
| *PR #7774 Ref: 3x V100-16GB (`UD-Q4_K_M`)* | *100.6–104.3 tok/s* | *2,550–2,626 tok/s* | *4,490–4,756 tok/s* | *—* | *—* | *—* | *—* |

- Production config saved to `strata-qwen4-35b-a3b-ud-q4_k_xl.json`.

---

## 13. Strata `v0.2.26` Upgrade + Native Qwen4 MTP + Vision + Round-5b Volta `sm_70` Optimizations (`2026-12-04`)

Upgraded Qwen4-35B-A3B (`UD-Q4_K_XL`, `q4_lite`) to **Strata `v0.2.26`** (`/root/strata-release-0.2.26/build-sm70-q4lite/strata`), ported all 14 custom Volta `sm_70` optimization files cleanly on top (`STRATA_Q4_OPT` + `route_and_plan_256x8` + Volta `STRATA_SM70_PERF` 19-switch defaults + `STRATA_WITH_LOOP`), packed the lossless native `blk.40` **MTP draft layer** (`Q5_K/Q5_K`, `593 MiB`, `qwen4_35b_rt_native`), added **BF16 vision** (`mmproj-Qwen4-35B-A3B-BF16.gguf`, `860 MiB`, verified live on V100), and profiled with `nsys --cuda-graph-trace=node` to implement Round-5b Volta kernel optimizations:

### Round-5b Volta `sm_70` Optimizations
1. **Native Qwen4 MTP Drafting + Draft Head Optimization (100% Lossless to Output):**
   - Packed `blk.40` (`Q5_K/Q5_K`) + `--mtp-draft-vocab draft_vocab_en.bin` (`40K` EN+code, identical `vocab.json` to Flash-Next; `106K` multilingual `draft_vocab.bin` also available) + `--mtp-q4 all` + `--mtp-window 4096` + `--spec 4 --spec-min-p 0.5`.
   - Slashed MTP `draft` latency from **`1.81–2.31 ms/win` → `0.80–1.02 ms/win`** (`-56%`), flat across 4K–256K context.
2. **Fused Split-Plane HC Q8 V2 (`gr_down_q8_sp16_dp4a_kernel` + `gr_up_q8_sp_q32_dp4a_kernel`, `fused_gr.cu`):**
   - Fused `gr_mid_q8_kernel` directly into `gr_up`'s prologue (**eliminated 100% of `~20K` `gr_mid_q8` launches = `-70.4 ms`**), owned full 32-column `q8_1` groups (`64` blocks = 1 single wave on 72 SMs, zero `__threadfence()`/`atomicAdd`/`gr_q8_tail` under `STRATA_QFUSE=1`), and scaled `gr_down` to `136` blocks (2 blk/SM, `0%` idle load threads). Cut `mid+up` by **`-15% to -24%`** (`12.5→9.5 µs` at `T=1`, `14.2→11.3 µs` at `T=2`, `15.5→12.5 µs` at `T=3`).
3. **Volta `m8n8k4` Split-K Decode Attention for `n_q == 1` when `cap > 2048` (`qsa_prompt_attn.cu`):**
   - Replaced 512-split SIMT `attn_chunk_kernel_pre75` (`83–122 µs`) on MTP `T=1` dense attention with Volta Tensor Core `prompt_attn_v70_f16q_kernel` (`~50 µs`, **`1.7–2.4×` faster**).
4. **Bit-Exact `Q4_0` `SmallK <=` Fix & `q8sm60` `NCOLS <= 2` Pairing (`native_mmvq.cu`, `q8_sm60.cuh`):**
   - Fixed `n_in / 32 <= 64` for `Q4_0` (`n_in = 2048`), cutting MTP `Q4_0` draft head average time **`-16.8%`** (`19.0 → 15.8 µs`), and paired `Q8_0` block halves in `int32` for `NCOLS <= 2` (`19.3 → 18.6 µs`).

### Final Measured Speeds (`v0.2.26`, V100 32GB, 256K `--kv int8`, 100% VRAM Experts, Thinking Off)

| Configuration | Chat 128 Decode (eng / HTTP) | 4K Cold (pf / dec HTTP) | 16K Cold (pf / dec HTTP) | 32K Cold + 512t (pf / dec HTTP) | Verify / Draft (32K) | VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.2.23 arm0` (stock PR #7774) | `98.7` / `99.4 tok/s` | `2,278` / — | `2,617` / — | `2,700` / `103.5 tok/s` | — | — |
| `v0.2.23 arm8` (Volta plain) | `117.6` / `118.4 tok/s` | `3,978` / — | `4,085` / — | `4,195` / `124.8 tok/s` | — | `29.2 GiB` |
| `v0.2.26 a0_plain` (Volta plain) | `121.7` / `122.6 tok/s` | `3,976` / `127.5 tok/s` | `4,096` / `120.1 tok/s` | `4,196` / `131.5 tok/s` | `9.74` / `0.00 ms` | `29.2 GiB` |
| `v0.2.26 r5b` **MTP EN 40K (`HC_Q8=0`, Pure BF16 HC)** | `147.7` / `150.6 tok/s` | `3,968` / `159.9 tok/s` | `4,083` / `150.8 tok/s` | **`4,191`** / `156.5 tok/s` | `11.51` / `0.98 ms` | `30.2 GiB` |
| `v0.2.26 r5b` **MTP Multi 106K (`HC_Q8=1`)** | `152.6` / `154.7 tok/s` | `3,917` / `166.6 tok/s` | `4,068` / `171.7 tok/s` | `4,149` / `159.4 tok/s` | `10.82` / `1.17 ms` | `30.3 GiB` |
| **`v0.2.26 r5b` MTP EN 40K (`HC_Q8=1` — DEPLOYED)** | **`158.4` / `160.5 tok/s`** | **`3,962` / `179.1 tok/s`** | **`4,074` / `186.8 tok/s`** | **`4,185` / `170.7 tok/s`** | **`10.57` / `1.00 ms`** | **`30.2 GiB`** |
| **Total Gain vs Stock PR #7774** | **+61.5%** | **+73.9% pf** | **+55.7% pf** | **+55.0% pf / +64.9% dec** | — | **100% VRAM** |


---

## 14. Strata `v0.2.27` + Volta `sm_70` Port + Qwen4-35B-A3B DFlash2 (PR `#7927` + `#7929`)

### Build & Patch Stack
- **Source & Binary:** `/root/strata-release-0.2.27/source` → `/root/strata-release-0.2.27/build-sm70-q4lite/strata` (`sm_70`, CUDA 12.9, `STRATA_GEOMETRY=q4_lite`, `STRATA_PORTABLE=OFF`, `STRATA_WITH_LOOP`). Previous `v0.2.23` and `v0.2.26` builds preserved untouched.
- **Git commit stack (`0` conflicts):**
  1. `afd6cf8` stock `v0.2.27`
  2. `2eb8693` port all 15 custom Volta `sm_70` optimization files (including Round-5b)
  3. `93773a9` PR `#7927` (`ferstar:feat/cuda-dflash2-qwen4`: Qwen4 `q4_lite` DFlash2 CUDA support, causal block attention, unified prefill `block-input` tap capture, serve gating)
  4. `10e2bbf` PR `#7929` (`ferstar:fix/dflash2-clear-deferred`: clear deferred tap span on `copy_state_from` / `reset`)
- **Draft packs:** Packed from `RadixArk/Qwen4-35B-A3B-Dflash2` (`754 MiB` BF16) into `/root/Strata-data/dflash2/qwen4-35b-a3b-dflash2.q8_0.pack` (`515 MiB`) and `/root/Strata-data/dflash2/qwen4-35b-a3b-dflash2.q4_0-selq4.pack` (`213 MiB`, **`301 MiB` total VRAM** incl. `40K` draft head — **`570 MiB` less VRAM than MTP**).
- **GPU Tests Passed on V100:** `dflash2_attention_mode_test`, `dflash2_q4lite_test` (`12/12` `32:8` & `16:2` causal/non-causal), `dflash2_ring_test` on both `Q8_0` and `Q4_0` packs.

### Same-Binary A/B Benchmark (`v0.2.27` `sm_70`, `10,240/10,240` Experts in VRAM, `256K int8 KV`, `--prefill 8192`, Thinking Off)

| Arm | VRAM Used (MiB) | Chat 256 (tok/s) | Code 512 (tok/s) | 4K Ctx (tok/s) | 16K Ctx (tok/s) | 32K Ctx (tok/s) | Weighted (tok/s) | vs MTP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `nospec` (`--spec 2 --lookup-max-t 0`) | 29,898 | 123.6 | 134.5 | 118.2 | 123.9 | 126.7 | **126.7** | -28.0% |
| `mtp_s4` (native `blk.40` `Q5_K`, `--spec 4`, `40K` EN) | 30,944 | 163.3 | 200.9 | 170.9 | 170.6 | 166.2 | **175.8** | baseline |
| `df2_q8_s6_c35` (`Q8_0`, `--spec 6 --draft-conf 0.35`, `40K` EN) | 30,676 | 166.9 | 232.7 | 164.5 | 173.4 | **180.9** | **186.7** | +6.2% |
| `df2_q8_s8_c35` (`Q8_0`, `--spec 8 --draft-conf 0.35`, `40K` EN) | 30,676 | 164.6 | 229.7 | 161.3 | 176.0 | 177.5 | **184.6** | +5.0% |
| `df2_q8_s8_native` (`Q8_0`, `--spec 8`, full `248K` native head) | 30,616 | 151.2 | 240.2 | 165.1 | 157.0 | 175.4 | **180.5** | +2.7% |
| `df2_q4_s8_dvall` (`Q4_0`, `--spec 8 --draft-conf 0.35`, `106K` multi) | 30,482 | 162.6 | 236.4 | 166.2 | 177.1 | 172.7 | **184.9** | +5.2% |
| `df2_q4_s8_c50` (`Q4_0`, `--spec 8 --draft-conf 0.50`, `40K` EN) | 30,374 | 164.4 | **242.5** | 162.5 | 182.6 | 168.4 | **185.0** | +5.2% |
| **`df2_q4_s8_c35` (`Q4_0`, `--spec 8 --draft-conf 0.35`, `40K` EN)** | **30,374** | **166.9** | **241.6** | **170.7** | **182.0** | **177.8** | **189.9** | **+8.0%** |

- **Why DFlash2 wins on V100:** Parallel block drafting takes only **`1.53–1.58 ms`** per window for up to 7–8 tokens (vs `~3.0–3.5 ms` autoregressive MTP for 3 tokens), yielding **`4.13` tok/step on code** (`+20.3%` over MTP) while freeing **`570 MiB` VRAM**.
- **Deployed Live (`1 × 262144`, `vision_mode=gpu`, `--prefill 4096`):** `10,240/10,240` experts 100% VRAM zero-doorbell CUDA graph + `DFlash2 Q4_0` + `strata-vision` warm on GPU uses **`30,534 / 32,768 MiB`** (**`1,961 MiB` free headroom**), verified at **`255.1 tok/s`** engine decode on live Python code (`300` tok in `1,176 ms`, `235/330` accepted = `4.62` tok/step) and **`0.20 s`** live GPU image inference.

---

## 15. Round-6 Volta `sm_70` `HMMA.884` Decode & DFlash2 Optimizations (`ninfer-volta` Architectural Port)

Inspired by an architectural audit of `drcain1/ninfer-volta` (`sm_70` native PTX `mma.sync.aligned.m8n8k4` quadpair kernels) and guided by `STRATA_DF2_PROFILE=1` + `nsys --cuda-graph-trace=node` profiling on `T=8` DFlash2 decode, Round-6 targeted the top 5 Volta `sm_70` bottlenecks at speculative window widths `T = 3..8`.

### 15.1 Implemented Kernels, `cuobjdump` Audit & Microbenchmark Wins

Every shipped kernel passes **`STACK:0 LOCAL:0`**, parity checks, and independent microbenchmark gating (one candidate — a global-atomic 4-query QSA `BlockUnion` kernel — measured 3.5× slower than L2-cached `f16q` due to atomic contention and was cleanly reverted):

| Opt | File | Kernel / Change | `cuobjdump` (`sm_70`) | Verified Microbenchmark / Profile Gain |
|---|---|---|---|---|
| **1** | `dflash2.cu` | `attn_part_v70_hmma_kernel` — Volta `m8n8k4.row.col` (`Q@K^T`) + in-register FP32 online softmax (`ex2.approx.ftz.f32`) + `m8n8k4.row.row` (`P@V`, zero V-transpose, zero `Sc` SMEM, 3 CTAs/SM) | `REG:124 STACK:0 SHARED:29216 LOCAL:0` | **`2.22×` faster** (`77.7 → 35.0 µs` median in `nsys`; total DFlash2 draft `2.00 → 1.45 ms/rnd`; 12/12 `dflash2_q4lite_test` + `dflash2_ring_test` pass, exact greedy token parity) |
| **2** | `fused_gr.cu` | `gr_down_q8_sp_v70_hmma_kernel<T>` + `gr_up_q8_sp_v70_hmma_kernel<T>` (`T=3..8`, keeping `dp4a` for `T=1..2`) — native `m8n8k4` (zero T-padding waste), branchless `0x6400` LOP3/PRMT `int8→FP16`, exact power-of-2 activation scaling, zero-barrier 1-warp/16-lane prologues | `down: REG:114 STACK:0 SHARED:33440`<br>`up: REG:70 STACK:0 SHARED:13104` | **`1.70×–2.27×` faster at `T=8`** (`43.6 µs` warm / `58.1 µs` cold `dp4a` → **`25.60 µs`**, flat `23.13→25.60 µs` across `T=3..8`; `rs` bit-exact `0.000000`, `lo rel_rms=0.0061`) |
| **3** | `native_mmvq.cu` | `q6k_v70_hmma_kernel` (`T=5..8`, keeping `native_mmvq_il_pf` for `T=1..4`) — coalesced warp-per-row 2-row pipelined `Q6_K` loader + `0x6400` `u6→FP16` decode + `m8n8k4` | `REG:107 STACK:0 SHARED:21120 LOCAL:0` | **`1.69×` faster at `T=8`** (`248K` LM head `1,553.7 → 917.9 µs`, `-636 µs`; `40K` DFlash2 head `T=7`: `222.6 → 165.0 µs`; `rel_rms=0.000354`) |
| **4A** | `qsa_prompt_attn.cu` | `kRB = (G <= 8 ? 1 : 2)` in `prompt_attn_v70_f16q_kernel` — eliminates 50% zero-padded `HMMA.884` & softmax work on Qwen4 (`G=8`) | `REG:104–106 STACK:0 LOCAL:0` | **`52.4 → 48.75 µs`** at `n_q=8` decode + halves wasted `HMMA` ops in prefill |
| **5** | `q8_sm60.cuh` | Extended `even_lane` `lane^1` int32 block-pair halving to `NCOLS <= 5` + added `kernel_k2048` SMEM-tiled kernel for `K >= 4096, NCOLS >= 6` (`<=18 KB` SMEM → 4–5 CTAs/SM vs 2) | `REG:63–64 STACK:0 LOCAL:0` | **`1.30×` faster** on `K=4096, N=2048` (`attn_output`/`ssm_out`) at `T=8` (**`30.57 → 23.51 µs`**, `-2 to -3 µs` on `K=2048` at `T=3..5`, `rel_rms=0.000000`) |

### 15.2 Verify Window Latency Reduction (`T = 1..8`)

| Window Width | `T=1` | `T=2` | `T=3` | `T=4` | `T=5` | `T=6` | `T=7` | `T=8` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Before Round-6 (`r6_off`)** | `9 ms` | `10 ms` | `12 ms` | `13 ms` | `15 ms` | `17 ms` | `20 ms` | `22 ms` |
| **After Round-6 (`r6_on`)** | **`8 ms`** | **`9 ms`** | **`11 ms`** | **`12 ms`** | **`13 ms`** | **`14 ms`** | **`16 ms`** | **`17 ms`** |
| **Delta** | `-1 ms` | `-1 ms` | `-1 ms` | `-1 ms` | **`-2 ms`** | **`-3 ms`** | **`-4 ms`** | **`-5 ms (-22.7%)`** |

### 15.3 End-to-End Reddit Prompt Suite A/B (`Qwen4-35B-A3B UD-Q4_K_XL`, 100% VRAM, `256K int8` KV, `DFlash2 Q4_0`)

All 7 arms run on the exact same `v0.2.27` `sm_70` binary (`temperature=0.0`, `--spec 8`, `--prefill 8192`). Raw JSON in `r6_final_results.json`:

| Arm | `prose` | `full-swa` | `reasoning` (think) | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | Window Warm-Up (`1..8 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r6_off_c35` *(Round-6 OFF, 40K EN, conf 0.35)* | 147.90 | 141.20 | 222.50 | 259.20 | 135.90 | 149.80 | **176.08** | `9 10 12 13 15 17 20 22` |
| **`r6_on_c35` *(Round-6 ON, 40K EN, conf 0.35 — DEPLOYED)*** | **147.90** | 138.10 | **242.40** | **307.90** | **141.80** | **158.30** | **189.40 (+7.6%)** | **`8 9 11 12 13 14 16 17`** |
| `r6_on_c25` *(Round-6 ON, 40K EN, conf 0.25)* | 146.60 | **146.60** | 202.90 | 293.80 | 133.30 | **168.90** | 182.02 | `8 9 11 12 13 14 16 17` |
| `r6_on_c15` *(Round-6 ON, 40K EN, conf 0.15)* | 145.10 | 141.80 | 202.00 | 293.80 | 129.90 | 162.60 | 179.20 | `8 9 11 12 13 14 16 17` |
| `r6_on_c0_en` *(Round-6 ON, 40K EN, conf 0.0)* | 99.00 | 90.60 | 180.20 | 291.10 | 90.50 | 96.20 | 141.27 | `8 9 11 12 13 14 16 17` |
| **`r6_on_c35_nat` *(Round-6 ON, 248K native head, conf 0.35)*** | 142.00 | 137.40 | 207.40 | **363.00** | **147.20** | 142.60 | **189.93 (+7.9%)** | `9 10 11 12 14 15 17 18` |
| `r6_on_c15_nat` *(Round-6 ON, 248K native head, conf 0.15)* | 134.60 | 135.30 | 212.90 | 341.70 | 141.60 | 160.10 | 187.70 | `8 9 11 12 13 14 16 17` |

- **Live production verification (`strata-iq3-xxs.service`, 100% VRAM + GPU vision + `DFlash2 Q4_0` `40K` EN, `--draft-conf 0.35`, `30,534 / 32,768 MiB` used, `1,961 MiB` free):**
  - **Text:** **`184.3 tok/s`**
  - **Code:** **`323.3 tok/s`** (up from `241.6–255.1 tok/s`, **`+27%–34%`**)
  - **Vision (GPU):** **`0.19 s`** (`' red'`)

---

## 16. Strata `v0.2.29` (`0.1.77`) + `STRATA_GU_NT512` Volta Default + Unsloth 2026-12-07 MTP (`graft_mtp.py`)

### 16.1 Upstream & Reference Audit (`2026-12-08`)
- **`Niko1221/Strata` `v0.2.29` (`0.1.77`):** Already includes Qwen4 DFlash2 CUDA + deferred tap fix (PR `#7927` + `#7929`), quoted `</think>` empty-answer parser fix (`a16119da`), native `STRATA_GU_NT512` 16-warp K-quant MoE decode kernels (`iq_kernels.cu`), and updated 2026-12-07 Qwen4 MTP support. All 16 Volta `sm_70` + Round-6 `HMMA.884` files were ported cleanly onto `v0.2.29` (plus fixing a `v0.2.29` `mixed == nullptr` guard in `gr_mix_r_vec4_kernel`), passing `cuobjdump` (`STACK:0 LOCAL:0` on all Volta + Round-6 kernels), 12/12 `dflash2_q4lite_test`, and `dflash2_ring_test` (`Q4_0` & `Q8_0`).
- **`drcain1/ninfer-volta` (`87768df3`):** Non-persistent 8-CTA/SM (`REG:64 STACK:0`, 32 warps/SM) NVFP4 MoE decode refactor. Directly inspired auditing Strata `v0.2.29`'s new `STRATA_GU_NT512` K-quant MoE decode kernels on V100: `NT=256` compiled to `REG:98–99` (16 warps/SM) and `native_down_lds` `STACK:16`, whereas `NT=512` compiles to **`REG:64 STACK:0` (32 warps/SM, double Volta occupancy, bit-exact logits)**. Enabled `gu_nt512()` by default on `sm_70` after winning **6/6 prompts** in A/B testing.
- **Unsloth `MTP/graft_mtp.py` (`unsloth/Qwen4-35B-A3B-GGUF`):** In-place patched `blk.40.*` (`0.59 GB` range download instead of `24 GB`) in `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` with full-file SHA-256 verification (`c70ce391c1a6` → `df7f699db92f`), then re-packed `/root/Strata-data/mtp/qwen4_35b_rt_native` (`experts.bin` `553.6 MB` native `Q5_K/Q5_K`, `dense.bin` `67.7 MB`).

### 16.2 Same-Binary A/B Results (`v0.2.29` `sm_70`, `Qwen4-35B-A3B UD-Q4_K_XL`, 100% VRAM, `256K int8` KV, `40K` EN vocab)

Raw results in `v0229_ab_results.json`:

| Arm (`v0.2.29` `sm_70` + Round-6) | `prose` | `full-swa` | `reasoning` (think) | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | Window Warm-Up (`1..8 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `df2_nt256` *(DFlash2 `Q4_0`, `NT=256`)* | 145.8 | 136.0 | 239.6 | 305.3 | 138.9 | 154.4 | **186.67** | `9 10 12 13 14 15 17 18` |
| **`df2_nt512` *(DFlash2 `Q4_0`, `STRATA_GU_NT512=1` — DEPLOYED)*** | **148.2** | **138.6** | **245.1** | **312.3** | **142.4** | **159.0** | **190.93 (+2.3%)** | **`8 9 11 11 13 14 16 16`** |
| `mtp_old` *(Dec 4 MTP `blk.40` `Q5_K`, `--spec 4`, `NT=512`)* | 144.5 | 129.6 | 185.9 | 256.7 | 140.3 | 160.4 | **169.57** | `8 9 11 11 13 14 - 16` |
| **`mtp_new` *(Dec 7 Unsloth MTP `graft_mtp.py`, `--spec 4`, `NT=512`)*** | **152.9** | **141.9** | **204.0** | 251.9 | **141.1** | **166.8** | **176.43 (+4.0%)** | **`8 9 11 11 13 14 - 16`** |

- **`STRATA_GU_NT512=1` (`sm_70` default):** Bit-exact identical token trajectories and acceptance counts, beating `NT=256` on **6/6 prompts (`+2.3%` mean)** and beating `v0.2.27` Round-6 (`189.40`) on **6/6 prompts**, pushing `T=4` verify to `11 ms` and `T=8` to **`16 ms` (`-6 ms / -27.3%` vs pre-Round-6 `22 ms`)**.
- **2026-12-07 Unsloth MTP vs DFlash2 `Q4_0`:** Grafting the new MTP weights lifts MTP **`+4.0%` overall** (`+9.7%` reasoning `2.44→2.67` tok/win, `+9.5%` full-swa `1.78→1.94`, `+5.8%` prose `1.90→2.00`, `+4.0%` 60k `2.46→2.56`) — actually edging out DFlash2 on prose, full-swa, and 60k! Overall **DFlash2 `Q4_0`** remains **`+8.2%` faster** (`190.93` vs `176.43` mean), dominating code-edit (**`312.3` vs `251.9`, `+24.0%`**) and reasoning (**`245.1` vs `204.0`, `+20.1%`**) while using `570 MiB` less VRAM.

---

## 17. `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` Uncensored (`alesha-pro`) + Volta `sm_70` Round-7 Optimizations

Replaced `UD-Q4_K_XL` with `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`15.47 GiB` trunk + `qwen4-35b-a3b-cvec-nht.gguf` projection control vector on layers `1..39`, sharing the SHA-256-identical `10.73 GiB` `ngram-IQ4_NL` PLE table and BF16 `mmproj` with `SC117 UD-Q4_K_M`).

### 17.1 Baseline `nsys` Profile & Root Cause of `IQ3_S` vs `UD-Q4_K_XL` Gap
Profiling `GSQ-RCO-IQ3_S` with `nsys --cuda-graph-trace=node` and `cuobjdump --dump-resource-usage` revealed why `GSQ-RCO-IQ3_S` started slower than `UD-Q4_K_XL` (`173.23` vs `190.93 tok/s`, `T=8` verify `20 ms` vs `16 ms`):
1. **Dense layers are `Q5_K`/`Q4_K`/`IQ4_XS` instead of `Q8_0` (`256 ms` in `nsys`):** Only 46 `Q8_0` matrices remain (`attn_qkv`, `attn_gate`, `ssm_out`, `attn_q`, `attn_output` are K-quants/`IQ4_XS`), which ran SIMT `dp4a` `native_mmvq_il` at `~160–210 GB/s` at `T=5..8` plus `native_q8_1_interleave_kernel`.
2. **`IQ3_S`/`IQ3_XXS` MoE gate/up (`245 ms` in `nsys`):** `native_gu_fused_kernel<21/18, 256>` compiled at `REG:80` (24 warps/SM) and did not participate in `STRATA_GU_NT512`.
3. **Prefill `gemm_iq_f16_w2_kernel<21>` (`355.3 ms`, #1 prefill kernel):** Compiled with **`REG:128 STACK:304`** from by-value dynamic `ptrs.p[e]` (`+128 B`) + `R[14]` live across WMMA, and 3 layers (`IQ3_XXS`/`IQ2_S` down) fell back to `gemm_iq_f16_grouped_kernel`.
4. **39 control-vector projections per window (`50.2 ms` `cvec_kernel` + `23.5 ms` scalar `combine<1,1>`):** Ran sequentially with a full `bo_` HBM2 write/read round-trip on every steered layer.

### 17.2 Round-7 Volta `sm_70` Kernels & `cuobjdump` Audit (`4cab22c`)

| Opt | File | Kernel / Change | `cuobjdump` (`sm_70`) | Verified Gain |
|---|---|---|---|---|
| **1** | `native_mmvq.cu` | 8-warp (256-thread) 16-row / 16-way K-split zero-shuffle Volta `HMMA.884` kernels for **`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`** with FP16 vector scale-unpacking and shape-aware dispatch (`Q4_K`/`Q5_K` `T>=5`, `Q6_K` `n_out>=4096 T>=4`, `IQ4_XS` `n_out>=4096 T>=7`) | `Q4_K/Q5_K/Q6_K: REG:48 STACK:0 SHARED:12672`<br>`IQ4_XS: REG:46 STACK:0 SHARED:12672` | **`1.59×` `Q4_K`**, **`1.51×` `Q5_K`**, **`1.30×` `Q6_K`**, **`1.19×` `IQ4_XS`** vs `native_mmvq_il` at `T=8` (skips `q8_1_interleave`; `rel_rms = 3.1–3.7e-4`) |
| **2** | `iq_kernels.cu` | Extended `STRATA_GU_NT512` (`STRATA_GU_IQ_NT512`, default ON for `sm_70`) to **`IQ3_S (21)` and `IQ3_XXS (18)`** in `native_gu_fused_kernel` | `<21, 512>` & `<18, 512>`: **`REG:64 STACK:0`** *(down from `REG:80`)* | **6/6 prompt win** (`+0.84%` mean, `-1 to -2 ms` across all window widths, bit-identical) |
| **3** | `native_moe.cu`, `verify.cpp`, `cvec.cu`, `nv_defaults.cpp` | Fused decode **`combine_cvec_gated_kernel<4>`** (eliminates 34 standalone `cvec` launches + `bo_` HBM2 round-trips per decode window) + `float4` `combine_k_vec4` on remaining 6 layers + `cvec_vec4_kernel` (`-40%` vs scalar `cvec_kernel`, `rel_rms=1.1e-8`) + Volta default `STRATA_CVEC_FUSE=1` | `combine_cvec_gated<4>: REG:89 STACK:0`<br>`cvec_vec4: REG:80 STACK:0` | **`-0.12 to -0.29 ms/window`** decode on `prose`/`full-swa`/`reasoning`/`60k` + **`+1.0–1.5%`** prefill |
| **4** | `iq_kernels.cu`, `prefill.cpp` | Eliminated dynamic `ptrs.p[e]` stack copy via branchless binary-tree selector + `w2_nl_reg` cap (`2`) in `gemm_iq_f16_w2_kernel` + enabled `IQ3_XXS (18)` & `IQ2_S (22)` in `wmma_down_type()` (40/40 layers on `WMMA2`) | `<21>`: `STACK:304 → 128`<br>`<18>/<22>`: `STACK:136 → 8` | **`gemm_iq_f16_w2<21>` `-13.1%`** (`251.6 → 218.7 µs`); `8K` prefill **`+10.9%`**, `60K` prefill **`+8.4%`** |

### 17.3 End-to-End Reddit 6-Case A/B (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S` Uncensored, 100% VRAM, `256K int8` KV, `DFlash2 Q4_0`)

Raw results in `qwen4_gsq_iq3s_ab.json`:

| Arm | `prose` | `full-swa` | `reasoning` | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | `8K` / `60K` Prefill (t/s) | Steady `verify` `ms/win` (`prose` / `reason` / `code`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`base` *(pre-Round-7 `v0.2.29`)*** | 137.8 | 126.7 | 213.5 | 269.4 | 154.0 | 138.0 | **173.23** | `3,569 / 3,792` | `10.71 / 13.62 / 18.61 ms` |
| `opt_v1` *(4-warp HMMA + WMMA2 + `cvec_vec4`)* | 144.4 | 129.4 | 222.3 | 301.3 | 148.5 | 146.6 | **182.08 (+5.1%)** | `3,895 / 4,062` | `10.70 / 13.01 / 17.39 ms` |
| `opt_v2_nt256` *(+ `CVEC_FUSE=1` + `Q5_K T>=5`)* | 140.1 | 133.7 | 227.9 | 307.8 | 139.0 | 171.0 | **186.58 (+7.7%)** | `3,926 / 4,120` | `10.58 / 13.03 / 17.00 ms` |
| **`opt_v2_nt512` *(+ `IQ3_S/IQ3_XXS NT=512`)*** | 141.6 | 135.3 | 229.9 | **309.2** | 140.3 | **172.6** | **188.15 (+8.6%)** | **`3,957 / 4,112`** | `10.46 / 12.90 / 16.90 ms` |
| **`opt_v3_fused` *(+ 8-warp HMMA + fused `combine+cvec`)*** | **148.8** | 133.5 | **244.0** | 305.2 | 140.5 | 138.1 | **185.02 (+6.8%)** | `3,942 / 4,106` | **`10.26 / 12.61 / 17.15 ms`** |
| **`opt_v3_prod` *(production flags, timing OFF — DEPLOYED)*** | **148.9** | 133.7 | 216.3 | 305.2 | 140.3 | 158.1 | **183.75 (+6.1%)** | `3,927 / 4,100` | — |

- **Live production verification (`strata-iq3-xxs.service`, `1 × 262144` `int8` KV + 100% VRAM experts + `DFlash2 Q4_0` + `strata-vision` warm on GPU):**
  - **VRAM:** **`22,074 / 32,768 MiB` used — `10,421 MiB` (`10.2 GiB`) free headroom** (enabling up to **`512K` `int8` KV context** via Engine Room preset `1 × 524288`!)
  - **Live Text:** **`170.0 tok/s`** | **Live Code:** **`273.4 tok/s`** | **Live GPU Vision:** **`0.23 s`** (`'Red'`)



