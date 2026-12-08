# Strata-V100 — Tesla V100 32GB (`sm_70`) Optimizations & Benchmarks

This fork of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.29` / engine `0.1.77`) adds custom **NVIDIA Volta (`sm_70`)** CUDA kernel/prefill optimizations (Round-5b + Round-6 `HMMA.884` + Round-7 8-warp K-quant/`IQ4_XS` `HMMA.884`, `IQ3_S`/`IQ3_XXS` `NT=512`, and fused decode `combine+cvec`), along with reproducible Tesla V100 32GB benchmarks and live-workload profiling data.

---

## Test Hardware

| Component | Spec |
|---|---|
| **GPU** | NVIDIA Tesla V100-SXM2-32GB (`Tesla PG500-216`, Volta `sm_70`, 32,768 MiB HBM2, 250 W TDP, locked 1,380 MHz) |
| **CUDA / Compiler** | CUDA 12.9.86 (`nvcc`, `-DCMAKE_CUDA_ARCHITECTURES=70`), GCC 14.2.0 |
| **Host CPU / RAM** | 6 physical cores / 10 logical processors (AVX2), 64 GiB DDR4 RAM, PCIe Gen3 x16 (`13.1 GB/s` H2D) |
| **Target Model** | `Qwen4-35B-A3B-UD-Q4_K_XL` (`q4_lite`, 40-layer trunk + RAM PLE + 100% VRAM `10,240/10,240` experts + `256K int8` KV) |
| **Vision** | `mmproj-Qwen4-35B-A3B-BF16.gguf` (`qwen3vl_merger`, 27L, GPU-resident via `strata-vision`, `951 MiB` model / `~1.37 GiB` total) |
| **Drafter** | `RadixArk/Qwen4-35B-A3B-Dflash2` packed to `Q4_0` (`213 MiB` pack, `301 MiB` total VRAM incl. `40K` draft head) |

---

## What's Added on Top of Upstream `v0.2.29`

1. **Custom Volta (`sm_70`) CUDA Kernels & Prefill Optimizations (16 files):**
   - **Volta FP16 Tensor Core (`wmma::mma_sync`) GDN & QSA prefill kernels** (`gdn_tc_v70.cuh`, `qsa_prompt_attn.cu`, `gemm.cu`, `kernels.cu`, `prefill.cpp`): `m8n8k4` split-K attention + `STRATA_PF_WMMA` / `STRATA_PF_WMMA2` + `STRATA_GDN_TC_V70` → **~4,000–4,210 tok/s** prompt prefill at 4K–32K context.
   - **Round-5b Volta Decode Optimizations:**
     - Fused `gr_mid_q8` prologue + full 32-column `q8_1` group in `gr_up_q8_sp_q32_dp4a_kernel` / `gr_down_q8_sp16_dp4a_kernel` (`fused_gr.cu`): eliminates ~20K launches and all `__threadfence`/`atomicAdd` (`-15% to -24%` on hyper-connection `mid+up`, `STACK: 0`).
     - Volta `m8n8k4` split-K attention for `n_q == 1` (`qsa_prompt_attn.cu`, `1.7–2.4×` faster single-token dense attention).
     - `native_small_mmvq_kernel` `SmallK <=` path (`native_mmvq.cu`, `-16.8%` on `Q4_0` small projections) and `q8_sm60.cuh` `NCOLS <= 2` int32 block-pair (`-3.6%` at `T=2`).
     - Fast CUDA top-10 router (`router_top10.cu`), `Q8_0` in-place dense packing (`native_dense.cpp`, `+0 MiB` VRAM), compact/streamed PLE (`expert_source.cpp`), and auxiliary CPU pinning (`aux_cpus.hpp`).
   - **Round-6 Volta `HMMA.884` Decode & DFlash2 Optimizations (all `STACK:0 LOCAL:0`, ON by default on `sm_70`):**
     - **Volta `HMMA.884` DFlash2 Causal SWA** (`dflash2.cu`, `attn_part_v70_hmma_kernel`): `m8n8k4.row.col` (`Q@K^T`) + in-register FP32 online softmax + `m8n8k4.row.row` (`P@V`, zero V-transpose, zero `Sc` SMEM) → **`2.22×` faster** (`77.7 → 35.0 µs`, draft `2.00 → 1.45 ms/rnd`).
     - **Volta `HMMA.884` Split-Planar Q8 Hyper-Connections (`T=3..8`)** (`fused_gr.cu`, `gr_down_q8_sp_v70_hmma_kernel` + `gr_up_q8_sp_v70_hmma_kernel`): zero T-padding waste, branchless `0x6400` `int8→FP16`, exact power-of-2 activation scaling, zero-barrier prologues → **`1.70×–2.27×` faster at `T=8`** (`43.6 / 58.1 → 25.6 µs`).
     - **Volta `HMMA.884` `Q6_K` GEMM (`T=5..8`)** (`native_mmvq.cu`, `q6k_v70_hmma_kernel`): coalesced warp-per-row loader + `0x6400` `u6→FP16` → **`1.69×` faster at `T=8`** (`248K` LM head `1,553.7 → 917.9 µs`; `40K` DFlash2 head `T=7`: `222.6 → 165.0 µs`).
     - **QSA `G=8` Zero-Waste `HMMA`** (`qsa_prompt_attn.cu`, `kRB = (G <= 8 ? 1 : 2)`): eliminates 50% zero-padded `HMMA` & softmax ops on Qwen4 (`52.4 → 48.75 µs` at `n_q=8`).
     - **`q8sm60` `even_lane` (`NCOLS <= 5`) + `kernel_k2048` (`K >= 4096, NCOLS >= 6`)** (`q8_sm60.cuh`): **`1.30×` faster** on `K=4096, N=2048` (`30.57 → 23.51 µs` at `T=8`).
     - **`STRATA_GU_NT512` Default ON for Volta `sm_70`** (`iq_kernels.cu`): `NT=512` compiles `Q4_K`/`Q5_K` MoE decode from `REG:98`/`STACK:16` down to **`REG:64 STACK:0` (32 warps/SM, double Volta occupancy)**, winning **6/6 prompts (`+2.3%` bit-exact)** and dropping `T=8` verify to **`16 ms`**.
   - **Round-7 Volta `sm_70` `IQ3_S` / K-Quant & Control-Vector Optimizations (all `STACK:0 LOCAL:0`, ON by default on `sm_70`):**
     - **8-Warp Zero-Shuffle Volta `HMMA.884` for `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`** (`native_mmvq.cu`, `REG:46–48 STACK:0 SHARED:12672`): 16-row / 16-way K-split with FP16 vector scale-unpacking and shape-aware dispatch → **`1.59×` `Q4_K`**, **`1.51×` `Q5_K`**, **`1.30×` `Q6_K`**, **`1.19×` `IQ4_XS`** vs `native_mmvq_il` at `T=8` while skipping `native_q8_1_interleave_kernel`.
     - **`IQ3_S (21)` / `IQ3_XXS (18)` `NT=512` MoE Gate/Up** (`iq_kernels.cu`, `STRATA_GU_IQ_NT512` default ON for `sm_70`): compiles to **`REG:64 STACK:0`** (up from `REG:80`), winning **6/6 prompts** bit-identically.
     - **Fused Decode `combine_cvec_gated_kernel` + `cvec_vec4_kernel` + `STRATA_CVEC_FUSE=1`** (`native_moe.cu`, `verify.cpp`, `cvec.cu`, `nv_defaults.cpp`): eliminates 34 standalone `cvec` launches + `bo_` HBM2 round-trips per decode window (`-0.12` to `-0.29 ms/window`), vectorizes remaining `combine` calls (`float4`), speeds up standalone `cvec` by `-40%`, and fuses prefill `cvec` (`+1.0–1.5%`).
     - **`WMMA2` `IQ3_XXS`/`IQ2_S` + Stack-Spill Reduction** (`iq_kernels.cu`, `prefill.cpp`): eliminates dynamic `WmmaPtrTable` stack copy + `w2_nl_reg` cap (`STACK:304 → 128` on `<21>`, `STACK:136 → 8` on `<18>/<22>`) and brings **40/40 layers** onto `WMMA2` (`8K` prefill **`+10.9%`**, `60K` prefill **`+8.4%`** to **`4,112 t/s`**).
2. **Upstream `v0.2.29` Integration:**
   - Includes Qwen4 `q4_lite` CUDA DFlash2 (PR `#7927` + `#7929`), quoted `</think>` empty-answer fix (`a16119da`), and native support for Qwen's 2026-12-07 updated MTP draft layer (`graft_mtp.py`).

---

## Headline Benchmark Results (Tesla V100 32GB)

### 0. Strata `v0.2.29` Round-7 (`Qwen4-35B-A3B-GSQ-RCO-IQ3_S` Uncensored, `cvec-nht` layers `1..39`, `10.2 GiB` Free VRAM)
`10,240/10,240` experts 100% VRAM (`12.22 GiB`), `256K int8` KV, `DFlash2 Q4_0`, `40K` EN vocab, `temperature=0.0`. Raw JSON in [`results/qwen4_gsq_iq3s_ab.json`](results/qwen4_gsq_iq3s_ab.json):

| Arm (`GSQ-RCO-IQ3_S` Uncensored) | `prose` | `full-swa` | `reasoning` | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | `8K` / `60K` Prefill | Steady `verify` `ms/win` (`prose`/`reason`/`code`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` *(pre-Round-7 `v0.2.29`)* | 137.8 | 126.7 | 213.5 | 269.4 | 154.0 | 138.0 | **173.23** | `3,569 / 3,792` | `10.71 / 13.62 / 18.61 ms` |
| `opt_v1` *(4-warp HMMA + WMMA2 + `cvec_vec4`)* | 144.4 | 129.4 | 222.3 | 301.3 | 148.5 | 146.6 | **182.08 (+5.1%)** | `3,895 / 4,062` | `10.70 / 13.01 / 17.39 ms` |
| **`opt_v2_nt512` *(+ `CVEC_FUSE=1` + `IQ3_S NT=512`)*** | 141.6 | 135.3 | 229.9 | **309.2** | 140.3 | **172.6** | **188.15 (+8.6%)** | **`3,957 / 4,112`** | `10.46 / 12.90 / 16.90 ms` |
| **`opt_v3_fused` *(+ 8-warp HMMA + fused `combine+cvec`)*** | **148.8** | 133.5 | **244.0** | 305.2 | 140.5 | 138.1 | **185.02 (+6.8%)** | `3,942 / 4,106` | **`10.26 / 12.61 / 17.15 ms`** |
| **`opt_v3_prod` *(production flags — deployed)*** | **148.9** | 133.7 | 216.3 | 305.2 | 140.3 | 158.1 | **183.75 (+6.1%)** | `3,927 / 4,100` | — |

- **Live production verification** (`1 × 262144` `int8` KV + GPU vision warm): **`22,074 / 32,768 MiB`** used (**`10,421 MiB` / `10.2 GiB` free VRAM**, supporting up to `512K` `int8` KV), **`170.0 tok/s`** text, **`273.4 tok/s`** code, **`0.23 s`** GPU vision.

### 0b. Strata `v0.2.29` (`sm_70` + Round-6 + `STRATA_GU_NT512`) & Unsloth 2026-12-07 MTP A/B (`UD-Q4_K_XL`)
Same binary (`10,240/10,240` experts 100% VRAM, `256K int8` KV, `40K` EN vocab, `temperature=0.0`). Raw JSON in [`results/qwen4_v0229_ab.json`](results/qwen4_v0229_ab.json):

| Arm (`v0.2.29` `sm_70` + Round-6) | `prose` | `full-swa` | `reasoning` | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | Verify Window (`T=1..8 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `df2_nt256` *(DFlash2 `Q4_0`, `NT=256`)* | 145.8 | 136.0 | 239.6 | 305.3 | 138.9 | 154.4 | **186.67** | `9 10 12 13 14 15 17 18` |
| **`df2_nt512` *(DFlash2 `Q4_0`, `STRATA_GU_NT512=1` — default)*** | **148.2** | **138.6** | **245.1** | **312.3** | **142.4** | **159.0** | **190.93 (+2.3%)** | **`8 9 11 11 13 14 16 16`** |
| `mtp_old` *(Dec 4 MTP `Q5_K`, `--spec 4`, `NT=512`)* | 144.5 | 129.6 | 185.9 | 256.7 | 140.3 | 160.4 | **169.57** | `8 9 11 11 13 14 - 16` |
| **`mtp_new` *(Dec 7 Unsloth MTP `graft_mtp.py`, `--spec 4`, `NT=512`)*** | **152.9** | **141.9** | **204.0** | 251.9 | **141.1** | **166.8** | **176.43 (+4.0%)** | **`8 9 11 11 13 14 - 16`** |

### 1. Round-6 Volta `HMMA.884` End-to-End A/B (`v0.2.27` `sm_70`, Reddit Prompt Suite)
Same binary (`10,240/10,240` experts 100% VRAM, `256K int8` KV, `DFlash2 Q4_0`, `--spec 8`, `temperature=0.0`). Raw JSON in [`results/qwen4_v0227_r6_hmma_ab.json`](results/qwen4_v0227_r6_hmma_ab.json):

| Arm | `prose` | `full-swa` | `reasoning` | `code-edit` | `8k` ctx | `60k` ctx | 6-Case Mean | Verify Window (`T=1..8 ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `r6_off_c35` *(Round-6 OFF, 40K EN, conf 0.35)* | 147.9 | 141.2 | 222.5 | 259.2 | 135.9 | 149.8 | **176.1** | `9 10 12 13 15 17 20 22` |
| **`r6_on_c35` *(Round-6 ON, 40K EN, conf 0.35)*** | **147.9** | 138.1 | **242.4** | **307.9** | **141.8** | **158.3** | **189.4 (+7.6%)** | **`8 9 11 12 13 14 16 17`** |
| `r6_on_c25` *(Round-6 ON, 40K EN, conf 0.25)* | 146.6 | **146.6** | 202.9 | 293.8 | 133.3 | **168.9** | 182.0 | `8 9 11 12 13 14 16 17` |
| **`r6_on_c35_nat` *(Round-6 ON, 248K native head)*** | 142.0 | 137.4 | 207.4 | **363.0** | **147.2** | 142.6 | **189.9 (+7.9%)** | `9 10 11 12 14 15 17 18` |

- **Live production verification** (`strata` + GPU vision warm, `1,961 MiB` free VRAM): **`184.3 tok/s`** text, **`323.3 tok/s`** code, **`0.19 s`** GPU vision.

### 2. Same-Binary A/B: No-Spec vs Native MTP vs DFlash2 (`v0.2.27` `sm_70`)
All arms run on the exact same `v0.2.27` `sm_70` binary with **`10,240/10,240` experts 100% VRAM resident** (zero-doorbell CUDA graph), **`256K int8` KV**, `--prefill 8192`, `temperature=0.0`, thinking off. Raw JSON data in [`results/qwen4_v0227_dflash2_vs_mtp.json`](results/qwen4_v0227_dflash2_vs_mtp.json) and [`results/qwen4_v0227_dflash2_q4_sweep.json`](results/qwen4_v0227_dflash2_q4_sweep.json).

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

- **Parallel DFlash2 `Q4_0` drafting latency:** **`1.53–1.58 ms`** per window for up to 7–8 speculative tokens (vs `~3.0–3.5 ms` autoregressive MTP for 3 tokens), achieving **`4.13` tok/step** on the 512-token Python/CUDA code benchmark and **`4.62` tok/step (`255.1 tok/s` engine decode)** in live production code testing.
- **Prompt prefill (same run):** **`3,922 tok/s`** @ 4K, **`4,080 tok/s`** @ 16K, **`4,203 tok/s`** @ 32K.
- **VRAM savings:** DFlash2 `Q4_0` uses **`301 MiB`** total VRAM (`570 MiB` less than MTP), allowing **`10,240/10,240` experts (100% VRAM) + `256K int8` KV + `DFlash2 Q4_0` + GPU `strata-vision` simultaneously** with **`1,961 MiB` free VRAM** (`30,534 / 32,768 MiB` used with `--prefill 4096`).

### 2. Live 64-Request Agentic + Vision Session Profiling (up to 106K Context)
Captured over a real coding + screenshot session (`58 → 106,015` context tokens, `98.41%` KV reuse, `66,672` generated tokens) in [`results/qwen4_live_106k_workload_profile.json`](results/qwen4_live_106k_workload_profile.json):
- Diagnosed why `--expert-cache auto` + `--vram-elastic` + `--prefill 8192` under-allocated experts (`8,577 / 10,240`) and disabled the zero-doorbell CUDA graph (`cpu_workers` pegged at `90–99%`, `19K IRQ/s`, decode capped at `136 tok/s` weighted).
- Fixing this with `--expert-cache 10240 --prefill 4096` + `vram_elastic=false` + `DFlash2 Q4_0` cut verify-window latencies by **-33% to -48%** (`14/16/21/23/33 ms` → **`9/10/12/13/22 ms`** for `T=1/2/3/4/8`), dropped CPU expert work to `0.00 ms`, and lifted live code decode to **`255.1 tok/s`** while keeping GPU vision warm (`0.20 s` image turns) and **`1,961 MiB`** VRAM free.

---

## Build & Run on Tesla V100 (`sm_70`)

### Build (`q4_lite` for Qwen4-35B-A3B)
```bash
cmake -S engine -B build-sm70-q4lite \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=70 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_PORTABLE=OFF \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON

cmake --build build-sm70-q4lite -j$(nproc) --target strata
```

### Pack Qwen4-35B-A3B DFlash2 (`Q4_0` + `Q4_0` Selector)
Download `model.safetensors` and `config.json` from [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), then run:
```bash
python3 terminal/tools/dflash2_pack.py \
  model.safetensors config.json qwen4-35b-a3b-dflash2.q4_0-selq4.pack \
  --q4_0 --q4_0-selector
```

### Recommended Runtime Flags (`1 × 256K int8 KV`, 100% VRAM + GPU Vision)
```bash
# Key Volta sm_70 environment variables
export STRATA_NO_ARENA_THP=1
export STRATA_SM70_TABLE=1
export STRATA_OWNED_PRICE=exact
export STRATA_ADAPT_OVERLAP_RESIDENT=1
export STRATA_PF_WMMA=1 STRATA_PF_WMMA2=1
export STRATA_GDN_TC_V70=1 STRATA_GDN_SPLIT=1 STRATA_GDN_REC_WARP=2 STRATA_GDN_CONVL2=2
export STRATA_QSA_PF_F16Q=1 STRATA_QSA_SPLIT_ATTN=1
export STRATA_CUDA_ROUTER_FAST=1 STRATA_MMVQ_IL_PF=1 STRATA_Q8_INPLACE=1
export STRATA_Q8_SM60_BPS=8 STRATA_ATTN_MERGE_V2=1 STRATA_SELECT_SIMT=2
export STRATA_HC_Q8=1 STRATA_HC_Q8_SP=1
export STRATA_PLE_COMPACT=1 STRATA_PLE_COPY_STREAM=1
export STRATA_QFUSE=1 STRATA_FUSE_WAIT=1 STRATA_DEQUANT_SIDE=1 STRATA_GU_NT512=1
export STRATA_AUX_CPUS=auto

# Core engine flags (use --prefill 8192 if running CPU vision or 131K context)
./build-sm70-q4lite/strata --serve \
  --pack <PACK_DIR> \
  --native <TRUNK40_GGUF> --native-dense-gguf <TRUNK40_GGUF> --ple-gguf <SHARD2_GGUF> \
  --expert-profile <PACK_DIR>/expert-profile.bin \
  --expert-cache 10240 --prefill 4096 --max-context 262144 --kv int8 \
  --vision --draft dflash2 --draft-model qwen4-35b-a3b-dflash2.q4_0-selq4.pack \
  --draft-tap block-input --draft-fallback none \
  --mtp-draft-vocab draft_vocab_en.bin --spec 8 --draft-conf 0.35 \
  --lookup-max-t 8 --resident-experts --no-prefill-borrow --ple-io ram --vram-reserve-mib 700
```

---

## Full Report & Raw Benchmark Data

- **[Full V100 Performance & Profiling Report](v100_strata_performance_report.md)** — complete kernel-level `nsys`/`ncu` profiling history across `v0.2.15 → v0.2.27` for both `Qwen3.8-Flash-Next IQ3_S` and `Qwen4-35B-A3B UD-Q4_K_XL`.
- **[`results/qwen4_v0227_r6_hmma_ab.json`](results/qwen4_v0227_r6_hmma_ab.json)** — 7-arm Round-6 Volta `HMMA.884` A/B + `--draft-conf` & `248K` native head sweep across `prose`, `full-swa`, `reasoning`, `code-edit`, `8k`, and `60k`.
- **[`results/qwen4_v0227_dflash2_vs_mtp.json`](results/qwen4_v0227_dflash2_vs_mtp.json)** — 6-arm `v0.2.27` No-Spec vs MTP vs DFlash2 (`Q8_0`/`Q4_0`/`native`) benchmark.
- **[`results/qwen4_v0227_dflash2_q4_sweep.json`](results/qwen4_v0227_dflash2_q4_sweep.json)** — `DFlash2 Q4_0` `--spec`, `--draft-conf`, and vocab sweep (`40K` EN vs `106K` multilingual).
- **[`results/qwen4_live_106k_workload_profile.json`](results/qwen4_live_106k_workload_profile.json)** — 64-request real-workload + 2-second hardware telemetry summary.
- **[`results/qwen4_v0226_r5b_mtp_hcq8.json`](results/qwen4_v0226_r5b_mtp_hcq8.json)** & **[`results/qwen4_v0226_r5b_mtp_bf16hc.json`](results/qwen4_v0226_r5b_mtp_bf16hc.json)** — `HC_Q8=1` vs pure BF16 hyper-connection comparison.

---

## Credits

- Upstream engine: [Niko1221/Strata](https://github.com/Niko1221/Strata) and contributors.
- Qwen4-35B-A3B DFlash2 CUDA & prefill tap support: `@ferstar` (PR `#7927`, `#7929`), `@li-yifei` (PR `#7797`), `@Noir-Lime` (PR `#7810`, `#7949`).
- Qwen4-35B-A3B DFlash2 draft weights: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
