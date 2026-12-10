# MobileNet v1 1.0 (224x224, INT8) Width-Scaling Experiment on AWS F2

Controlled width-scaling evaluation of Coral NPU configurations (`S`, `1+2`, `5`, `Ideal`) on full-width **MobileNet v1 1.0 (224x224, per-channel INT8)**, measured on AWS `f2.6xlarge` (VU47P at 50 MHz) reusing the exact existing `#17` AGFIs with **no RTL or DCP rebuilds**.

## Key Findings

- **Wider channels flip the `1+2` vs. matrix-engine (`5` / `Ideal`) ranking decisively.** On MobileNet v1 0.25, `1+2` beat `5` by 9.1% and came within **4.0%** (`1.04x`) of `Ideal`. On MobileNet v1 1.0, **`5` beats `1+2` by 2.11x** (`276.5M` vs. `583.6M` cycles) and **`Ideal` beats `1+2` by 2.62x** (`222.4M` vs. `583.6M` cycles, a **61.9%** cycle reduction) and achieves **6.22x** speedup over `S` (`1,384.1M` cycles).
- **Glue-op Amdahl ceiling collapses at 1.0 width.** Unaccelerated glue ops drop from **55.5%** of `Ideal` cycles on 0.25 (`21.26M / 38.34M`) to **12.9%** on 1.0 (`28.69M / 222.43M`), and from **35.6%** to **2.1%** on `S`.
- **Matrix engine (Idea 5) scales monotonically with channel width.** Pointwise conv cycles drop **9.07x** (`S` to `5`) and **9.35x** (`S` to `Ideal`), outperforming `1+2`'s `vdot4a` vector kernel by **1.34x** at `32->64`, **2.97x** at `128->256`, **4.43x** at `512->512`, **5.38x** at `1024->1024`, and **7.07x** at `1024->1001`.
- **DMA row tiling (Idea 4) delivers a 4.55x speedup on Layer 0 from DDR4.** `Ideal` beats `5` by **54.1M cycles (1.24x)**, of which **46.6M cycles (86%)** come from DMA row tiling on Layer 0 (`3x3` stride-2 conv, `224x224x3 -> 112x112x32`), cutting Layer 0 `extWait` by **99.0%** (`47.41M -> 0.46M` cycles).
- **Bit-exactness verified on all 4 configurations on F2 and `npusim`.** Every configuration passed all **28 conv/dw layers** (**5,043,689** output bytes checked byte-by-byte against TFLite Micro reference kernels) with **0 `+1` ties**, **0 other mismatches**, and identical output checksum `0x24b584fd`.

## Experimental Setup

- **Branch & Commit:** `exp-mobilenet-1.0` at commit `31be634e` (branched from `main` `2faeb9f2`; zero RTL changes).
- **Model:** Official Google Coral pre-trained ImageNet MobileNet v1 1.0 (`224x224`, 1,001 classes, per-channel symmetric INT8 weights across all 28 conv/depthwise layers, `UINT8 <-> INT8` I/O `QUANTIZE` wrappers), stored at `tests/cocotb/tutorial/tfmicro/models/mobilenet_v1_1_0_224_int8.tflite` (4,603,838 bytes, SHA-256 `e4b7ecf7e7c921743de2164bb9d053a9a27c94c7e42da67b329bbbe0db1be5c4`, sourced from `google-coral/test_data/tf2_mobilenet_v1_1.0_224_ptq.tflite`).
- **Memory Placement (DDR4 Runner `//fpga:f2_mobilenet_1_0`):** Because weights (4.39 MB), `tensor_arena` (~9 MB peak with VME packed weights + `112x112x64` int32 scratch), and per-layer transposed weight heap (~3 MB peak for `1024x1024`) exceed the 4 MB on-chip SRAM (`0x2000_0000`), all bulk model data lives in the 2 GB external DDR4 window (`0x8000_0000`) uniformly across all 4 configurations:
  - `.text` + `.rodata` (~221 KB) in 1 MB ITCM (`0x0000_0000`)
  - `.data` + `.bss` (including 24 KB DMA tile arena) + stack in 1 MB DTCM (`0x0010_0000`)
  - `saved_output` (1 MB, Pass 2 verification only, NOLOAD) in 4 MB SRAM (`0x2000_0000`)
  - `.ddr_data` (4.39 MB model flatbuffer) + `.ddr_bss` (16 MB `tensor_arena`, NOLOAD) + `.heap` (16 MB `malloc` heap, NOLOAD) in DDR4 (`0x8000_0000`)
  - Total SPI upload per run: ~4.60 MB (`~88 s` with full `--verify` readback at ~53.6 KB/s).
- **Build & Execution:** Pinned x86_64 Linux RISC-V toolchain (`yingwei`, Ubuntu 24.04) with `--//sw/utils:read_perf_counters` enabled on all 4 F2 bundles. Executed on AWS `f2.6xlarge` (`i-0c32f69d022dd4e1b`, slot 0, 50 MHz core clock) on 2026-12-10 (`21:32Z` to `22:23Z`), followed by automatic S3 upload and instance shutdown (`stopped`).

## MobileNet v1 1.0 Results on AWS F2 (50 MHz)

| Config | AGFI (Reused from #17) | Kernel Flags (`--//sw/opt/litert-micro:` ...) | Cycles | Time (50 MHz) | vs. `S` | vs. `1+2` | Instructions | CPI | `memStall` | `extWait` | `noDispatch` | Verification |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `S` | `agfi-0778d7e3946cffe9a` (`B`) | `rvv_conv` | 1,384,094,699 | 27.68 s | 1.00x | 0.42x | 161,353,541 | 8.58 | 1,268,978,382 (91.7%) | 1,104,704,614 (79.8%) | 93.5% | PASS (`0x24b584fd`, 0 err) |
| `1+2` | `agfi-02aa1e4f6e784ab8e` (`1+2`) | `rvv_conv`, `dot4`, `fused_requant` | 583,648,979 | 11.67 s | 2.37x | 1.00x | 65,257,130 | 8.94 | 541,968,981 (92.9%) | 482,982,708 (82.8%) | 94.0% | PASS (`0x24b584fd`, 0 err) |
| `5` | `agfi-00e121aa18cda4109` (`5`) | `rvv_conv`, `conv_engine_select` | 276,539,066 | 5.53 s | 5.01x | 2.11x | 37,788,849 | 7.32 | 241,948,921 (87.5%) | 213,449,148 (77.2%) | 90.8% | PASS (`0x24b584fd`, 0 err) |
| `Ideal` | `agfi-09a5945e77f6e5f79` (`All`) | `rvv_conv`, `dot4`, `fused_requant`, `tiling_dma`, `conv_engine_select` | **222,431,851** | **4.45 s** | **6.22x** | **2.62x** | **36,092,012** | **6.16** | **190,122,321 (85.5%)** | **166,271,985 (74.8%)** | **89.1%** | PASS (`0x24b584fd`, 0 err) |

Other stall counters across all 4 runs: `tcmWait` is `0` (0.0%), `fetchWait` is `84-97` cycles (0.0%), `lsuFull` is `0.5%-2.6%`, `vecDataWait` is `1.0%-6.4%`, and `rvvFull` is `<= 0.03%`. Shell Vccint power read `4 W` avg / `5 W` max across all 4 configurations (same as `#17`).

### Local `npusim` Verification Summary (Pre-F2)

All 4 configurations were verified locally on `npusim` (functional ISS, without perf counter CSRs; `Ideal` using `--//sw/opt/litert-micro:conv_tiling` memcpy backend) before F2 execution. Instruction counts match the pinned Linux F2 counts within `0.04%` (the tiny difference is the perf counter read instructions enabled on F2 and Mac vs. pinned Linux GCC):

| Config | `npusim` Instructions | `conv/dw` Share (Inst.) | Checksum | Layers / Bytes Checked | `+1` Ties / Other | Status |
| --- | ---: | ---: | --- | --- | --- | --- |
| `S` | 161,339,832 | 94.7% | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |
| `1+2` | 65,243,421 | 86.8% | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |
| `5` | 37,775,140 | 77.2% | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |
| `Ideal` | 36,040,605 | 76.1% | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |

## Side-by-Side Comparison: MobileNet v1 0.25 vs. 1.0 (AWS F2, 50 MHz)

MobileNet v1 0.25 numbers are from `#17` (`17-c98b282f` for `S`, `1+2`, `5`; `17b-f3675c30` for `All` / `Ideal`), where weights lived in ITCM/SRAM and activations in 4 MB SRAM. MobileNet v1 1.0 runs all bulk weights and activations from DDR4.

| Metric | MobileNet v1 0.25 (SRAM) | MobileNet v1 1.0 (DDR4) | Shift from 0.25 to 1.0 |
| --- | ---: | ---: | --- |
| `S` cycles | 59,732,121 (1.00x) | 1,384,094,699 (1.00x) | 23.2x more cycles (~14x MACs + DDR4 latency) |
| `1+2` cycles (vs. `S`) | 39,924,222 (1.50x) | 583,648,979 (2.37x) | `1+2` speedup grows from 1.50x to 2.37x |
| `5` cycles (vs. `S`) | 43,912,545 (1.36x) | 276,539,066 (5.01x) | `5` speedup jumps from 1.36x to 5.01x |
| `Ideal` cycles (vs. `S`) | 38,339,375 (1.56x) | 222,431,851 (6.22x) | `Ideal` speedup jumps from 1.56x to 6.22x |
| **`1+2` vs. `5` ratio** | **0.91x** (`1+2` wins by 9.1%) | **2.11x** (**`5` wins by 2.11x**) | **Matrix engine pulls decisively ahead of `1+2`** |
| **`1+2` vs. `Ideal` gap** | **1.04x** (4.0% reduction) | **2.62x** (**61.9% reduction**) | **15x wider relative gap in favor of `Ideal`** |
| Glue-op share on `S` | 35.6% (21.24M cyc) | 2.1% (28.69M cyc) | Glue overhead shrinks 17x as a share of `S` |
| Glue-op share on `1+2` | 53.2% (21.26M cyc) | 4.9% (28.64M cyc) | Glue overhead shrinks 11x as a share of `1+2` |
| Glue-op share on `Ideal` | 55.5% (21.26M cyc) | 12.9% (28.69M cyc) | Glue overhead shrinks 4.3x as a share of `Ideal` |
| `extWait` share (`S` / `Ideal`) | 25.4% / 18.4% | 79.8% / 74.8% | DDR4 single-beat latency dominates untiled layers |

### Cycle Breakdown by Operator Class

| Model & Config | Conv0 (`3x3` s2) | 13x Depthwise (`3x3`) | 14x Pointwise (`1x1`) | Glue Ops | Total Cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| **0.25 `S`** | 4,457,866 (7.5%) | 7,531,694 (12.6%) | 26,506,125 (44.4%) | 21,236,436 (35.6%) | 59,732,121 |
| **0.25 `1+2`** | 4,114,345 (10.3%) | 6,239,494 (15.6%) | 8,313,608 (20.8%) | 21,256,775 (53.2%) | 39,924,222 |
| **0.25 `5`** | 4,439,832 (10.1%) | 7,558,181 (17.2%) | 10,653,034 (24.3%) | 21,261,498 (48.4%) | 43,912,545 |
| **0.25 `Ideal`** | 3,527,355 (9.2%) | 6,904,788 (18.0%) | 6,645,489 (17.3%) | 21,261,743 (55.5%) | 38,339,375 |
| **1.0 `S`** | 59,705,466 (4.3%) | 51,182,948 (3.7%) | 1,244,515,705 (89.9%) | 28,690,580 (2.1%) | 1,384,094,699 |
| **1.0 `1+2`** | 59,324,305 (10.2%) | 47,528,834 (8.1%) | 448,154,517 (76.8%) | 28,641,323 (4.9%) | 583,648,979 |
| **1.0 `5`** | 59,737,509 (21.6%) | 51,130,108 (18.5%) | 137,167,727 (49.6%) | 28,503,722 (10.3%) | 276,539,066 |
| **1.0 `Ideal`** | **13,128,309 (5.9%)** | 47,504,694 (21.4%) | **133,106,988 (59.8%)** | 28,691,860 (12.9%) | **222,431,851** |

### Why Width Scaling Changes the Architectural Conclusion

1. **Matrix engine tile reuse beats `vdot4a` on both compute and memory bandwidth.** In `1+2`, `Conv1x1PerChannel` streams unpacked int8 activations and packed 32-bit weights from DDR4 into 4-element `vdot4a` MACs (`448.2M` pointwise cycles, `82.8%` `extWait`). In `5` and `Ideal`, every pointwise layer of MobileNet v1 1.0 has `in_d >= 32` and `out_d >= 64` (above `kDot4VectorMaxDepth = 64`), so all 14 pointwise layers execute on the 16x16 VME matrix engine (`137.2M` cycles on `5`, `133.1M` cycles on `Ideal`). Because VME reuses each loaded A/B tile across 16x16 outer products, it cuts both instruction count and DDR4 memory traffic dramatically: `extWait` falls from `1,104.7M` (`S`) to `483.0M` (`1+2`) to `213.4M` (`5`) to `166.3M` (`Ideal`).
2. **Glue ops no longer hide accelerator gains.** On 0.25, `21.26M` cycles of unaccelerated glue ops bounded the maximum full-model speedup over `S` to `2.81x` even with an infinitely fast conv/dw unit, compressing `1+2` vs. `Ideal` into a `4.0%` sliver. On 1.0, pointwise convs account for **89.9%** of `S` and glue ops are only **2.1%** (`28.69M` cycles), letting the `9.35x` pointwise speedup translate into a **6.22x** full-model speedup.
3. **DMA row tiling shines on DDR4 when rows fit DTCM.** On `Ideal`, Layer 0 (`3x3` stride-2 conv) drops from `59.7M` cycles (`extWait = 47.4M`) to `13.1M` cycles (`extWait = 0.46M`, a **4.55x** speedup and **99.0%** reduction in external waits). By contrast, none of the 13 depthwise layers at 1.0 width fit inside the default 24 KB DTCM row-tiling budget (`CORALNPU_TILE_BUDGET_BYTES = 24 KB`), because `out_w * out_d * 4` alone is `14-28 KB` per row before double-buffered input/output rows. Those untiled depthwise layers now take `47.5M` cycles (**21.4%** of `Ideal`) and represent the primary remaining software optimization opportunity (e.g., increasing `CORALNPU_TILE_BUDGET_BYTES` for highmem DTCM or channel-tiling depthwise rows).

## Per-Layer Breakdown (MobileNet v1 1.0 on AWS F2, 50 MHz)

| Layer | Type | Shape (`H x W`, `Cin -> Cout`) | `S` Cycles | `1+2` Cycles | `5` Cycles | `Ideal` Cycles | `Ideal` vs. `S` | `Ideal` vs. `1+2` | `S` `extWait` | `Ideal` `extWait` |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `conv` | `112x112`, `3->32` (`3x3` s2) | 59,705,466 | 59,324,305 | 59,737,509 | **13,128,309** | 4.55x | 4.52x | 47,408,658 | 463,272 |
| 1 | `dw` | `112x112`, `32` (`3x3` s1) | 7,675,095 | 7,095,430 | 7,668,726 | 7,094,199 | 1.08x | 1.00x | 5,512,873 | 5,498,559 |
| 2 | `conv` | `112x112`, `32->64` (`1x1`) | 65,829,613 | 29,316,929 | 23,061,682 | **21,876,053** | 3.01x | 1.34x | 52,078,596 | 17,726,789 |
| 3 | `dw` | `56x56`, `64` (`3x3` s2) | 8,086,985 | 7,546,747 | 8,072,850 | 7,530,780 | 1.07x | 1.00x | 6,041,599 | 5,955,932 |
| 4 | `conv` | `56x56`, `64->128` (`1x1`) | 59,498,308 | 23,277,330 | 12,155,967 | **11,554,347** | 5.15x | 2.01x | 47,456,541 | 9,801,499 |
| 5 | `dw` | `56x56`, `128` (`3x3` s1) | 8,159,304 | 7,541,108 | 8,152,331 | 7,541,470 | 1.08x | 1.00x | 5,921,832 | 5,902,537 |
| 6 | `conv` | `56x56`, `128->128` (`1x1`) | 111,995,110 | 40,796,495 | 18,371,531 | **17,776,769** | 6.30x | 2.29x | 89,501,628 | 15,434,352 |
| 7 | `dw` | `28x28`, `128` (`3x3` s2) | 3,995,729 | 3,772,588 | 3,989,222 | 3,773,412 | 1.06x | 1.00x | 3,035,564 | 3,041,697 |
| 8 | `conv` | `28x28`, `128->256` (`1x1`) | 56,499,093 | 20,643,057 | 7,256,216 | **6,953,762** | 8.12x | 2.97x | 45,218,928 | 6,013,168 |
| 9 | `dw` | `28x28`, `256` (`3x3` s1) | 4,593,499 | 4,250,534 | 4,591,689 | 4,249,065 | 1.08x | 1.00x | 3,353,088 | 3,344,401 |
| 10 | `conv` | `28x28`, `256->256` (`1x1`) | 109,410,786 | 38,282,638 | 11,717,374 | **11,412,094** | 9.59x | 3.35x | 87,633,598 | 9,984,637 |
| 11 | `dw` | `14x14`, `256` (`3x3` s2) | 2,022,530 | 1,899,345 | 2,020,228 | 1,899,729 | 1.06x | 1.00x | 1,545,218 | 1,539,131 |
| 12 | `conv` | `14x14`, `256->512` (`1x1`) | 56,758,133 | 20,073,733 | 5,115,258 | **4,963,105** | 11.44x | 4.04x | 45,683,984 | 4,309,055 |
| 13 | `dw` | `14x14`, `512` (`3x3` s1) | 2,766,342 | 2,560,683 | 2,764,651 | 2,561,139 | 1.08x | 1.00x | 2,033,995 | 2,029,393 |
| 14 | `conv` | `14x14`, `512->512` (`1x1`) | 112,247,031 | 38,680,473 | 8,872,853 | **8,721,617** | 12.87x | 4.44x | 90,494,608 | 7,612,935 |
| 15 | `dw` | `14x14`, `512` (`3x3` s1) | 2,767,409 | 2,561,318 | 2,764,380 | 2,561,090 | 1.08x | 1.00x | 2,035,059 | 2,029,522 |
| 16 | `conv` | `14x14`, `512->512` (`1x1`) | 112,488,510 | 38,678,407 | 8,873,438 | **8,721,648** | 12.90x | 4.43x | 90,736,087 | 7,612,966 |
| 17 | `dw` | `14x14`, `512` (`3x3` s1) | 2,766,512 | 2,561,201 | 2,764,530 | 2,560,706 | 1.08x | 1.00x | 2,034,165 | 2,029,141 |
| 18 | `conv` | `14x14`, `512->512` (`1x1`) | 112,483,249 | 38,678,407 | 8,873,489 | **8,722,250** | 12.90x | 4.43x | 90,730,825 | 7,613,568 |
| 19 | `dw` | `14x14`, `512` (`3x3` s1) | 2,768,027 | 2,561,201 | 2,764,575 | 2,562,177 | 1.08x | 1.00x | 2,035,677 | 2,030,609 |
| 20 | `conv` | `14x14`, `512->512` (`1x1`) | 112,487,092 | 38,678,602 | 8,873,256 | **8,722,348** | 12.90x | 4.43x | 90,734,668 | 7,613,666 |
| 21 | `dw` | `14x14`, `512` (`3x3` s1) | 2,768,279 | 2,561,201 | 2,765,226 | 2,561,139 | 1.08x | 1.00x | 2,035,931 | 2,029,574 |
| 22 | `conv` | `14x14`, `512->512` (`1x1`) | 112,494,258 | 38,679,576 | 8,873,145 | **8,722,201** | 12.90x | 4.43x | 90,741,835 | 7,613,519 |
| 23 | `dw` | `7x7`, `512` (`3x3` s2) | 1,045,961 | 981,079 | 1,044,923 | 981,162 | 1.07x | 1.00x | 796,919 | 794,691 |
| 24 | `conv` | `7x7`, `512->1024` (`1x1`) | 65,282,550 | 23,502,962 | 4,667,992 | **4,588,901** | 14.23x | 5.12x | 53,548,433 | 3,973,955 |
| 25 | `dw` | `7x7`, `1024` (`3x3` s1) | 1,767,276 | 1,636,399 | 1,766,777 | 1,628,626 | 1.09x | 1.00x | 1,308,136 | 1,295,728 |
| 26 | `conv` | `7x7`, `1024->1024` (`1x1`) | 129,358,481 | 46,155,301 | 8,653,638 | **8,574,646** | 15.09x | 5.38x | 106,106,412 | 7,440,545 |
| 27 | `conv` | `1x1`, `1024->1001` (`1x1`) | 27,683,491 | 12,710,607 | 1,801,888 | **1,797,247** | 15.40x | 7.07x | 24,999,255 | 1,547,188 |

## Artifacts, Commits, and Raw Logs

- **Git Commit (Runner + Model):** `31be634e` on branch `exp-mobilenet-1.0` (`fpga/sw/f2_mobilenet_1_0.cc`, `fpga/f2/python/run_f2_mobilenet_1_0.py`, `fpga/f2/python/f2_mobilenet_1_0_test.py`, `fpga/BUILD`, `tests/cocotb/tutorial/tfmicro/BUILD`, `rules/utils.bzl`).
- **Pinned Linux x86 F2 Run Bundles (SHA-256):**
  - `f2_run_mnet10-S.tar.gz`: `5d9d54df2af2f0f8fe4f6f59ef0f9fb1af19d7c3643a7ed895e5aad7c2a500f4`
  - `f2_run_mnet10-1+2.tar.gz`: `9d8746b7e0a6de2c615ed58d0c36e7830a5b4e1537545c43c11514c69f0b698f`
  - `f2_run_mnet10-5.tar.gz`: `207a19bf3688b16f1004ee3d9a623ca23407fa215d7a27375e0644077c0a1791`
  - `f2_run_mnet10-Ideal.tar.gz`: `0f263099cc2521b8a6e699c0eb304b94e5cf8619915223afc5395adb79f687cb`
- **S3 Raw F2 Logs & Binary Dumps:** `s3://mlxlo-2026-ut-austin/work/mlxlo-team-5/f2_runs/mnet1_0/` (`results.tgz`, `session.log`, `summary.txt`, `status.txt`).
- **Local Worktree Raw F2 Logs (gitignored `results_*/`):**
  - `results_mobilenet_1_0/summary.txt`
  - `results_mobilenet_1_0/session.log`
  - `results_mobilenet_1_0/{S,1+2,5,Ideal}/mobilenet/{report.txt,run.log,f2_mnet.bin}`
  - `results_mobilenet_1_0/{S,1+2,5,Ideal}/{smoke.log,loaded.txt,power_mobilenet.txt}`
- **0.25 Reference Raw F2 Logs:** `s3://mlxlo-2026-ut-austin/work/mlxlo-team-5/f2_runs/17-c98b282f/` and `17b-f3675c30/`.
