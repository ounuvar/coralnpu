# MobileNet v1 1.0 (224x224, INT8) DMA/DTCM Optimization Results on AWS F2

Real-hardware AWS `f2.6xlarge` (VU47P at 50 MHz) measurements of our pure-software DMA/DTCM kernel optimizations (`Ideal-dw-tile` and `Ideal-opt`) on branch `exp-mobilenet-1.0-dma` (kernel commit `90726308`), reusing the exact existing `#17` `Ideal` AGFI (`agfi-09a5945e77f6e5f79`, **zero RTL/HDL changes**).

## Headline Results

- **`Ideal-opt-conv0-qmacc` (v3, custom `vqmacc.vv` RTL on `agfi-0613694950e5a519c`) hits 43.16 M cycles (0.86 s at 50 MHz)** — **652.0x faster than Stock Scalar Baseline `B`** (`28,143 M` cycles / `9.4 min`), **32.07x faster than Vectorized Baseline `S`**, and **1.31x faster across all 13 depthwise layers** (`16.53 M -> 12.59 M` cycles, up to **1.70x** on Layer 1 `2.70 M -> 1.59 M`), all bit-exact (`0x24b584fd`, 28 layers, 5,043,689 bytes, 0 mismatches).
- **`Ideal-opt-conv0` hits 47.10 M cycles (0.94 s at 50 MHz — sub-second full-width MobileNet v1 1.0!)** — **29.39x faster than `S`**, **12.39x faster than `1+2`**, and **4.72x faster than untiled `Ideal`** (all bit-exact: checksum `0x24b584fd`, 28 conv/dw layers, 5,043,689 bytes checked, 0 `+1` ties, 0 mismatches).
- **Target 4 (`Ideal-opt-conv0`, adds DTCM-staged Im2col + VME for `Conv0`):** Drops `Layer 0` (`3x3` s2) from `12.47 M` to **`5.72 M` cycles** (**2.18x** over `Ideal-opt-glue`, **10.44x** over `S`), cutting full-model cycles from `53.84 M` to **`47.10 M`**.
- **`Ideal-opt-glue` hits 53.84 M cycles (1.08 s at 50 MHz)** — **25.71x faster than `S`**, **10.84x faster than `1+2`**, **4.13x faster than untiled `Ideal`**, and **1.49x faster than `Ideal-opt`**.
- **External DDR4 waits (`extWait`) collapsed 250.6x (-99.6%) vs. `S`** (`1,104.70 M` -> `166.27 M` on `Ideal` -> `17.96 M` on `Ideal-opt` -> **`4.41 M` (`8.2%`) on `Ideal-opt-glue`**).
- **Target 1 (`Ideal-dw-tile`, 512 KiB highmem DTCM tile budget):** Drops full-model cycles from `222.43 M` to `191.09 M` (**-31.35 M cycles**, **1.16x** over `Ideal`, **7.24x** over `S`), speeding up the 13 depthwise layers collectively by **2.87x** (`47.50 M` -> `16.53 M` cycles).
- **Target 2 (`Ideal-opt`, adds dual-schedule VME pointwise DMA tiling):** Drops full-model cycles from `191.09 M` to `80.38 M` (**-110.71 M cycles**, **2.38x** over `Ideal-dw-tile`, **2.77x** over `Ideal`), speeding up all 14 pointwise layers collectively by **5.82x** (`133.11 M` -> `22.87 M` cycles; **54.4x** over `S`).
- **Target 3 (`Ideal-opt-glue`, adds RVV + DMA-staged `QUANTIZE` & `MEAN`):** Drops full-model cycles from `80.38 M` to **`53.84 M`** (**-26.54 M cycles**, **1.49x** over `Ideal-opt`), cutting glue ops **14.9x** (`28.51 M` -> `1.92 M` cycles, **3.6%** of the model) so `conv/dw` now accounts for **96.4%** of total execution time!

## Full Progression on MobileNet v1 1.0 (AWS F2, 50 MHz)

| Config | AGFI | Cycles | Time (50 MHz) | vs. `S` | vs. `1+2` | vs. `Ideal` | Instructions | `memStall` | `extWait` | Verification |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `B` (Scalar SW) | `B` (`agfi-0778...`) | 28,143,368,394 | 562.87 s (9.4 m) | 0.05x | 0.02x | 0.01x | 4,997,011,752 | — | — | PASS (`0x24b584fd`) |
| `S` (Vectorized) | `B` (`agfi-0778...`) | 1,384,094,699 | 27.68 s | 1.00x | 0.42x | 0.16x | 161,353,541 | 91.7% | 1,104.70 M (79.8%) | PASS (`0x24b584fd`) |
| `2` (`vrequant` only) | `1+2` (`agfi-02aa...`) | 1,369,108,263 | 27.38 s | 1.01x | 0.43x | 0.16x | 158,994,525 | 91.8% | 1,098.28 M (80.2%) | PASS (`0x24b584fd`) |
| `1` (`vdot4a` only) | `1+2` (`agfi-02aa...`) | 591,809,092 | 11.84 s | 2.34x | 0.99x | 0.38x | 67,551,100 | — | — | PASS (`0x24b584fd`) |
| `1+2` | `1+2` (`agfi-02aa...`) | 583,648,979 | 11.67 s | 2.37x | 1.00x | 0.38x | 65,257,130 | 92.9% | 482.98 M (82.8%) | PASS (`0x24b584fd`) |
| `5` | `5` (`agfi-00e1...`) | 276,539,066 | 5.53 s | 5.01x | 2.11x | 0.80x | 37,788,849 | 87.5% | 213.45 M (77.2%) | PASS (`0x24b584fd`) |
| `Ideal` | `Ideal` (`agfi-09a5...`) | 222,431,851 | 4.45 s | 6.22x | 2.62x | 1.00x | 36,092,012 | 85.5% | 166.27 M (74.8%) | PASS (`0x24b584fd`) |
| **`Ideal-dw-tile`** | `Ideal` (`agfi-09a5...`) | **191,085,185** | **3.82 s** | **7.24x** | **3.05x** | **1.16x** | 36,733,732 | 82.0% | 129.96 M (68.0%) | PASS (`0x24b584fd`) |
| **`Ideal-opt`** | `Ideal` (`agfi-09a5...`) | 80,375,767 | 1.61 s | 17.22x | 7.26x | 2.77x | 37,204,778 | 58.6% | 17.96 M (22.3%) | PASS (`0x24b584fd`) |
| **`Ideal-opt-glue`** | `Ideal` (`agfi-09a5...`) | 53,836,803 | 1.08 s | 25.71x | 10.84x | 4.13x | 30,104,282 | 54.5% | 4.41 M (8.2%) | PASS (`0x24b584fd`) |
| **`Ideal-opt-conv0`** | `Ideal` (`agfi-09a5...`) | 47,098,524 | 0.94 s | 29.39x | 12.39x | 4.72x | 26,355,646 | 53.1% | 4.43 M (9.4%) | PASS (`0x24b584fd`) |
| `Ideal-opt-conv0-qmacc` (v3) | `qmacc` (`agfi-0613...`) | 43,164,435 | 0.86 s | 32.07x | 13.52x | 5.15x | 22,882,642 | 57.2% | 5.02 M (11.6%) | PASS (`0x24b584fd`) |
| **`Ideal-opt-conv0-qmacc-pw-blk22`** | `qmacc` (`agfi-0613...`) | **42,140,496** | **0.84 s** | **32.85x** | **13.85x** | **5.28x** | **20,459,790** | **59.4%** | **5.18 M (12.3%)** | PASS (`0x24b584fd`) |

Shell Vccint power read `4 W` avg / `4 W` max on both `Ideal-dw-tile` and `Ideal-opt`.

## Operator-Class Breakdown on MobileNet v1 1.0 (F2, 50 MHz)

| Config | Conv0 (`3x3` s2) | 13x Depthwise (`3x3`) | 14x Pointwise (`1x1`) | Glue Ops | Total Cycles |
| --- | ---: | ---: | ---: | ---: | ---: |
| `S` | 59.71 M (4.3%) | 51.18 M (3.7%) | 1,244.52 M (89.9%) | 28.69 M (2.1%) | 1,384.09 M |
| `Ideal` | 13.13 M (5.9%) | 47.50 M (21.4%) | 133.11 M (59.8%) | 28.69 M (12.9%) | 222.43 M |
| `Ideal-dw-tile` | 12.47 M (6.5%) | 16.53 M (8.7%) | 133.40 M (69.8%) | 28.69 M (15.0%) | 191.09 M |
| `Ideal-opt` | 12.47 M (15.5%) | 16.53 M (20.6%) | 22.87 M (28.5%) | 28.51 M (35.5%) | 80.38 M |
| `Ideal-opt-glue` | 12.47 M (23.2%) | 16.53 M (30.7%) | 22.92 M (42.6%) | 1.92 M (3.6%) | 53.84 M |
| `Ideal-opt-conv0` | 5.72 M (12.1%) | 16.53 M (35.1%) | 22.93 M (48.7%) | 1.92 M (4.1%) | 47.10 M |
| **`Ideal-opt-conv0-qmacc` (v3)** | **5.72 M (13.3%)** | **12.59 M (29.2%)** | **22.94 M (53.1%)** | **1.92 M (4.4%)** | **43.16 M** |

## 2x2-Blocked Pointwise Kernel (`vme_pw_blk22`, branch `exp-mobilenet-1.0-pw`)

`--//sw/opt/litert-micro:vme_pw_blk22` on top of qmacc v3, same bitstream (`agfi-0613694950e5a519c`), F2 run 2026-12-11 (ELF sha256 `7eb24a0b...`): **43.16 M -> 42.14 M cycles (0.86 s -> 0.84 s, -2.4%)**, bit-exact (`0x24b584fd`, 28 layers, 0 mismatches). Depthwise layers are cycle-identical to v3.

| Layer | Shape (`HxW`, `Cin->Cout`) | qmacc v3 | `pw_blk22` | Change |
| ---: | --- | ---: | ---: | ---: |
| 0 | `conv` 3x3 s2, `3->32` (unchanged code) | 5.720 M | 5.973 M | +4.4% |
| 2 | `112x112`, `32->64` | 2.774 M | 2.838 M | +2.3% |
| 4 | `56x56`, `64->128` | 1.529 M | 1.474 M | -3.6% |
| 6 | `56x56`, `128->128` | 2.184 M | 2.053 M | -6.0% |
| 8 | `28x28`, `128->256` | 1.026 M | 0.949 M | -7.4% |
| 10 | `28x28`, `256->256` | 1.620 M | 1.469 M | -9.3% |
| 12 | `14x14`, `256->512` | 0.885 M | 0.797 M | -9.9% |
| 14-22 (x5) | `14x14`, `512->512` | 1.492 M each | 1.325 M each | -11.2% |
| 24 | `7x7`, `512->1024` | 1.158 M | 1.154 M | -0.4% |
| 26 | `7x7`, `1024->1024` | 2.170 M | 2.160 M | -0.5% |
| 27 | `1x1`, `1024->1001` | 1.850 M | 1.857 M | +0.4% |
| **Pointwise total** | 14 layers | **22.65 M** | **21.38 M** | **-5.6%** |

Verilator (`conv_vme_layer_bench`, memcpy copies): L8 1.083 M -> 1.006 M (-7.1%), L12 0.920 M -> 0.831 M (-9.7%), identical outputs. Inner loop (`vme_pw_microbench`, cycles per K step): 67.8 -> 55.8.

## Selected Per-Layer Highlights (`Ideal` -> `Ideal-opt`)

| Layer | Type & Shape | `S` Cycles | `Ideal` Cycles | `Ideal-opt` Cycles | `Ideal-opt` vs `S` | `Ideal-opt` vs `Ideal` | `Ideal` `extWait` -> `Ideal-opt` `extWait` |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | `conv` `112x112`, `3->32` | 59.71 M | 13.13 M | 12.47 M | 4.79x | 1.05x | 463 K -> 146 K |
| 1 | `dw` `112x112`, `32` | 7.68 M | 7.09 M | 2.70 M | 2.85x | 2.63x | 5.50 M -> 99 K (-98.2%) |
| 2 | `conv` `112x112`, `32->64` | 65.83 M | 21.88 M | 2.77 M | 23.76x | 7.90x | 17.73 M -> 28 K (-99.8%) |
| 5 | `dw` `56x56`, `128` | 8.16 M | 7.54 M | 2.74 M | 2.98x | 2.76x | 5.90 M -> 106 K (-98.2%) |
| 6 | `conv` `56x56`, `128->128` | 112.00 M | 17.78 M | 2.18 M | 51.30x | 8.14x | 15.43 M -> 35 K (-99.8%) |
| 14 | `conv` `14x14`, `512->512` | 112.25 M | 8.72 M | 1.49 M | 75.58x | 5.87x | 7.61 M -> 121 K (-98.4%) |
| 26 | `conv` `7x7`, `1024->1024` | 129.36 M | 8.57 M | 2.17 M | 59.65x | 3.95x | 7.44 M -> 444 K (-94.0%) |
| 27 | `conv` `1x1`, `1024->1001` | 27.68 M | 1.80 M | 1.85 M | 14.97x | 0.97x | 1.55 M -> 780 K (-49.6%) |

## Artifacts & Logs

- **Session:** AWS `f2.6xlarge` (`i-0c32f69d022dd4e1b`, slot 0), 2026-12-11 `00:14Z`–`00:39Z` (auto-stopped).
- **S3 Raw Logs:** `s3://mlxlo-2026-ut-austin/work/mlxlo-team-5/f2_runs/mnet1_0_opt/`
- **Local Raw Logs:** `results_mnet10_opt/{Ideal-dw-tile,Ideal-opt}/mobilenet/report.txt`, `results_mnet10_opt/session.log`
- **Kernel Commits (`exp-mobilenet-1.0-dma` on `yingwei`):** `90726308`, `453a47de`
