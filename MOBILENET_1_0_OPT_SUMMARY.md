# MobileNet v1 1.0 (224x224, INT8) Software DMA/DTCM Optimization Summary

Software-only kernel and tile-planner optimizations on branch `exp-mobilenet-1.0-dma` (kernel commit `90726308`, zero RTL/HDL changes) targeting the **74.8%** DDR4 `extWait` bottleneck (`166.3M / 222.4M` cycles) on the existing `Ideal` AWS F2 AGFI (`agfi-09a5945e77f6e5f79`: 1 MiB DTCM, `DOT4_ON`, `REQUANT_ON`, `ZVT_ON`, DMA engine).

All new behavior is gated behind compile-time flags (`--//sw/opt/litert-micro:tile_budget_kb` and `--//sw/opt/litert-micro:vme_tiling`), leaving baseline, 32 KiB DTCM, and MobileNet v1 0.25 builds unchanged.

## 1. Kernel & Planner Changes

### Target 1 — Highmem DTCM Tile Budget for Depthwise DMA Row Tiling

- **Problem:** `CORALNPU_TILE_BUDGET_BYTES` defaulted to 24 KiB (`24 * 1024`), sized for 32 KiB DTCM. On MobileNet v1 1.0, every depthwise layer's single-row int32 accumulator scratch (`out_w * out_d * 4 = 14–28 KiB`) plus double-buffered input/output rows exceeded 24 KiB, forcing all 13 depthwise layers to fall back to untiled DDR4 execution (`47.5M` cycles, 21.4% of `Ideal`, `37.5M` `extWait`).
- **Change (`sw/opt/litert-micro/BUILD`):** Added `int_flag(name = "tile_budget_kb", build_setting_default = 24)` with `config_setting` values for `256`, `384`, `512`, `640`, and `768` KiB propagated via public `defines` on `//sw/opt/litert-micro:conv_tile_plan` (empty `defines` at the default `24` so existing builds are untouched).
- **Result at `tile_budget_kb=512`:** All **13/13** MobileNet v1 1.0 depthwise layers (`L1` through `L25`) and `Conv0` (`L0`) fit **double-buffered** inside the 512 KiB DTCM `TileArena`, keeping input rows, filter/bias/quantization parameters, int32 accumulators, and output rows in zero-wait-state DTCM while overlapping 16-byte-aligned DMA transfers with RVV compute.
- **Unit test (`sw/opt/litert-micro/test/conv_row_plan_test.cc`):** Added `MobileNetV1_1_0_AllDepthwiseLayersDoubleBufferInHighmem`, verifying that none of the 13 depthwise layers fit at 24 KiB and all 13 fit double-buffered at both 256 KiB and 512 KiB.

### Target 2 — DMA-Staged / Double-Buffered DTCM Tiling for VME Pointwise (`1x1`) Conv

- **Problem:** Layers dispatched to the VME matrix engine (`14/14` pointwise convs on MobileNet v1 1.0, `133.1M` cycles, 59.8% of `Ideal`, `115.3M` `extWait`) skipped DMA tiling completely. The untiled `ConvPerChannelVme` looped over 16-pixel tiles on the outside and all output-channel blocks on the inside, re-reading `3.92 MiB` of packed weights as **`36.44 MiB`** of DDR4 reads (up to 784x on Layer 2), issuing **`1.83M` byte-strided `vsse8` writes** to DDR4 for `a_block`, and writing/reading `22.9 MiB` of int32 `accs` to/from DDR4.
- **Change (`sw/opt/litert-micro/vme_tile_plan.h`, `conv_vme.h`, `conv_vme.cc`, `BUILD`):**
  - Added `--//sw/opt/litert-micro:vme_tiling` (`bool_flag`, default `False`) enabling `CORALNPU_VME_TILING=1` on `//sw/opt/litert-micro:conv_vme` (using `DmaCopyChain` when combined with `--//sw/opt/litert-micro:tiling_dma`, or `MemcpyCopyChain` on `npusim`).
  - Shares the **single** `TileArena()` from `row_tiled_core.h` (`512 KiB` total across conv, depthwise, and VME; zero arena duplication).
  - Implements a two-regime `constexpr` planner (`PlanVmePointwise`) for `1x1` stride-1 zero-padding convolutions (non-`1x1` or unplannable shapes fall back cleanly to untiled `ConvPerChannelVme`):
    - **Regime A — Weight-Stationary Double-Buffered Pixel Tiling (`kPixelTiled`, `num_chunks = 1`):** Selected when `packed_filter <= input` (Layers `2, 4, 6, 8, 10`: `2–64 KiB` weights). Loads all packed weights and per-channel parameters into DTCM once, then streams double-buffered pixel tiles (`32–64` pixels) of `in[2]` and `out[2]` via 16-byte DMA beats overlapped with DTCM `ScatterColumn` + VME `GemmGroup` + `PostprocessAcc`.
    - **Regime B — Input-Stationary Double-Buffered 64-Channel Weight Streaming (`kInputStationary`):** Selected when `packed_filter > input` and all input pixels + pre-transposed 16-pixel `a_blocks` fit in DTCM (Layers `12, 14–22, 24, 26, 27`: `1–100 KiB` inputs, `128–1,024 KiB` weights). Fetches all input activations once into DTCM, overlaps Chunk 0 weight DMA with pre-transposing `in_buf -> a_blocks` once per layer, then streams double-buffered 64-channel (`4` VME accumulator tiles) weight/param chunks and strided/contiguous output writebacks overlapped with VME compute.
  - Across all 14 pointwise layers, external DDR4 traffic drops from **~83 MiB** (including `36.44 MiB` repeated weight reads and `1.83M` 1-byte strided `vsse8` stores) to **8.69 MiB** (every input, weight, and output byte moved **1x** via 16-byte DMA beats), with **0** CPU/VME DDR4 accesses in the compute inner loops.
- **Unit tests (`vme_tile_plan_test.cc`, `conv_vme_tiled_test.cc`, `conv_vme_tiled_test.py`):** Verified layout alignment/disjointness, all 14 MobileNet v1 1.0 pointwise plans at 512 KiB, small-budget multi-chunk fallback, and byte-exact outputs with 0 guard-band violations under both `Start`-time and `Wait`-time copy backends on `npusim`.

## 2. DTCM & Memory Budget Accounting (1 MiB DTCM, `tile_budget_kb=512`)

Verified via `readelf -S` and `nm --radix=d -S` on the pinned x86_64 Linux F2 ELFs (`//fpga:f2_mobilenet_1_0.elf`):

| Region | Section | `Ideal-dw-tile` | `Ideal-opt` | Capacity / Notes |
| --- | --- | ---: | ---: | --- |
| ITCM (`0x0000_0000`) | `.text` + `.crt` + `.rodata` | 244,000 B (238.3 KiB) | 255,056 B (249.1 KiB) | 1,024 KiB ITCM (`+10.8 KiB` for VME tiler) |
| DTCM (`0x0010_0000`) | `.data` | 1,408 B (1.4 KiB) | 1,408 B (1.4 KiB) | `f2_mnet` (`1,288 B`) + runtime state |
| DTCM (`0x0010_0580`) | `.bss` (`TileArena` + misc) | 525,080 B (512.8 KiB) | 525,080 B (512.8 KiB) | **Single shared** `TileArena::arena` (`524,288 B` at `0x0010_0760`) + `792 B` misc |
| DTCM (`0x0018_08a0`) | `.stack` (free headroom) | 522,080 B (509.8 KiB) | 522,080 B (509.8 KiB) | `31.9x` the 16 KiB `stack_size_bytes` minimum |
| SRAM (`0x2000_0000`) | `.extbss` (`saved_output`) | 1,048,576 B (1.0 MiB) | 1,048,576 B (1.0 MiB) | 4 MiB SRAM (Pass 2 verification buffer only) |
| DDR4 (`0x8000_0000`) | `.ddr_data` + `.ddr_bss` + `.heap` | 36.4 MiB | 36.4 MiB | 2 GiB DDR4 window (4.39 MiB model + 16 MiB arena + 16 MiB heap) |

### Per-Layer DTCM Peak Footprints at `budget = 512 KiB`

- **Depthwise layers (`L1`–`L25`):** All 13 layers fit double-buffered (`<= 490 KiB` peak, e.g., `L5` `56x56x128` uses 8 rows/tile double-buffered; `L13`–`L21` `14x14x512` use 7 rows/tile double-buffered; `L25` `7x7x1024` fits all 7 rows in `443 KiB`).
- **VME pointwise layers (`L2`–`L27`):**
  - `L2`–`L10` (`kPixelTiled`, 1 chunk weight-stationary, double-buffered): `27–120 KiB` peak.
  - `L12`–`L27` (`kInputStationary`, 64-ch double-buffered weight streaming): `138–306 KiB` peak (`L14`–`L22` `512->512` = `306 KiB`; `L26` `1024->1024` = `263 KiB`; `L27` `1024->1001` = `152 KiB`).

## 3. Local `npusim` Verification Results

All unit tests, kernel tests, default-flag regression tests (11/11 targets), and full end-to-end MobileNet v1 1.0 runs passed on `npusim` (functional MPACT ISS with `MemcpyCopyChain` backend for tiling; software `memcpy` instructions add to `npusim` instruction counts but are offloaded to hardware DMA on F2):

| Test / Config | Build Flags (`--//sw/opt/litert-micro:` ...) | `npusim` Instructions | Checksum | Layers / Bytes Checked | `+1` Ties / Other | Status |
| --- | --- | ---: | --- | --- | --- | --- |
| `Ideal` (baseline ref) | `rvv_conv`, `dot4`, `fused_requant`, `conv_tiling`, `conv_engine_select` | 36,040,605 | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |
| **`Ideal-dw-tile`** (Target 1) | `+ tile_budget_kb=512` | 38,279,714 | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |
| **`Ideal-opt`** (Target 1 + 2) | `+ tile_budget_kb=512`, `vme_tiling` | 41,199,769 | `0x24b584fd` | 28 / 5,043,689 | 0 / 0 | PASS |

Additional kernel & regression tests verified on host / `npusim`:

- `//sw/opt/litert-micro/test:conv_row_plan_test` (11/11 passed, including all 13 MobileNet 1.0 depthwise shapes)
- `//sw/opt/litert-micro/test:vme_tile_plan_test` (4/4 passed, including all 14 MobileNet 1.0 pointwise shapes)
- `//sw/opt/litert-micro/test:conv_vme_tiled_sim_test_npusim` & `_wait_npusim` (48 cases, `input_stat=28`, `pixel_tiled=8`, `double=30`, `single=6`, `multi_chunk=33`, `mismatches=0`, `guard=0`, both `Start` and `Wait` copy timings)
- `//sw/opt/litert-micro/test:conv_vme_sim_test_npusim` (passed both default-off and with `vme_tiling` + `tile_budget_kb=512`)
- `//sw/opt/litert-micro/test:depthwise_row_tiled_sim_test_npusim` & `_wait_npusim` (passed both default and at `tile_budget_kb=512`)
- Default-flag regression suite (11/11 targets: `conv_sim_test`, `conv_tiled_sim_test`, `conv_row_tiled_sim_test`, `depthwise_row_tiled_sim_test{,_wait}`, `conv_vme_sim_test`, `conv_vme_tiled_sim_test{,_wait}`, `conv_tile_plan_test`, `conv_row_plan_test`, `vme_tile_plan_test`)

## 4. Pinned x86_64 Linux F2 Run Bundles

Built on Ubuntu 24.04 x86_64 (`ecen-a55037`) with `--//sw/utils:read_perf_counters` and `--//sw/opt/litert-micro:tiling_dma` (hardware DMA engine, `dma_start` / `dma_wait_done` linked, `f2_loader` linked against Ubuntu 24.04 glibc). Stored in `./mnet10-opt-bundles/` (untracked, not committed):

| Bundle | Path | Size | SHA-256 |
| --- | --- | ---: | --- |
| `Ideal-dw-tile` | `./mnet10-opt-bundles/f2_run_mnet10-Ideal-dw-tile.tar.gz` | 35 MB | `bd73af2f6bb1a7ef2e67bf0db85c21aa36e2dc8159d4195ed194b163ad00fcbe` |
| `Ideal-opt` | `./mnet10-opt-bundles/f2_run_mnet10-Ideal-opt.tar.gz` | 35 MB | `8c824ec82e62efd5a9c7f6cb6100e370a046d0064b3ad4815af3eb97c0b2dafc` |

## 5. Copy-Paste Commands to Pull to Mac and Run on AWS `f2.6xlarge`

### Step 1 — Pull bundles from LRC (`ecen-a55037`) to your Mac

```bash
mkdir -p ~/mnet10-opt-bundles
scp ou528@ecen-a55037.ece.utexas.edu:~/coralnpu-mnet10/mnet10-opt-bundles/f2_run_mnet10-Ideal-dw-tile.tar.gz \
    ou528@ecen-a55037.ece.utexas.edu:~/coralnpu-mnet10/mnet10-opt-bundles/f2_run_mnet10-Ideal-opt.tar.gz \
    ou528@ecen-a55037.ece.utexas.edu:~/coralnpu-mnet10/mnet10-opt-bundles/sha256.txt \
    ~/mnet10-opt-bundles/
(cd ~/mnet10-opt-bundles && shasum -a 256 -c sha256.txt)
```

### Step 2 — Upload bundles from your Mac to `f2.6xlarge`

Set `F2_KEY` and `F2_DNS` (from `fpga/f2/scripts/aws_instance.sh start` / `status`):

```bash
export F2_KEY=/path/to/mlxlo-team-5.pem
export F2_DNS=<public-ipv4-dns>

ssh -i "$F2_KEY" ubuntu@"$F2_DNS" 'mkdir -p ~/mnet10-opt-bundles ~/results_mnet10_opt'
scp -i "$F2_KEY" \
    ~/mnet10-opt-bundles/f2_run_mnet10-Ideal-dw-tile.tar.gz \
    ~/mnet10-opt-bundles/f2_run_mnet10-Ideal-opt.tar.gz \
    ~/mnet10-opt-bundles/sha256.txt \
    ubuntu@"$F2_DNS":~/mnet10-opt-bundles/
```

### Step 3 — Load `agfi-09a5945e77f6e5f79` and run both bundles on `f2.6xlarge`

```bash
ssh -i "$F2_KEY" ubuntu@"$F2_DNS" bash -euo pipefail <<'EOF'
AGFI=agfi-09a5945e77f6e5f79
SLOT=0
BUNDLES=~/mnet10-opt-bundles
OUT=~/results_mnet10_opt

(cd "$BUNDLES" && sha256sum -c sha256.txt)

echo "=== Loading $AGFI on slot $SLOT ==="
sudo fpga-load-local-image -S "$SLOT" -I "$AGFI"
sudo fpga-describe-local-image -S "$SLOT" -H | tee "$OUT/loaded.txt"
grep -q "$AGFI" "$OUT/loaded.txt"

run_bundle() {
  local name="$1"
  local tarball="$BUNDLES/f2_run_mnet10-${name}.tar.gz"
  local dir="$OUT/$name"
  local work="$dir/bundle"
  rm -rf "$work"
  mkdir -p "$work" "$dir/mobilenet"
  tar -xzf "$tarball" -C "$work"
  local loader="$work/run_f2_mobilenet_1_0.runfiles/_main/sw/utils/f2_loader/f2_loader"
  local elf="$work/run_f2_mobilenet_1_0.runfiles/_main/fpga/f2_mobilenet_1_0.elf"

  echo "=== [$name] Smoke test ==="
  sudo "$loader" --slot="$SLOT" --load_elf="$work/f2_smoke_test.elf" \
    --verify --start_core --poll_halt=10 --console 2>&1 | tee "$dir/smoke.log"
  grep -qx 'CONSOLE: PASS' "$dir/smoke.log"

  echo "=== [$name] MobileNet v1 1.0 ==="
  sudo fpga-describe-local-image -S "$SLOT" -C > "$dir/power_idle.txt" 2>&1 || true
  sudo "$work/run_f2_mobilenet_1_0" --slot="$SLOT" --out_dir="$dir/mobilenet" \
    --loader="$loader" --elf="$elf"
  sudo fpga-describe-local-image -S "$SLOT" -M > "$dir/power_mobilenet.txt" 2>&1 || true
  sudo chown -R "$(id -u):$(id -g)" "$dir"
  echo "=== [$name] Summary ==="
  head -n 6 "$dir/mobilenet/report.txt"
  grep -A3 'Power consumption' "$dir/power_mobilenet.txt" || true
}

run_bundle Ideal-dw-tile
run_bundle Ideal-opt
EOF
```

### Step 4 — Pull results back to your Mac (and stop the instance!)

```bash
scp -r -i "$F2_KEY" ubuntu@"$F2_DNS":~/results_mnet10_opt ./results_mnet10_opt
# Stop the F2 instance as soon as the run finishes:
fpga/f2/scripts/aws_instance.sh stop
```
