// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "sw/opt/litert-micro/conv_vme.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>

#include "sw/opt/litert-micro/accumulator_util.h"
#include "sw/opt/litert-micro/vme_util.h"
#ifdef CORALNPU_VME_TILING
#include "sw/opt/litert-micro/dma_tile.h"
#include "sw/opt/litert-micro/row_tiled_core.h"
#include "sw/opt/litert-micro/vme_tile_plan.h"
#endif  // CORALNPU_VME_TILING
#include "tensorflow/lite/kernels/internal/common.h"

namespace coralnpu_v2::opt::litert_micro::vme {
namespace {

constexpr size_t Align16(size_t bytes) { return (bytes + 15) & ~size_t{15}; }
constexpr int RoundUp(int x, int m) { return (x + m - 1) / m * m; }

int FilterK(const tflite::RuntimeShape &filter_shape) {
  return filter_shape.Dims(1) * filter_shape.Dims(2) * filter_shape.Dims(3);
}

// Writes `count` bytes from src into column `m` of the K-major A block, one byte
// per 16-byte row, starting at row k.
inline void ScatterColumn(int8_t *a_block, int k, int m, const int8_t *src, int count) {
  int8_t *dst = a_block + k * kTileDim + m;
  while (count > 0) {
    const size_t vl = __riscv_vsetvl_e8m8(count);
    __riscv_vsse8_v_i8m8(dst, kTileDim, __riscv_vle8_v_i8m8(src, vl), vl);
    src += vl;
    dst += vl * kTileDim;
    count -= vl;
  }
}

inline void FillColumn(int8_t *a_block, int k, int m, int8_t value, int count) {
  int8_t *dst = a_block + k * kTileDim + m;
  while (count > 0) {
    const size_t vl = __riscv_vsetvl_e8m8(count);
    __riscv_vsse8_v_i8m8(dst, kTileDim, __riscv_vmv_v_x_i8m8(value, vl), vl);
    dst += vl * kTileDim;
    count -= vl;
  }
}

// Accumulates one group of NT output-channel blocks for the 16 pixels in
// a_block and stores the first `rows` tile rows into accs (row stride
// accs_stride int32s).
template <int NT>
void GemmGroup(const int8_t *a_block, const int8_t *b_group, int k_padded, int rows, int32_t *accs,
               int accs_stride) {
  ConfigureTileMoves();
  ZeroAccTiles<NT>();
  ConfigureInt8Matmul();
  const int b_tile_stride = k_padded * kTileDim;
  for (int k = 0; k < k_padded; k += kTileK) {
    MatmulStep<NT>(a_block + k * kTileDim, b_group + k * kTileDim, b_tile_stride);
  }
  ConfigureTileMoves();
  for (int m = 0; m < rows; ++m) {
    int32_t *row = accs + m * accs_stride;
    StoreAccRow<0>(m, row);
    if constexpr (NT > 1)
      StoreAccRow<1>(m, row + kTileDim);
    if constexpr (NT > 2)
      StoreAccRow<2>(m, row + 2 * kTileDim);
    if constexpr (NT > 3)
      StoreAccRow<3>(m, row + 3 * kTileDim);
  }
}

#ifdef CORALNPU_VME_TILING
#ifdef CORALNPU_VME_PW_BLK22
// 2x2-blocked pointwise kernel (--//sw/opt/litert-micro:vme_pw_blk22).
//
// The matrix unit reads the 4 K rows of an 8-bit operand from vs, vs+2, vs+4,
// vs+6 (vs a multiple of 8), and every vector load costs ~2 cycles plus 1 per
// 16 bytes. So A blocks are stored with each 16-byte K row padded to 32 bytes:
// one whole-register vl8re8 (128 B) puts a K step's 4 rows in the right
// registers. B stays compact (packed weights, 4 x 16 B loads per tile). Two
// pixel tiles (A in v0.., v8..) share each B tile (v16.., v24..), so 4 matmuls
// cost 2 wide A loads + 8 narrow B loads instead of 20 narrow loads.
inline constexpr int kARowBytes = 32;
inline constexpr int kAccPixels = 2 * kTileDim;
#else
inline constexpr int kARowBytes = kTileDim;
inline constexpr int kAccPixels = kTileDim;
#endif  // CORALNPU_VME_PW_BLK22

#ifdef CORALNPU_VME_PW_BLK22
// Writes `count` bytes from src into column `m` of a padded K-major A block
// (row k at a_block + k * kARowBytes).
inline void ScatterColumnPadded(int8_t *a_block, int m, const int8_t *src, int count) {
  int8_t *dst = a_block + m;
  while (count > 0) {
    const size_t vl = __riscv_vsetvl_e8m8(count);
    __riscv_vsse8_v_i8m8(dst, kARowBytes, __riscv_vle8_v_i8m8(src, vl), vl);
    src += vl;
    dst += vl * kARowBytes;
    count -= vl;
  }
}

constexpr uint32_t MmWord(uint32_t slot, uint32_t areg, uint32_t breg) {
  return ZvtWord(0x3C, areg, breg, 0, (AccTile(static_cast<int>(slot)) << 1) | 1, 0x77);
}

#define PW_LD_B(R0, R1, R2, R3, PTR) \
  "vle8.v " R0 ", (" PTR ")\n"      \
  "addi   t1, " PTR ", 16\n"        \
  "vle8.v " R1 ", (t1)\n"           \
  "addi   t1, " PTR ", 32\n"        \
  "vle8.v " R2 ", (t1)\n"           \
  "addi   t1, " PTR ", 48\n"        \
  "vle8.v " R3 ", (t1)\n"
#define PW_LD_B16(PTR) PW_LD_B("v16", "v18", "v20", "v22", PTR)
#define PW_LD_B24(PTR) PW_LD_B("v24", "v26", "v28", "v30", PTR)
#define PW_CLOBBERS                                                                             \
  "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", \
      "v14", "v15", "v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", "memory"

// Stores accumulator slot SLOT rows [0, rows) to dst (row stride `stride` int32s).
template <int SLOT>
inline void StoreSlot(int rows, int32_t *dst, int stride) {
  for (int m = 0; m < rows; ++m)
    StoreAccRow<SLOT>(m, dst + m * stride);
}

// Two padded pixel tiles (a0, a1) x NB (1 or 2) compact 16-channel B blocks.
// Slots: 0 = a0 x b0, 1 = a1 x b0, 2 = a0 x b1, 3 = a1 x b1.
template <int NB>
void GemmPairPadA(const int8_t *a0, const int8_t *a1, const int8_t *b, int b_tile_stride,
                  int k_padded) {
  static_assert(NB == 1 || NB == 2);
  ConfigureTileMoves();
  ZeroAccTiles<2 * NB>();
  ConfigureInt8Matmul();
  for (int k = 0; k < k_padded; k += kTileK) {
    const int8_t *pa0 = a0 + k * kARowBytes;
    const int8_t *pa1 = a1 + k * kARowBytes;
    const int8_t *pb  = b + k * kTileDim;
    if constexpr (NB == 2) {
      asm volatile("vl8re8.v v0, (%0)\n"
                   "vl8re8.v v8, (%1)\n" PW_LD_B16("%2") ".word %4\n.word %5\n" PW_LD_B24("%3")
                   ".word %6\n.word %7\n"
                   :
                   : "r"(pa0), "r"(pa1), "r"(pb), "r"(pb + b_tile_stride), "i"(MmWord(0, 0, 16)),
                     "i"(MmWord(1, 8, 16)), "i"(MmWord(2, 0, 24)), "i"(MmWord(3, 8, 24))
                   : PW_CLOBBERS);
    } else {
      asm volatile("vl8re8.v v0, (%0)\n"
                   "vl8re8.v v8, (%1)\n" PW_LD_B16("%2") ".word %3\n.word %4\n"
                   :
                   : "r"(pa0), "r"(pa1), "r"(pb), "i"(MmWord(0, 0, 16)), "i"(MmWord(1, 8, 16))
                   : PW_CLOBBERS);
    }
  }
}

// One padded pixel tile (A in v8..) x NT (1..4) compact B blocks; B alternates
// v16.. / v24.. so the next block's loads are issued before the current matmul.
template <int NT>
void GemmSinglePadA(const int8_t *a0, const int8_t *b, int b_tile_stride, int k_padded) {
  static_assert(NT >= 1 && NT <= kMaxAccTiles);
  ConfigureTileMoves();
  ZeroAccTiles<NT>();
  ConfigureInt8Matmul();
  for (int k = 0; k < k_padded; k += kTileK) {
    const int8_t *pa = a0 + k * kARowBytes;
    const int8_t *pb = b + k * kTileDim;
    asm volatile("vl8re8.v v8, (%0)\n" PW_LD_B16("%1")
                 :
                 : "r"(pa), "r"(pb)
                 : PW_CLOBBERS);
    if constexpr (NT == 1) {
      asm volatile(".word %0\n" : : "i"(MmWord(0, 8, 16)) : "memory");
    } else {
      asm volatile(PW_LD_B24("%0") ".word %1\n"
                   :
                   : "r"(pb + b_tile_stride), "i"(MmWord(0, 8, 16))
                   : PW_CLOBBERS);
      if constexpr (NT == 2) {
        asm volatile(".word %0\n" : : "i"(MmWord(1, 8, 24)) : "memory");
      } else {
        asm volatile(PW_LD_B16("%0") ".word %1\n"
                     :
                     : "r"(pb + 2 * b_tile_stride), "i"(MmWord(1, 8, 24))
                     : PW_CLOBBERS);
        if constexpr (NT == 3) {
          asm volatile(".word %0\n" : : "i"(MmWord(2, 8, 16)) : "memory");
        } else {
          asm volatile(PW_LD_B24("%0") ".word %1\n.word %2\n"
                       :
                       : "r"(pb + 3 * b_tile_stride), "i"(MmWord(2, 8, 16)),
                         "i"(MmWord(3, 8, 24))
                       : PW_CLOBBERS);
        }
      }
    }
  }
}

#undef PW_CLOBBERS
#undef PW_LD_B24
#undef PW_LD_B16
#undef PW_LD_B

// Compacts accs rows from cn_padded to cn int32s wide (in place) and requantizes
// `rows` x cn into out_dst.
void FinishTile(const tflite::ConvParams &params, int32_t *accs, const int32_t *bias_chunk,
                const uint8_t *shift_left_chunk, const int32_t *mult_chunk,
                const uint8_t *shift_right_chunk, int cn, int rows, int8_t *out_dst) {
  const int cn_padded = RoundUp(cn, kTileDim);
  if (cn_padded != cn) {
    for (int m = 1; m < rows; ++m) {
      const int32_t *src = accs + m * cn_padded;
      int32_t *dst       = accs + m * cn;
      for (int c = 0; c < cn;) {
        const size_t vl = __riscv_vsetvl_e32m8(cn - c);
        __riscv_vse32_v_i32m8(dst + c, __riscv_vle32_v_i32m8(src + c, vl), vl);
        c += vl;
      }
    }
  }
  PostprocessAcc(accs, bias_chunk, shift_left_chunk, mult_chunk, shift_right_chunk,
                 params.output_offset, params.quantized_activation_min,
                 params.quantized_activation_max, out_dst, rows, cn);
}

// Computes output channels [0, cn) for up to two padded 16-pixel A blocks: a0
// (rows0 active pixels) and, when a1 is non-null, a1 (rows1 active pixels).
// accs holds kAccPixels x cn_padded int32s; outputs are rows x cn row-major.
void ComputeVmeSubtilePair(const tflite::ConvParams &params, const int8_t *a0, const int8_t *a1,
                           const int8_t *b_chunk, const int32_t *bias_chunk,
                           const uint8_t *shift_left_chunk, const int32_t *mult_chunk,
                           const uint8_t *shift_right_chunk, int k_padded, int cn, int rows0,
                           int rows1, int32_t *accs, int8_t *out0, int8_t *out1) {
  const int cn_padded     = RoundUp(cn, kTileDim);
  const int cn_blocks     = cn_padded / kTileDim;
  const int b_tile_stride = k_padded * kTileDim;
  int32_t *const accs0    = accs;
  int32_t *const accs1    = accs + kTileDim * cn_padded;
  if (a1 != nullptr) {
    for (int blk = 0; blk < cn_blocks; blk += 2) {
      const int8_t *b_group = b_chunk + static_cast<size_t>(blk) * b_tile_stride;
      int32_t *c0           = accs0 + blk * kTileDim;
      int32_t *c1           = accs1 + blk * kTileDim;
      if (cn_blocks - blk >= 2) {
        GemmPairPadA<2>(a0, a1, b_group, b_tile_stride, k_padded);
        ConfigureTileMoves();
        StoreSlot<0>(rows0, c0, cn_padded);
        StoreSlot<1>(rows1, c1, cn_padded);
        StoreSlot<2>(rows0, c0 + kTileDim, cn_padded);
        StoreSlot<3>(rows1, c1 + kTileDim, cn_padded);
      } else {
        GemmPairPadA<1>(a0, a1, b_group, b_tile_stride, k_padded);
        ConfigureTileMoves();
        StoreSlot<0>(rows0, c0, cn_padded);
        StoreSlot<1>(rows1, c1, cn_padded);
      }
    }
  } else {
    for (int blk = 0; blk < cn_blocks; blk += kMaxAccTiles) {
      const int8_t *b_group = b_chunk + static_cast<size_t>(blk) * b_tile_stride;
      int32_t *c0           = accs0 + blk * kTileDim;
      const int nt          = cn_blocks - blk < kMaxAccTiles ? cn_blocks - blk : kMaxAccTiles;
      switch (nt) {
        case 1:
          GemmSinglePadA<1>(a0, b_group, b_tile_stride, k_padded);
          break;
        case 2:
          GemmSinglePadA<2>(a0, b_group, b_tile_stride, k_padded);
          break;
        case 3:
          GemmSinglePadA<3>(a0, b_group, b_tile_stride, k_padded);
          break;
        default:
          GemmSinglePadA<4>(a0, b_group, b_tile_stride, k_padded);
          break;
      }
      ConfigureTileMoves();
      StoreSlot<0>(rows0, c0, cn_padded);
      if (nt > 1)
        StoreSlot<1>(rows0, c0 + kTileDim, cn_padded);
      if (nt > 2)
        StoreSlot<2>(rows0, c0 + 2 * kTileDim, cn_padded);
      if (nt > 3)
        StoreSlot<3>(rows0, c0 + 3 * kTileDim, cn_padded);
    }
  }
  FinishTile(params, accs0, bias_chunk, shift_left_chunk, mult_chunk, shift_right_chunk, cn, rows0,
             out0);
  if (a1 != nullptr) {
    FinishTile(params, accs1, bias_chunk, shift_left_chunk, mult_chunk, shift_right_chunk, cn,
               rows1, out1);
  }
}
#endif  // CORALNPU_VME_PW_BLK22

// Computes one output-channel chunk [0, cn) for a 16-pixel A block (first
// `rows` columns active), writing requantized int8 outputs into `out_dst`
// (`rows` x `cn`, row-major). All buffers live in DTCM.
void ComputeVmeSubtile(const tflite::ConvParams &params, const int8_t *a_block,
                       const int8_t *b_chunk, const int32_t *bias_chunk,
                       const uint8_t *shift_left_chunk, const int32_t *mult_chunk,
                       const uint8_t *shift_right_chunk, int k_padded, int cn, int rows,
                       int32_t *accs, int8_t *out_dst) {
  const int cn_padded = RoundUp(cn, kTileDim);
  const int cn_blocks = cn_padded / kTileDim;
  for (int blk = 0; blk < cn_blocks; blk += kMaxAccTiles) {
    const int8_t *b_group = b_chunk + static_cast<size_t>(blk) * k_padded * kTileDim;
    int32_t *accs_group   = accs + blk * kTileDim;
    switch (cn_blocks - blk < kMaxAccTiles ? cn_blocks - blk : kMaxAccTiles) {
      case 1:
        GemmGroup<1>(a_block, b_group, k_padded, rows, accs_group, cn_padded);
        break;
      case 2:
        GemmGroup<2>(a_block, b_group, k_padded, rows, accs_group, cn_padded);
        break;
      case 3:
        GemmGroup<3>(a_block, b_group, k_padded, rows, accs_group, cn_padded);
        break;
      default:
        GemmGroup<4>(a_block, b_group, k_padded, rows, accs_group, cn_padded);
        break;
    }
  }
  if (cn_padded != cn) {
    for (int m = 1; m < rows; ++m) {
      const int32_t *src = accs + m * cn_padded;
      int32_t *dst       = accs + m * cn;
      for (int c = 0; c < cn;) {
        const size_t vl = __riscv_vsetvl_e32m8(cn - c);
        __riscv_vse32_v_i32m8(dst + c, __riscv_vle32_v_i32m8(src + c, vl), vl);
        c += vl;
      }
    }
  }
  PostprocessAcc(accs, bias_chunk, shift_left_chunk, mult_chunk, shift_right_chunk,
                 params.output_offset, params.quantized_activation_min,
                 params.quantized_activation_max, out_dst, rows, cn);
}

bool AddChunkWeights(CopyChain &c, const ConvVmeWeights &weights, const int32_t *output_multiplier,
                     int n0, int cn, int8_t *b_dst, int32_t *bias_dst, int32_t *mult_dst,
                     uint8_t *sl_dst, uint8_t *sr_dst) {
  const int cn_blocks = RoundUp(cn, kTileDim) / kTileDim;
  const uint32_t b_bytes =
      static_cast<uint32_t>(cn_blocks) * static_cast<uint32_t>(weights.k_padded) * kTileDim;
  // ConvVmePrepare allocates bias/shift_left/shift_right rounded up to 16 bytes
  // and n0 is a multiple of 16, so RoundUp16 stays in-bounds and uses 16B beats.
  const uint32_t bias_bytes  = RoundUp16(static_cast<uint32_t>(cn) * sizeof(int32_t));
  const uint32_t shift_bytes = RoundUp16(static_cast<uint32_t>(cn));
  // output_multiplier is caller-owned; copy its exact byte length.
  const uint32_t mult_bytes = static_cast<uint32_t>(cn) * sizeof(int32_t);
  bool ok                   = true;
  ok &= c.Add(
      weights.packed_filter + static_cast<size_t>(n0 / kTileDim) * weights.k_padded * kTileDim,
      b_dst, b_bytes);
  ok &= c.Add(weights.bias + n0, bias_dst, bias_bytes);
  ok &= c.Add(output_multiplier + n0, mult_dst, mult_bytes);
  ok &= c.Add(weights.shift_left + n0, sl_dst, shift_bytes);
  ok &= c.Add(weights.shift_right + n0, sr_dst, shift_bytes);
  return ok;
}

bool AddOutputSlice(CopyChain &c, const int8_t *out_src, int8_t *output_data, int output_depth,
                    int p0, int np, int n0, int cn) {
  int8_t *dst = output_data + static_cast<size_t>(p0) * output_depth + n0;
  if (cn == output_depth || np == 1) {
    return c.Add(out_src, dst, static_cast<uint32_t>(np) * static_cast<uint32_t>(cn));
  }
  return c.AddStrided(out_src, static_cast<uint32_t>(cn), dst, static_cast<uint32_t>(output_depth),
                      static_cast<uint32_t>(cn), np);
}

bool RunVmeInputStationary(const VmeTilePlan &plan, const tflite::ConvParams &params,
                           const ConvVmeWeights &weights, const int32_t *output_multiplier,
                           int pixels, int input_depth, const int8_t *input_data,
                           int8_t *output_data) {
  const int output_depth = weights.n;
  const int chunk        = plan.channel_chunk;
  const int buffers      = plan.double_buffer ? 2 : 1;
  const int num_ptiles   = (pixels + kTileDim - 1) / kTileDim;
  const VmeInputStatLayout l = VmeInputStatLayoutFor(pixels, input_depth, chunk, buffers,
                                                     plan.num_chunks > 1, kARowBytes, kAccPixels);
  const size_t a_tile_bytes = static_cast<size_t>(weights.k_padded) * kARowBytes;

  uint8_t *const base = TileArena();
  CopyChain c;
  c.Init(base + l.chain, l.chain_capacity);
  DrainOnExit drain(c);

  int8_t *const in_buf       = reinterpret_cast<int8_t *>(base + l.in_buf);
  int8_t *const a_blocks     = reinterpret_cast<int8_t *>(base + l.a_blocks);
  int32_t *const accs        = reinterpret_cast<int32_t *>(base + l.accs);
  int8_t *const b_buf[2]     = {reinterpret_cast<int8_t *>(base + l.b_buf[0]),
                                reinterpret_cast<int8_t *>(base + l.b_buf[1])};
  int32_t *const bias_buf[2] = {reinterpret_cast<int32_t *>(base + l.bias[0]),
                                reinterpret_cast<int32_t *>(base + l.bias[1])};
  int32_t *const mult_buf[2] = {reinterpret_cast<int32_t *>(base + l.mult[0]),
                                reinterpret_cast<int32_t *>(base + l.mult[1])};
  uint8_t *const sl_buf[2]   = {base + l.shift_left[0], base + l.shift_left[1]};
  uint8_t *const sr_buf[2]   = {base + l.shift_right[0], base + l.shift_right[1]};
  int8_t *const out_buf[2]   = {reinterpret_cast<int8_t *>(base + l.out_buf[0]),
                                reinterpret_cast<int8_t *>(base + l.out_buf[1])};

  // Prologue step 1: fetch all input pixels once into DTCM.
  c.Clear();
  if (!c.Add(input_data, in_buf,
             static_cast<uint32_t>(pixels) * static_cast<uint32_t>(input_depth)) ||
      !c.Run()) {
    return false;
  }

  // Prologue step 2: fetch chunk 0 weights/params while pre-transposing in_buf
  // into K-major 16-pixel A blocks in DTCM.
  {
    const int cn0 = std::min(chunk, output_depth);
    c.Clear();
    if (!AddChunkWeights(c, weights, output_multiplier, 0, cn0, b_buf[0], bias_buf[0], mult_buf[0],
                         sl_buf[0], sr_buf[0])) {
      return false;
    }
    c.Start();
    for (int pt = 0; pt < num_ptiles; ++pt) {
      const int p0   = pt * kTileDim;
      const int rows = std::min(kTileDim, pixels - p0);
      int8_t *ab     = a_blocks + static_cast<size_t>(pt) * a_tile_bytes;
      for (int m = 0; m < rows; ++m) {
#ifdef CORALNPU_VME_PW_BLK22
        ScatterColumnPadded(ab, m, in_buf + static_cast<size_t>(p0 + m) * input_depth, input_depth);
#else
        ScatterColumn(ab, 0, m, in_buf + static_cast<size_t>(p0 + m) * input_depth, input_depth);
#endif
      }
    }
    if (!c.Wait())
      return false;
  }

  const auto compute_chunk = [&](int slot, int cn) {
#ifdef CORALNPU_VME_PW_BLK22
    for (int pt = 0; pt < num_ptiles; pt += 2) {
      const int p0      = pt * kTileDim;
      const int rows0   = std::min(kTileDim, pixels - p0);
      const bool pair   = pt + 1 < num_ptiles;
      const int rows1   = pair ? std::min(kTileDim, pixels - p0 - kTileDim) : 0;
      const int8_t *ab0 = a_blocks + static_cast<size_t>(pt) * a_tile_bytes;
      const int8_t *ab1 = pair ? ab0 + a_tile_bytes : nullptr;
      int8_t *out0      = out_buf[slot] + static_cast<size_t>(p0) * cn;
      ComputeVmeSubtilePair(params, ab0, ab1, b_buf[slot], bias_buf[slot], sl_buf[slot],
                            mult_buf[slot], sr_buf[slot], weights.k_padded, cn, rows0, rows1, accs,
                            out0, out0 + static_cast<size_t>(kTileDim) * cn);
    }
#else
    for (int pt = 0; pt < num_ptiles; ++pt) {
      const int p0     = pt * kTileDim;
      const int rows   = std::min(kTileDim, pixels - p0);
      const int8_t *ab = a_blocks + static_cast<size_t>(pt) * a_tile_bytes;
      ComputeVmeSubtile(params, ab, b_buf[slot], bias_buf[slot], sl_buf[slot], mult_buf[slot],
                        sr_buf[slot], weights.k_padded, cn, rows, accs,
                        out_buf[slot] + static_cast<size_t>(p0) * cn);
    }
#endif  // CORALNPU_VME_PW_BLK22
  };

  if (buffers == 2) {
    for (int g = 0; g < plan.num_chunks; ++g) {
      const int cur = g & 1;
      const int nxt = cur ^ 1;
      const int n0  = g * chunk;
      const int cn  = std::min(chunk, output_depth - n0);
      c.Clear();
      bool ok = true;
      if (g > 0) {
        ok &= AddOutputSlice(c, out_buf[nxt], output_data, output_depth, 0, pixels, (g - 1) * chunk,
                             chunk);
      }
      if (g + 1 < plan.num_chunks) {
        const int next_n0 = (g + 1) * chunk;
        const int next_cn = std::min(chunk, output_depth - next_n0);
        ok &= AddChunkWeights(c, weights, output_multiplier, next_n0, next_cn, b_buf[nxt],
                              bias_buf[nxt], mult_buf[nxt], sl_buf[nxt], sr_buf[nxt]);
      }
      if (!ok)
        return false;
      c.Start();
      compute_chunk(cur, cn);
      if (!c.Wait())
        return false;
    }
    const int last_g  = plan.num_chunks - 1;
    const int last_n0 = last_g * chunk;
    const int last_cn = output_depth - last_n0;
    c.Clear();
    if (!AddOutputSlice(c, out_buf[last_g & 1], output_data, output_depth, 0, pixels, last_n0,
                        last_cn) ||
        !c.Run()) {
      return false;
    }
  } else {
    for (int g = 0; g < plan.num_chunks; ++g) {
      const int n0 = g * chunk;
      const int cn = std::min(chunk, output_depth - n0);
      if (g > 0) {
        c.Clear();
        if (!AddChunkWeights(c, weights, output_multiplier, n0, cn, b_buf[0], bias_buf[0],
                             mult_buf[0], sl_buf[0], sr_buf[0]) ||
            !c.Run()) {
          return false;
        }
      }
      compute_chunk(0, cn);
      c.Clear();
      if (!AddOutputSlice(c, out_buf[0], output_data, output_depth, 0, pixels, n0, cn) ||
          !c.Run()) {
        return false;
      }
    }
  }
  return true;
}

bool RunVmePixelTiled(const VmeTilePlan &plan, const tflite::ConvParams &params,
                      const ConvVmeWeights &weights, const int32_t *output_multiplier, int pixels,
                      int input_depth, const int8_t *input_data, int8_t *output_data) {
  const int output_depth = weights.n;
  const int chunk        = plan.channel_chunk;
  const int tp           = plan.pixels_per_tile;
  const int buffers      = plan.double_buffer ? 2 : 1;
  const VmePixelTiledLayout l = VmePixelTiledLayoutFor(
      input_depth, chunk, tp, buffers, plan.num_chunks > 1, kARowBytes, kAccPixels);

  uint8_t *const base = TileArena();
  CopyChain c;
  c.Init(base + l.chain, l.chain_capacity);
  DrainOnExit drain(c);

  int8_t *const b_buf      = reinterpret_cast<int8_t *>(base + l.b_buf);
  int32_t *const bias_buf  = reinterpret_cast<int32_t *>(base + l.bias);
  int32_t *const mult_buf  = reinterpret_cast<int32_t *>(base + l.mult);
  uint8_t *const sl_buf    = base + l.shift_left;
  uint8_t *const sr_buf    = base + l.shift_right;
  int8_t *const a_block    = reinterpret_cast<int8_t *>(base + l.a_block);
  int32_t *const accs      = reinterpret_cast<int32_t *>(base + l.accs);
  int8_t *const in_buf[2]  = {reinterpret_cast<int8_t *>(base + l.in_buf[0]),
                              reinterpret_cast<int8_t *>(base + l.in_buf[1])};
  int8_t *const out_buf[2] = {reinterpret_cast<int8_t *>(base + l.out_buf[0]),
                              reinterpret_cast<int8_t *>(base + l.out_buf[1])};

  const auto compute_tile = [&](int slot, int np, int cn) {
#ifdef CORALNPU_VME_PW_BLK22
    const size_t a_tile_bytes = static_cast<size_t>(weights.k_padded) * kARowBytes;
    for (int sub = 0; sub < np; sub += 2 * kTileDim) {
      const int rows0 = std::min(kTileDim, np - sub);
      const int rows1 = std::max(0, std::min(kTileDim, np - sub - kTileDim));
      const int8_t *src = in_buf[slot] + static_cast<size_t>(sub) * input_depth;
      for (int m = 0; m < rows0; ++m) {
        ScatterColumnPadded(a_block, m, src + static_cast<size_t>(m) * input_depth, input_depth);
      }
      for (int m = 0; m < rows1; ++m) {
        ScatterColumnPadded(a_block + a_tile_bytes, m,
                            src + static_cast<size_t>(kTileDim + m) * input_depth, input_depth);
      }
      int8_t *out0 = out_buf[slot] + static_cast<size_t>(sub) * cn;
      ComputeVmeSubtilePair(params, a_block, rows1 > 0 ? a_block + a_tile_bytes : nullptr, b_buf,
                            bias_buf, sl_buf, mult_buf, sr_buf, weights.k_padded, cn, rows0, rows1,
                            accs, out0, out0 + static_cast<size_t>(kTileDim) * cn);
    }
#else
    for (int sub = 0; sub < np; sub += kTileDim) {
      const int rows = std::min(kTileDim, np - sub);
      for (int m = 0; m < rows; ++m) {
        ScatterColumn(a_block, 0, m, in_buf[slot] + static_cast<size_t>(sub + m) * input_depth,
                      input_depth);
      }
      ComputeVmeSubtile(params, a_block, b_buf, bias_buf, sl_buf, mult_buf, sr_buf,
                        weights.k_padded, cn, rows, accs,
                        out_buf[slot] + static_cast<size_t>(sub) * cn);
    }
#endif  // CORALNPU_VME_PW_BLK22
  };

  for (int n0 = 0; n0 < output_depth; n0 += chunk) {
    const int cn  = std::min(chunk, output_depth - n0);
    const int np0 = std::min(tp, pixels);
    c.Clear();
    bool ok = AddChunkWeights(c, weights, output_multiplier, n0, cn, b_buf, bias_buf, mult_buf,
                              sl_buf, sr_buf);
    ok &= c.Add(input_data, in_buf[0],
                static_cast<uint32_t>(np0) * static_cast<uint32_t>(input_depth));
    if (!ok || !c.Run())
      return false;

    if (buffers == 2) {
      for (int t = 0; t < plan.num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;
        const int p0  = t * tp;
        const int np  = std::min(tp, pixels - p0);
        c.Clear();
        bool tok = true;
        if (t > 0) {
          tok &=
              AddOutputSlice(c, out_buf[nxt], output_data, output_depth, (t - 1) * tp, tp, n0, cn);
        }
        if (t + 1 < plan.num_tiles) {
          const int next_p0 = (t + 1) * tp;
          const int next_np = std::min(tp, pixels - next_p0);
          tok &= c.Add(input_data + static_cast<size_t>(next_p0) * input_depth, in_buf[nxt],
                       static_cast<uint32_t>(next_np) * static_cast<uint32_t>(input_depth));
        }
        if (!tok)
          return false;
        c.Start();
        compute_tile(cur, np, cn);
        if (!c.Wait())
          return false;
      }
      const int last_t  = plan.num_tiles - 1;
      const int last_p0 = last_t * tp;
      const int last_np = pixels - last_p0;
      c.Clear();
      if (!AddOutputSlice(c, out_buf[last_t & 1], output_data, output_depth, last_p0, last_np, n0,
                          cn) ||
          !c.Run()) {
        return false;
      }
    } else {
      for (int t = 0; t < plan.num_tiles; ++t) {
        const int p0 = t * tp;
        const int np = std::min(tp, pixels - p0);
        if (t > 0) {
          c.Clear();
          if (!c.Add(input_data + static_cast<size_t>(p0) * input_depth, in_buf[0],
                     static_cast<uint32_t>(np) * static_cast<uint32_t>(input_depth)) ||
              !c.Run()) {
            return false;
          }
        }
        compute_tile(0, np, cn);
        c.Clear();
        if (!AddOutputSlice(c, out_buf[0], output_data, output_depth, p0, np, n0, cn) || !c.Run()) {
          return false;
        }
      }
    }
  }
  return true;
}
#endif  // CORALNPU_VME_TILING

}  // namespace

size_t ConvVmePersistentBytes(const tflite::RuntimeShape &filter_shape) {
  const int n = filter_shape.Dims(0);
  return Align16(RoundUp(n, kTileDim) * RoundUp(FilterK(filter_shape), kTileK)) +
         Align16(n * sizeof(int32_t)) + 2 * Align16(n);
}

size_t ConvVmeScratchBytes(const tflite::RuntimeShape &filter_shape) {
  const int n_padded = RoundUp(filter_shape.Dims(0), kTileDim);
  return Align16(RoundUp(FilterK(filter_shape), kTileK) * kTileDim) +
         kTileDim * n_padded * sizeof(int32_t);
}

ConvVmeWeights ConvVmePrepare(const tflite::ConvParams &params, const int32_t *output_shift,
                              const tflite::RuntimeShape &filter_shape, const int8_t *filter_data,
                              const int32_t *bias_data, void *persistent) {
  ConvVmeWeights w;
  w.filter_height  = filter_shape.Dims(1);
  w.filter_width   = filter_shape.Dims(2);
  w.n              = filter_shape.Dims(0);
  w.k              = FilterK(filter_shape);
  w.k_padded       = RoundUp(w.k, kTileK);
  const int blocks = RoundUp(w.n, kTileDim) / kTileDim;

  uint8_t *p      = static_cast<uint8_t *>(persistent);
  w.packed_filter = reinterpret_cast<int8_t *>(p);
  p += Align16(blocks * kTileDim * w.k_padded);
  w.bias = reinterpret_cast<int32_t *>(p);
  p += Align16(w.n * sizeof(int32_t));
  w.shift_left = p;
  p += Align16(w.n);
  w.shift_right = p;

  // B operand: per 16-channel block, K-major rows of 16 channels.
  for (int blk = 0; blk < blocks; ++blk) {
    int8_t *dst = w.packed_filter + blk * w.k_padded * kTileDim;
    for (int k = 0; k < w.k_padded; ++k) {
      for (int j = 0; j < kTileDim; ++j) {
        const int n           = blk * kTileDim + j;
        dst[k * kTileDim + j] = (n < w.n && k < w.k) ? filter_data[n * w.k + k] : 0;
      }
    }
  }

  // The engine multiplies raw int8 inputs, so fold sum_k((x + input_offset) * w)
  // = sum_k(x * w) + input_offset * sum_k(w) into the bias.
  for (int n = 0; n < w.n; ++n) {
    int32_t sum = 0;
    for (int k = 0; k < w.k; ++k)
      sum += filter_data[n * w.k + k];
    w.bias[n] = (bias_data ? bias_data[n] : 0) + params.input_offset * sum;
  }

  PrepareShiftParams(w.shift_left, w.shift_right, output_shift, w.n);
  return w;
}

#ifdef CORALNPU_VME_TILING
bool RunVmeConv3x3Dtcm(const tflite::ConvParams &params, const ConvVmeWeights &weights,
                       const int32_t *output_multiplier, const tflite::RuntimeShape &input_shape,
                       const int8_t *input_data, const tflite::RuntimeShape &output_shape,
                       int8_t *output_data, uint32_t budget) {
  const int batches       = input_shape.Dims(0);
  const int input_height  = input_shape.Dims(1);
  const int input_width   = input_shape.Dims(2);
  const int input_depth   = input_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width  = output_shape.Dims(2);
  const int output_depth  = weights.n;
  if (batches != 1 || batches != output_shape.Dims(0) || weights.filter_height != 3 ||
      weights.filter_width != 3 || params.dilation_height_factor != 1 ||
      params.dilation_width_factor != 1 || weights.k != 9 * input_depth) {
    return false;
  }

  const int n_padded            = RoundUp(output_depth, kTileDim);
  const int n_blocks            = n_padded / kTileDim;
  const uint32_t chain_bytes    = CopyChain::StorageBytes(10);
  const uint32_t b_bytes        = static_cast<uint32_t>(n_blocks * weights.k_padded * kTileDim);
  const uint32_t bias_bytes     = RoundUp16(static_cast<uint32_t>(output_depth) * sizeof(int32_t));
  const uint32_t mult_bytes     = RoundUp16(static_cast<uint32_t>(output_depth) * sizeof(int32_t));
  const uint32_t shift_bytes    = RoundUp16(static_cast<uint32_t>(output_depth));
  const uint32_t a_bytes        = RoundUp16(static_cast<uint32_t>(weights.k_padded * kTileDim));
  const uint32_t accs_bytes     = static_cast<uint32_t>(kTileDim * n_padded * sizeof(int32_t));
  const uint32_t in_bytes       = static_cast<uint32_t>(input_height * input_width * input_depth);
  const uint32_t out_row_bytes  = static_cast<uint32_t>(output_width * output_depth);

  auto align32 = [](uint32_t x) -> uint32_t { return (x + 31u) & ~31u; };
  uint32_t off = align32(chain_bytes);
  const uint32_t b_off    = off; off = align32(off + b_bytes);
  const uint32_t bias_off = off; off = align32(off + bias_bytes);
  const uint32_t mult_off = off; off = align32(off + mult_bytes);
  const uint32_t sl_off   = off; off = align32(off + shift_bytes);
  const uint32_t sr_off   = off; off = align32(off + shift_bytes);
  const uint32_t a_off    = off; off = align32(off + a_bytes);
  const uint32_t accs_off = off; off = align32(off + accs_bytes);
  const uint32_t in_off   = off; off = align32(off + in_bytes);

  if (off >= budget)
    return false;
  const uint32_t rem = budget - off;
  // Choose double-buffered output strip of up to 8 rows.
  int rows_per_strip = 8;
  while (rows_per_strip > 1 && 2u * align32(rows_per_strip * out_row_bytes) > rem) {
    rows_per_strip /= 2;
  }
  const uint32_t strip_bytes = align32(static_cast<uint32_t>(rows_per_strip) * out_row_bytes);
  if (2u * strip_bytes > rem)
    return false;
  const uint32_t out_off[2] = {off, off + strip_bytes};

  uint8_t *const base     = TileArena();
  int8_t *const b_dtcm    = reinterpret_cast<int8_t *>(base + b_off);
  int32_t *const bias_d   = reinterpret_cast<int32_t *>(base + bias_off);
  int32_t *const mult_d   = reinterpret_cast<int32_t *>(base + mult_off);
  uint8_t *const sl_d     = base + sl_off;
  uint8_t *const sr_d     = base + sr_off;
  int8_t *const a_block   = reinterpret_cast<int8_t *>(base + a_off);
  int32_t *const accs     = reinterpret_cast<int32_t *>(base + accs_off);
  int8_t *const in_dtcm   = reinterpret_cast<int8_t *>(base + in_off);
  int8_t *const out_dtcm[2] = {reinterpret_cast<int8_t *>(base + out_off[0]),
                               reinterpret_cast<int8_t *>(base + out_off[1])};

  CopyChain c;
  c.Init(base, 10);
  DrainOnExit drain(c);

  c.Clear();
  bool ok = true;
  ok &= c.Add(input_data, in_dtcm, in_bytes);
  ok &= AddChunkWeights(c, weights, output_multiplier, 0, output_depth, b_dtcm, bias_d, mult_d,
                        sl_d, sr_d);
  if (!ok || !c.Run())
    return false;

  const int8_t pad_value = static_cast<int8_t>(-params.input_offset);
  const int stride_h     = params.stride_height;
  const int stride_w     = params.stride_width;
  const int pad_h        = params.padding_values.height;
  const int pad_w        = params.padding_values.width;
  const int in_row_elems = input_width * input_depth;

  int strip_idx = 0;
  for (int y0 = 0; y0 < output_height; y0 += rows_per_strip, ++strip_idx) {
    const int cur_rows     = std::min(rows_per_strip, output_height - y0);
    const int strip_pixels = cur_rows * output_width;
    const int buf          = strip_idx & 1;
    int8_t *const dst_buf  = out_dtcm[buf];

    for (int pix = 0; pix < strip_pixels; pix += kTileDim) {
      const int m_count = std::min(kTileDim, strip_pixels - pix);
      if (input_depth == 3) {
        for (int m = 0; m < m_count; ++m) {
          const int p_idx = pix + m;
          const int out_y = y0 + p_idx / output_width;
          const int out_x = p_idx % output_width;
          const int in_y0 = out_y * stride_h - pad_h;
          const int in_x0 = out_x * stride_w - pad_w;
          int8_t *col     = a_block + m;
          for (int ky = 0; ky < 3; ++ky) {
            const int in_y = in_y0 + ky;
            if (in_y >= 0 && in_y < input_height) {
              const int8_t *row_ptr = in_dtcm + in_y * in_row_elems;
              for (int kx = 0; kx < 3; ++kx) {
                const int in_x = in_x0 + kx;
                if (in_x >= 0 && in_x < input_width) {
                  const int8_t *px = row_ptr + in_x * 3;
                  col[0]           = px[0];
                  col[kTileDim]    = px[1];
                  col[2 * kTileDim] = px[2];
                } else {
                  col[0]            = pad_value;
                  col[kTileDim]     = pad_value;
                  col[2 * kTileDim] = pad_value;
                }
                col += 3 * kTileDim;
              }
            } else {
              for (int t = 0; t < 9; ++t) {
                col[t * kTileDim] = pad_value;
              }
              col += 9 * kTileDim;
            }
          }
        }
      } else {
        for (int m = 0; m < m_count; ++m) {
          const int p_idx = pix + m;
          const int out_y = y0 + p_idx / output_width;
          const int out_x = p_idx % output_width;
          const int in_y0 = out_y * stride_h - pad_h;
          const int in_x0 = out_x * stride_w - pad_w;
          int k           = 0;
          for (int ky = 0; ky < 3; ++ky) {
            const int in_y = in_y0 + ky;
            for (int kx = 0; kx < 3; ++kx) {
              const int in_x = in_x0 + kx;
              if (in_y >= 0 && in_y < input_height && in_x >= 0 && in_x < input_width) {
                ScatterColumn(a_block, k, m, in_dtcm + (in_y * input_width + in_x) * input_depth,
                              input_depth);
              } else {
                FillColumn(a_block, k, m, pad_value, input_depth);
              }
              k += input_depth;
            }
          }
        }
      }
      ComputeVmeSubtile(params, a_block, b_dtcm, bias_d, sl_d, mult_d, sr_d, weights.k_padded,
                        output_depth, m_count, accs, dst_buf + pix * output_depth);
    }

    if (strip_idx > 0 && !c.Wait())
      return false;
    c.Clear();
    if (!c.Add(dst_buf, output_data + static_cast<size_t>(y0) * out_row_bytes,
               static_cast<uint32_t>(cur_rows) * out_row_bytes)) {
      return false;
    }
    c.Start();
  }
  return c.Wait();
}

bool ConvPerChannelVmeTiledWithBudget(const tflite::ConvParams &params,
                                      const ConvVmeWeights &weights,
                                      const int32_t *output_multiplier,
                                      const tflite::RuntimeShape &input_shape,
                                      const int8_t *input_data,
                                      const tflite::RuntimeShape &output_shape, int8_t *output_data,
                                      uint32_t budget, VmeTilePlan *plan_out) {
  if (plan_out)
    *plan_out = VmeTilePlan{};
  if (budget > kTileArenaBytes)
    return false;
  if (weights.filter_height == 3 && weights.filter_width == 3) {
    return RunVmeConv3x3Dtcm(params, weights, output_multiplier, input_shape, input_data,
                             output_shape, output_data, budget);
  }
  if (weights.filter_height != 1 || weights.filter_width != 1 ||
      params.stride_height != 1 || params.stride_width != 1 || params.padding_values.height != 0 ||
      params.padding_values.width != 0) {
    return false;
  }
  const int batches       = input_shape.Dims(0);
  const int input_height  = input_shape.Dims(1);
  const int input_width   = input_shape.Dims(2);
  const int input_depth   = input_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width  = output_shape.Dims(2);
  if (batches != output_shape.Dims(0) || input_height != output_height ||
      input_width != output_width || weights.k != input_depth) {
    return false;
  }
  const int pixels       = batches * output_height * output_width;
  const VmeTilePlan plan =
      PlanVmePointwise(pixels, input_depth, weights.n, budget, kARowBytes, kAccPixels);
  if (plan_out)
    *plan_out = plan;
  switch (plan.mode) {
    case VmeTileMode::kInputStationary:
      return RunVmeInputStationary(plan, params, weights, output_multiplier, pixels, input_depth,
                                   input_data, output_data);
    case VmeTileMode::kPixelTiled:
      return RunVmePixelTiled(plan, params, weights, output_multiplier, pixels, input_depth,
                              input_data, output_data);
    default:
      return false;
  }
}
#endif  // CORALNPU_VME_TILING

void ConvPerChannelVme(const tflite::ConvParams &params, const ConvVmeWeights &weights,
                       const int32_t *output_multiplier, const tflite::RuntimeShape &input_shape,
                       const int8_t *input_data, const tflite::RuntimeShape &output_shape,
                       int8_t *output_data, void *scratch) {
#ifdef CORALNPU_VME_TILING
  if (ConvPerChannelVmeTiledWithBudget(params, weights, output_multiplier, input_shape, input_data,
                                       output_shape, output_data, kTileArenaBytes, nullptr)) {
    return;
  }
#endif  // CORALNPU_VME_TILING
  const int batches       = input_shape.Dims(0);
  const int input_height  = input_shape.Dims(1);
  const int input_width   = input_shape.Dims(2);
  const int input_depth   = input_shape.Dims(3);
  const int output_height = output_shape.Dims(1);
  const int output_width  = output_shape.Dims(2);
  const int output_depth  = weights.n;
  const int n_padded      = RoundUp(output_depth, kTileDim);
  const int blocks        = n_padded / kTileDim;
  const int pixels        = output_height * output_width;

  int8_t *a_block = static_cast<int8_t *>(scratch);
  int32_t *accs   = reinterpret_cast<int32_t *>(static_cast<uint8_t *>(scratch) +
                                                Align16(weights.k_padded * kTileDim));
  // Padded taps must contribute zero: (pad + input_offset) * w == 0.
  const int8_t pad_value = static_cast<int8_t>(-params.input_offset);

  for (int batch = 0; batch < batches; ++batch) {
    const int8_t *input = input_data + batch * input_height * input_width * input_depth;
    int8_t *output      = output_data + batch * pixels * output_depth;
    for (int pix0 = 0; pix0 < pixels; pix0 += kTileDim) {
      const int rows = pixels - pix0 < kTileDim ? pixels - pix0 : kTileDim;

      // im2col: column m of a_block holds the receptive field of pixel pix0+m,
      // in (ky, kx, ic) order to match the OHWI filter. Columns >= rows and
      // rows >= k are never read back (B is zero there).
      for (int m = 0; m < rows; ++m) {
        const int out_y = (pix0 + m) / output_width;
        const int out_x = (pix0 + m) % output_width;
        const int in_y0 = out_y * params.stride_height - params.padding_values.height;
        const int in_x0 = out_x * params.stride_width - params.padding_values.width;
        int k           = 0;
        for (int ky = 0; ky < weights.filter_height; ++ky) {
          const int in_y = in_y0 + params.dilation_height_factor * ky;
          for (int kx = 0; kx < weights.filter_width; ++kx) {
            const int in_x = in_x0 + params.dilation_width_factor * kx;
            if (in_y >= 0 && in_y < input_height && in_x >= 0 && in_x < input_width) {
              ScatterColumn(a_block, k, m, input + (in_y * input_width + in_x) * input_depth,
                            input_depth);
            } else {
              FillColumn(a_block, k, m, pad_value, input_depth);
            }
            k += input_depth;
          }
        }
      }

      for (int blk = 0; blk < blocks; blk += kMaxAccTiles) {
        const int8_t *b_group = weights.packed_filter + blk * weights.k_padded * kTileDim;
        int32_t *accs_group   = accs + blk * kTileDim;
        switch (blocks - blk < kMaxAccTiles ? blocks - blk : kMaxAccTiles) {
          case 1:
            GemmGroup<1>(a_block, b_group, weights.k_padded, rows, accs_group, n_padded);
            break;
          case 2:
            GemmGroup<2>(a_block, b_group, weights.k_padded, rows, accs_group, n_padded);
            break;
          case 3:
            GemmGroup<3>(a_block, b_group, weights.k_padded, rows, accs_group, n_padded);
            break;
          default:
            GemmGroup<4>(a_block, b_group, weights.k_padded, rows, accs_group, n_padded);
            break;
        }
      }

      // accs rows are n_padded wide; PostprocessAcc wants output_depth-wide
      // rows. Compact them in place when the widths differ (dest never passes
      // source, so a forward copy is safe), then requantize all rows at once:
      // one call per tile instead of one per pixel.
      if (n_padded != output_depth) {
        for (int m = 1; m < rows; ++m) {
          const int32_t *src = accs + m * n_padded;
          int32_t *dst       = accs + m * output_depth;
          for (int c = 0; c < output_depth;) {
            const size_t vl = __riscv_vsetvl_e32m8(output_depth - c);
            __riscv_vse32_v_i32m8(dst + c, __riscv_vle32_v_i32m8(src + c, vl), vl);
            c += vl;
          }
        }
      }
      PostprocessAcc(accs, weights.bias, weights.shift_left, output_multiplier, weights.shift_right,
                     params.output_offset, params.quantized_activation_min,
                     params.quantized_activation_max, output + pix0 * output_depth, rows,
                     output_depth);
    }
  }
}

}  // namespace coralnpu_v2::opt::litert_micro::vme
