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

// Tile planner and DTCM layout for DMA-staged VME (matrix-engine) pointwise
// (1x1, stride 1, no padding) convolution.
//
// Two schedules share the single DTCM TileArena():
//   1. kInputStationary: when packed weights exceed the input activation tensor
//      and all input pixels (plus pre-transposed 16-pixel A blocks) fit in DTCM,
//      input activations are fetched once and pre-transposed once while chunk 0
//      of B streams in; output-channel chunks (multiples of 16, up to 64) then
//      stream double-buffered B + params and write back output slices overlapped
//      with VME compute. Every weight and activation byte crosses external memory
//      once.
//   2. kPixelTiled: when packed weights are smaller than input activations (or
//      input-stationary does not fit), output channels are partitioned into the
//      fewest chunks (1 chunk = weight-stationary in DTCM) and pixel tiles
//      (multiples of 16) stream double-buffered through DTCM.
//
// Portable: no CoralNPU headers, so it builds for host unit tests and CoralNPU.
//
// a_row_bytes / acc_pixels describe the kernel's A-block and accumulator
// layout: 16 / 16 for the default kernel (16-byte K rows, one 16-pixel tile per
// accumulator buffer); 32 / 32 for the 2x2-blocked kernel (each 16-byte K row
// padded to 32 bytes so one whole-register load fills the even registers the
// matrix unit reads, and two pixel tiles per accumulator buffer).

#ifndef SW_OPT_LITERT_MICRO_VME_TILE_PLAN_H_
#define SW_OPT_LITERT_MICRO_VME_TILE_PLAN_H_

#include <cstdint>

#include "sw/opt/litert-micro/conv_tile_plan.h"

namespace coralnpu_v2::opt::litert_micro::vme {

inline constexpr int kVmePlanTileDim     = 16;
inline constexpr int kVmePlanTileK       = 4;
inline constexpr int kVmePlanMaxAccTiles = 4;
// Maximum pixel-tile size in kPixelTiled mode (multiples of 16).
inline constexpr int kVmePlanMaxTilePixels = 64;

constexpr int VmeRoundUp(int x, int m) { return (x + m - 1) / m * m; }

constexpr uint64_t VmeRoundUp16(uint64_t v) { return (v + 15ull) & ~15ull; }

enum class VmeTileMode : uint8_t {
  kNone = 0,
  kInputStationary,
  kPixelTiled,
};

// DTCM layout for kInputStationary. The DMA descriptor chain comes first
// (32-byte aligned); every buffer after it is 16-byte aligned.
struct VmeInputStatLayout {
  uint32_t chain;
  int chain_capacity;
  uint32_t in_buf;
  uint32_t a_blocks;
  uint32_t accs;
  uint32_t b_buf[2];
  uint32_t bias[2];
  uint32_t mult[2];
  uint32_t shift_left[2];
  uint32_t shift_right[2];
  uint32_t out_buf[2];
  uint64_t total;
};

constexpr VmeInputStatLayout VmeInputStatLayoutFor(int pixels, int in_d, int chunk, int buffers,
                                                   bool chunked,
                                                   int a_row_bytes = kVmePlanTileDim,
                                                   int acc_pixels  = kVmePlanTileDim) {
  VmeInputStatLayout l{};
  uint64_t at = 0;
  auto take   = [&at](uint64_t bytes) -> uint32_t {
    const uint32_t offset = static_cast<uint32_t>(at);
    at += VmeRoundUp16(bytes);
    return offset;
  };
  const uint64_t p          = static_cast<uint64_t>(pixels);
  const uint64_t d          = static_cast<uint64_t>(in_d);
  const uint64_t kp         = static_cast<uint64_t>(VmeRoundUp(in_d, kVmePlanTileK));
  const uint64_t c          = static_cast<uint64_t>(chunk);
  const uint64_t num_ptiles = (p + kVmePlanTileDim - 1) / kVmePlanTileDim;

  // One chain holds up to: previous chunk's output writeback (1 copy if unchunked
  // or single pixel, else 1 per pixel) + next chunk's 5 weight/param copies.
  l.chain_capacity = (chunked && pixels > 1 ? pixels : 1) + 5;
  l.chain          = take(static_cast<uint64_t>(kDescriptorBytes) * l.chain_capacity);
  l.in_buf         = take(p * d);
  l.a_blocks       = take(num_ptiles * kp * static_cast<uint64_t>(a_row_bytes));
  l.accs           = take(static_cast<uint64_t>(acc_pixels) * c * 4ull);
  for (int b = 0; b < 2; ++b) {
    const bool used  = b < buffers;
    l.b_buf[b]       = take(used ? c * kp : 0ull);
    l.bias[b]        = take(used ? c * 4ull : 0ull);
    l.mult[b]        = take(used ? c * 4ull : 0ull);
    l.shift_left[b]  = take(used ? c : 0ull);
    l.shift_right[b] = take(used ? c : 0ull);
    l.out_buf[b]     = take(used ? p * c : 0ull);
  }
  l.total = at;
  return l;
}

// DTCM layout for kPixelTiled. The DMA descriptor chain comes first (32-byte
// aligned); every buffer after it is 16-byte aligned.
struct VmePixelTiledLayout {
  uint32_t chain;
  int chain_capacity;
  uint32_t b_buf;
  uint32_t bias;
  uint32_t mult;
  uint32_t shift_left;
  uint32_t shift_right;
  uint32_t a_block;
  uint32_t accs;
  uint32_t in_buf[2];
  uint32_t out_buf[2];
  uint64_t total;
};

constexpr VmePixelTiledLayout VmePixelTiledLayoutFor(int in_d, int chunk, int tile_pixels,
                                                     int buffers, bool chunked,
                                                     int a_row_bytes = kVmePlanTileDim,
                                                     int acc_pixels  = kVmePlanTileDim) {
  VmePixelTiledLayout l{};
  uint64_t at = 0;
  auto take   = [&at](uint64_t bytes) -> uint32_t {
    const uint32_t offset = static_cast<uint32_t>(at);
    at += VmeRoundUp16(bytes);
    return offset;
  };
  const uint64_t d  = static_cast<uint64_t>(in_d);
  const uint64_t kp = static_cast<uint64_t>(VmeRoundUp(in_d, kVmePlanTileK));
  const uint64_t c  = static_cast<uint64_t>(chunk);
  const uint64_t tp = static_cast<uint64_t>(tile_pixels);

  // Prologue has 6 copies (B, bias, mult, shift_left, shift_right, tile 0 input).
  // Main loop has output writeback (1 or tile_pixels) + next input (1).
  const int loop_copies = (chunked && tile_pixels > 1 ? tile_pixels : 1) + 1;
  l.chain_capacity      = loop_copies > 6 ? loop_copies : 6;
  l.chain               = take(static_cast<uint64_t>(kDescriptorBytes) * l.chain_capacity);
  l.b_buf               = take(c * kp);
  l.bias                = take(c * 4ull);
  l.mult                = take(c * 4ull);
  l.shift_left          = take(c);
  l.shift_right         = take(c);
  l.a_block             = take(static_cast<uint64_t>(acc_pixels / kVmePlanTileDim) * kp *
                               static_cast<uint64_t>(a_row_bytes));
  l.accs                = take(static_cast<uint64_t>(acc_pixels) * c * 4ull);
  for (int b = 0; b < 2; ++b) {
    const bool used = b < buffers;
    l.in_buf[b]     = take(used ? tp * d : 0ull);
    l.out_buf[b]    = take(used ? tp * c : 0ull);
  }
  l.total = at;
  return l;
}

struct VmeTilePlan {
  VmeTileMode mode    = VmeTileMode::kNone;
  int channel_chunk   = 0;  // output channels per chunk (multiple of 16)
  int num_chunks      = 0;
  int pixels_per_tile = 0;  // pixel tile size (kPixelTiled) or all pixels (kInputStationary)
  int num_tiles       = 0;  // pixel tiles per chunk (kPixelTiled) or 1 (kInputStationary)
  bool double_buffer  = false;
  uint32_t footprint  = 0;  // DTCM bytes used
  uint64_t dma_bytes  = 0;  // total external bytes moved by DMA
};

constexpr VmeTilePlan TryPlanInputStationary(int pixels, int in_d, int out_d, uint32_t budget,
                                             int a_row_bytes = kVmePlanTileDim,
                                             int acc_pixels  = kVmePlanTileDim) {
  VmeTilePlan none{};
  const int n_padded  = VmeRoundUp(out_d, kVmePlanTileDim);
  const int k_padded  = VmeRoundUp(in_d, kVmePlanTileK);
  const int max_chunk = n_padded < kVmePlanMaxAccTiles * kVmePlanTileDim
                            ? n_padded
                            : kVmePlanMaxAccTiles * kVmePlanTileDim;
  // Prefer double-buffered chunks (when num_chunks > 1), trying 64, 48, 32, 16 channels.
  for (int want_double = 1; want_double >= 0; --want_double) {
    for (int chunk = max_chunk; chunk >= kVmePlanTileDim; chunk -= kVmePlanTileDim) {
      const int num_chunks = (out_d + chunk - 1) / chunk;
      const bool chunked   = num_chunks > 1;
      const int buffers    = (want_double && num_chunks > 1) ? 2 : 1;
      if (want_double && num_chunks == 1) {
        // Single chunk has nothing to double-buffer; fall through to buffers=1 check below.
        continue;
      }
      const VmeInputStatLayout l =
          VmeInputStatLayoutFor(pixels, in_d, chunk, buffers, chunked, a_row_bytes, acc_pixels);
      if (l.total <= budget) {
        VmeTilePlan p;
        p.mode            = VmeTileMode::kInputStationary;
        p.channel_chunk   = chunk;
        p.num_chunks      = num_chunks;
        p.pixels_per_tile = pixels;
        p.num_tiles       = 1;
        p.double_buffer   = buffers == 2;
        p.footprint       = static_cast<uint32_t>(l.total);
        p.dma_bytes       = static_cast<uint64_t>(n_padded) * k_padded +
                      static_cast<uint64_t>(out_d) * 10ull + static_cast<uint64_t>(pixels) * in_d +
                      static_cast<uint64_t>(pixels) * out_d;
        return p;
      }
    }
  }
  return none;
}

constexpr VmeTilePlan TryPlanPixelTiled(int pixels, int in_d, int out_d, uint32_t budget,
                                        int a_row_bytes = kVmePlanTileDim,
                                        int acc_pixels  = kVmePlanTileDim) {
  VmeTilePlan none{};
  const int n_padded = VmeRoundUp(out_d, kVmePlanTileDim);
  const int k_padded = VmeRoundUp(in_d, kVmePlanTileK);

  // Pick a pixel-tile upper bound that leaves >= 8 tiles when pixels is large
  // (keeping blocking prologue/epilogue small) while staying <= kVmePlanMaxTilePixels.
  int min_tp = pixels < kVmePlanTileDim ? pixels : kVmePlanTileDim;
  int max_tp = min_tp;
  if (pixels > kVmePlanTileDim) {
    const int eighth = (pixels / 8) & ~(kVmePlanTileDim - 1);
    max_tp           = eighth < kVmePlanTileDim ? kVmePlanTileDim : eighth;
    if (max_tp > kVmePlanMaxTilePixels)
      max_tp = kVmePlanMaxTilePixels;
    if (max_tp > pixels)
      max_tp = (pixels / kVmePlanTileDim) * kVmePlanTileDim;
  }

  // Try 1 chunk (all channels), then 2, 3, ... balanced chunks rounded up to 16.
  int previous = 0;
  for (int parts = 1;; ++parts) {
    int chunk = n_padded;
    if (parts > 1) {
      const int even = (out_d + parts - 1) / parts;
      chunk          = VmeRoundUp(even, kVmePlanTileDim);
    }
    if (chunk >= n_padded && parts > 1)
      return none;
    if (chunk == previous)
      continue;
    previous             = chunk;
    const int num_chunks = (out_d + chunk - 1) / chunk;
    const bool chunked   = num_chunks > 1;

    for (int buffers = 2; buffers >= 1; --buffers) {
      if (buffers == 2 && pixels <= min_tp)
        continue;
      int best_tp = 0;
      for (int tp = max_tp; tp >= min_tp;) {
        if (buffers == 2 && tp >= pixels) {
          if (tp == min_tp)
            break;
          tp = tp - kVmePlanTileDim >= min_tp ? tp - kVmePlanTileDim : min_tp;
          continue;
        }
        const VmePixelTiledLayout l =
            VmePixelTiledLayoutFor(in_d, chunk, tp, buffers, chunked, a_row_bytes, acc_pixels);
        if (l.total <= budget) {
          best_tp = tp;
          break;
        }
        if (tp == min_tp)
          break;
        tp = tp - kVmePlanTileDim >= min_tp ? tp - kVmePlanTileDim : min_tp;
      }
      if (best_tp > 0) {
        const VmePixelTiledLayout l = VmePixelTiledLayoutFor(in_d, chunk, best_tp, buffers,
                                                             chunked, a_row_bytes, acc_pixels);
        VmeTilePlan p;
        p.mode            = VmeTileMode::kPixelTiled;
        p.channel_chunk   = chunk;
        p.num_chunks      = num_chunks;
        p.pixels_per_tile = best_tp;
        p.num_tiles       = (pixels + best_tp - 1) / best_tp;
        p.double_buffer   = buffers == 2;
        p.footprint       = static_cast<uint32_t>(l.total);
        p.dma_bytes       = static_cast<uint64_t>(n_padded) * k_padded +
                      static_cast<uint64_t>(out_d) * 10ull +
                      static_cast<uint64_t>(num_chunks) * pixels * in_d +
                      static_cast<uint64_t>(pixels) * out_d;
        return p;
      }
    }
    if (chunk <= kVmePlanTileDim)
      return none;
  }
}

// Plans a DMA-staged DTCM schedule for VME pointwise (1x1) conv.
constexpr VmeTilePlan PlanVmePointwise(int pixels, int in_d, int out_d,
                                       uint32_t budget  = CORALNPU_TILE_BUDGET_BYTES,
                                       int a_row_bytes  = kVmePlanTileDim,
                                       int acc_pixels   = kVmePlanTileDim) {
  VmeTilePlan none{};
  if (pixels <= 0 || in_d <= 0 || out_d <= 0 || budget == 0)
    return none;
  const uint64_t n_padded      = static_cast<uint64_t>(VmeRoundUp(out_d, kVmePlanTileDim));
  const uint64_t k_padded      = static_cast<uint64_t>(VmeRoundUp(in_d, kVmePlanTileK));
  const uint64_t total_a_bytes = static_cast<uint64_t>(pixels) * static_cast<uint64_t>(in_d);
  const uint64_t total_b_bytes = n_padded * k_padded;

  // When packed weights are larger than the input activations, prefer keeping
  // all input pixels stationary in DTCM and streaming weights in double-buffered
  // chunks so every weight byte is fetched once with minimal blocking prologue.
  if (total_b_bytes > total_a_bytes) {
    const VmeTilePlan is_plan =
        TryPlanInputStationary(pixels, in_d, out_d, budget, a_row_bytes, acc_pixels);
    if (is_plan.mode != VmeTileMode::kNone)
      return is_plan;
  }

  const VmeTilePlan pt_plan =
      TryPlanPixelTiled(pixels, in_d, out_d, budget, a_row_bytes, acc_pixels);
  if (pt_plan.mode != VmeTileMode::kNone)
    return pt_plan;

  // Fallback: if kPixelTiled did not fit (e.g. weights didn't fit even 16 ch),
  // still try kInputStationary if not already attempted.
  if (total_b_bytes <= total_a_bytes) {
    return TryPlanInputStationary(pixels, in_d, out_d, budget, a_row_bytes, acc_pixels);
  }
  return none;
}

}  // namespace coralnpu_v2::opt::litert_micro::vme

#endif  // SW_OPT_LITERT_MICRO_VME_TILE_PLAN_H_
