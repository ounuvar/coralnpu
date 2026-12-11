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

// Single-layer RTL timing of the DMA-staged VME pointwise kernel on two
// MobileNet v1 1.0 shapes: L8 (28x28, 128->256, pixel-tiled) and L12 (14x14,
// 256->512, input-stationary). Built against a fixed conv_vme variant (default
// or 2x2-blocked), with the memcpy copy backend (no DMA engine in the RTL
// testbench), so cycles include the core's copies. The output checksums must
// match across variants.

#include <cstdint>
#include <cstring>

#include "sw/opt/litert-micro/conv_vme.h"
#include "sw/opt/litert-micro/row_tiled_core.h"
#include "sw/opt/litert-micro/vme_tile_plan.h"
#include "sw/utils/utils.h"

using coralnpu_v2::opt::litert_micro::vme::ConvPerChannelVmeTiledWithBudget;
using coralnpu_v2::opt::litert_micro::vme::ConvVmePrepare;
using coralnpu_v2::opt::litert_micro::vme::ConvVmeWeights;
using coralnpu_v2::opt::litert_micro::vme::VmeTilePlan;

namespace {

constexpr int kMaxIn      = 28 * 28 * 128;  // L8 input (largest)
constexpr int kMaxOut     = 28 * 28 * 256;  // L8 output (largest)
constexpr int kMaxFilter  = 512 * 256;      // L12 filter (largest)
constexpr int kMaxCh      = 512;
constexpr int kPersistent = 512 * 256 + 512 * 4 + 2 * 512 + 64;

int8_t input_data[kMaxIn] __attribute__((aligned(16)));
int8_t output_data[kMaxOut] __attribute__((aligned(16)));
int8_t filter_data[kMaxFilter] __attribute__((aligned(16)));
int32_t bias_data[kMaxCh] __attribute__((aligned(16)));
int32_t multiplier[kMaxCh] __attribute__((aligned(16)));
int32_t shift[kMaxCh] __attribute__((aligned(16)));
uint8_t persistent_buf[kPersistent] __attribute__((aligned(16)));

uint32_t rng = 0x1234567u;
uint32_t Rand() {
  rng = rng * 1664525u + 1013904223u;
  return rng;
}

uint32_t Fnv(const int8_t *p, int n) {
  uint32_t h = 2166136261u;
  for (int i = 0; i < n; ++i) h = (h ^ static_cast<uint8_t>(p[i])) * 16777619u;
  return h;
}

struct Result {
  uint32_t cycles;
  uint32_t checksum;
  uint32_t mode;
};

Result RunLayer(int h, int w, int in_d, int out_d) {
  const int in_size  = h * w * in_d;
  const int out_size = h * w * out_d;
  for (int i = 0; i < in_size; ++i) input_data[i] = static_cast<int8_t>(Rand() >> 24);
  for (int i = 0; i < out_d * in_d; ++i) filter_data[i] = static_cast<int8_t>(Rand() >> 24);
  for (int i = 0; i < out_d; ++i) {
    bias_data[i]  = static_cast<int32_t>(Rand() % 8001) - 4000;
    multiplier[i] = 0x40000000 + static_cast<int32_t>(Rand() % 0x3fffffff);
    shift[i]      = -static_cast<int32_t>(Rand() % 6) - 7;
  }
  tflite::ConvParams params{};
  params.stride_width             = 1;
  params.stride_height            = 1;
  params.dilation_width_factor    = 1;
  params.dilation_height_factor   = 1;
  params.input_offset             = 128;
  params.output_offset            = -128;
  params.quantized_activation_min = -128;
  params.quantized_activation_max = 127;
  const int32_t in_dims[4]  = {1, h, w, in_d};
  const int32_t flt_dims[4] = {out_d, 1, 1, in_d};
  const int32_t out_dims[4] = {1, h, w, out_d};
  const tflite::RuntimeShape in_shape(4, in_dims), flt_shape(4, flt_dims), out_shape(4, out_dims);
  const ConvVmeWeights weights =
      ConvVmePrepare(params, shift, flt_shape, filter_data, bias_data, persistent_buf);
  memset(output_data, 0, out_size);
  VmeTilePlan plan{};
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  const bool ok     = ConvPerChannelVmeTiledWithBudget(
      params, weights, multiplier, in_shape, input_data, out_shape, output_data,
      coralnpu_v2::opt::litert_micro::kTileArenaBytes, &plan);
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return Result{t1 - t0, ok ? Fnv(output_data, out_size) : 0u, static_cast<uint32_t>(plan.mode)};
}

}  // namespace

extern "C" {
volatile uint32_t done         = 0;
volatile uint32_t l8_cycles    = 0;
volatile uint32_t l8_checksum  = 0;
volatile uint32_t l8_mode      = 0;
volatile uint32_t l12_cycles   = 0;
volatile uint32_t l12_checksum = 0;
volatile uint32_t l12_mode     = 0;
}

int main() {
  const Result l8 = RunLayer(28, 28, 128, 256);
  l8_cycles       = l8.cycles;
  l8_checksum     = l8.checksum;
  l8_mode         = l8.mode;
  const Result l12 = RunLayer(14, 14, 256, 512);
  l12_cycles       = l12.cycles;
  l12_checksum     = l12.checksum;
  l12_mode         = l12.mode;
  done             = 1;
  return 0;
}
