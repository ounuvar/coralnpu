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

// Tiled versus reference VME pointwise conv on npusim: exercises both
// kInputStationary and kPixelTiled modes, single and double buffering,
// multi-chunk channel splits, non-multiple-of-16 pixels/channels, non-multiple-
// of-4 input depths, single-pixel classifier shapes, and batches > 1.
// Runs under both Start-time and Wait-time memcpy backends.

#include <cstdint>
#include <cstring>

#include "sw/opt/litert-micro/conv_vme.h"
#include "sw/opt/litert-micro/vme_tile_plan.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"

using namespace coralnpu_v2::opt::litert_micro::vme;

namespace {

constexpr int kMaxIn   = 32768;
constexpr int kMaxFlt  = 65536;
constexpr int kMaxOut  = 32768;
constexpr int kMaxCh   = 256;
constexpr int kMaxPers = 80000;

uint32_t lcg_state = 918273;
uint32_t Rand() {
  lcg_state = lcg_state * 1664525u + 1013904223u;
  return lcg_state;
}
int8_t RandByte() { return static_cast<int8_t>(Rand() >> 24); }

struct Quant {
  int32_t input_offset, output_offset, act_min, act_max;
};
constexpr Quant kQuants[] = {
    {128, -128, -128, 127},
    {128, -5, -128, 127},
    {0, 11, -100, 60},
    {-9, 42, -128, 127},
};

struct Case {
  int n, h, w, in_d, out_d;
  bool bias;
};
constexpr Case kCases[] = {
    {1, 8, 8, 32, 64, true},    // weight-stationary pixel-tiled (L2-like)
    {1, 6, 7, 48, 64, true},    // non-multiple-of-16 pixels (42)
    {1, 4, 4, 64, 128, true},   // input-stationary double-buffered (L12/14-like)
    {1, 5, 5, 64, 144, false},  // input-stationary non-multiple-of-16 pixels (25), no bias
    {1, 3, 5, 29, 73, true},    // odd K (29), odd N (73), odd P (15)
    {1, 1, 1, 128, 137, true},  // single-pixel classifier (L27-like), odd N
    {2, 4, 5, 32, 80, true},    // batch of 2 (40 pixels)
    {1, 7, 7, 32, 128, true},   // 49 pixels (L24/26-like)
};

// Budgets cover tiny (untiled), small (single/multi-chunk pixel-tiled), and
// medium (double-buffered input-stationary and weight-stationary).
constexpr uint32_t kBudgets[] = {2048, 4096, 8192, 12288, 16384, 24576};

int8_t input_data[kMaxIn] __attribute__((aligned(16)));
int8_t filter_data[kMaxFlt] __attribute__((aligned(16)));
int32_t bias_data[kMaxCh] __attribute__((aligned(16)));
int32_t multiplier[kMaxCh] __attribute__((aligned(16)));
int32_t shift[kMaxCh] __attribute__((aligned(16)));
int8_t out_ref[kMaxOut] __attribute__((aligned(16)));
int8_t out_tiled[kMaxOut + 256] __attribute__((aligned(16)));
uint8_t persistent_buf[kMaxPers] __attribute__((aligned(16)));

}  // namespace

extern "C" {
#define RESULT(name) volatile int32_t name __attribute__((used, retain, aligned(16))) = 0
RESULT(done);
RESULT(cases_run);
RESULT(cases_tiled);
RESULT(cases_not_tiled);
RESULT(cases_input_stat);
RESULT(cases_pixel_tiled);
RESULT(cases_double_buffer);
RESULT(cases_single_buffer);
RESULT(cases_multi_chunk);
RESULT(guard_violations);
RESULT(plan_failures);
RESULT(first_failure);
RESULT(mismatches);
RESULT(plus_one_ties);
RESULT(mismatch_cases);
RESULT(mismatch_budgets);
RESULT(selftest_detected);
}

int main() {
  int case_index = 0;
  for (const Case &c : kCases) {
    const Quant &q = kQuants[case_index % (sizeof(kQuants) / sizeof(kQuants[0]))];
    ++case_index;
    const int in_size  = c.n * c.h * c.w * c.in_d;
    const int flt_size = c.out_d * c.in_d;
    const int out_size = c.n * c.h * c.w * c.out_d;

    for (int i = 0; i < in_size; ++i)
      input_data[i] = RandByte();
    for (int i = 0; i < flt_size; ++i)
      filter_data[i] = RandByte();
    for (int i = 0; i < c.out_d; ++i) {
      bias_data[i]  = static_cast<int32_t>(Rand() % 8001) - 4000;
      multiplier[i] = 0x40000000 + static_cast<int32_t>(Rand() % 0x3fffffff);
      shift[i]      = -static_cast<int32_t>(Rand() % 6) - 4;
    }

    tflite::ConvParams params{};
    params.stride_width             = 1;
    params.stride_height            = 1;
    params.dilation_width_factor    = 1;
    params.dilation_height_factor   = 1;
    params.padding_values.width     = 0;
    params.padding_values.height    = 0;
    params.input_offset             = q.input_offset;
    params.weights_offset           = 0;
    params.output_offset            = q.output_offset;
    params.quantized_activation_min = q.act_min;
    params.quantized_activation_max = q.act_max;

    const int32_t in_dims[4]   = {c.n, c.h, c.w, c.in_d};
    const int32_t flt_dims[4]  = {c.out_d, 1, 1, c.in_d};
    const int32_t out_dims[4]  = {c.n, c.h, c.w, c.out_d};
    const int32_t bias_dims[1] = {c.out_d};
    const tflite::RuntimeShape in_shape(4, in_dims), flt_shape(4, flt_dims), out_shape(4, out_dims),
        bias_shape(1, bias_dims);
    const int32_t *bias = c.bias ? bias_data : nullptr;

    memset(out_ref, 0x5A, sizeof(out_ref));
    tflite::reference_integer_ops::ConvPerChannel(params, multiplier, shift, in_shape, input_data,
                                                  flt_shape, filter_data, bias_shape, bias,
                                                  out_shape, out_ref);

    const ConvVmeWeights weights =
        ConvVmePrepare(params, shift, flt_shape, filter_data, bias, persistent_buf);

    int budget_index = -1;
    for (uint32_t budget : kBudgets) {
      ++budget_index;
      ++cases_run;
      memset(out_tiled, 0xA5, sizeof(out_tiled));
      VmeTilePlan plan{};
      const bool tiled = ConvPerChannelVmeTiledWithBudget(
          params, weights, multiplier, in_shape, input_data, out_shape, out_tiled, budget, &plan);
      if (!tiled) {
        ++cases_not_tiled;
        if (plan.mode != VmeTileMode::kNone) {
          if (!plan_failures)
            first_failure = (case_index - 1) * 16 + budget_index + 1;
          ++plan_failures;
        }
        continue;
      }
      ++cases_tiled;
      for (int i = out_size; i < out_size + 256; ++i) {
        if (out_tiled[i] != static_cast<int8_t>(0xA5)) {
          ++guard_violations;
          break;
        }
      }
      if (plan.mode == VmeTileMode::kInputStationary)
        ++cases_input_stat;
      else if (plan.mode == VmeTileMode::kPixelTiled)
        ++cases_pixel_tiled;
      if (plan.double_buffer)
        ++cases_double_buffer;
      else
        ++cases_single_buffer;
      if (plan.num_chunks > 1)
        ++cases_multi_chunk;

      bool bad = false;
      for (int i = 0; i < out_size; ++i) {
        const int d = static_cast<int>(out_tiled[i]) - static_cast<int>(out_ref[i]);
        if (d == 1) {
          // Only #23 rounding ties (+1) may differ when fused_requant and tflite_ties are off.
          ++plus_one_ties;
        } else if (d != 0) {
          bad = true;
        }
      }
      if (bad) {
        ++mismatches;
        mismatch_cases   = mismatch_cases | (1 << (case_index - 1));
        mismatch_budgets = mismatch_budgets | (1 << budget_index);
      }

      if (!selftest_detected) {
        out_tiled[out_size - 1] = static_cast<int8_t>(out_tiled[out_size - 1] ^ 2);
        if (out_tiled[out_size - 1] != out_ref[out_size - 1])
          selftest_detected = 1;
      }
    }
  }
  done = 1;
  return 0;
}
