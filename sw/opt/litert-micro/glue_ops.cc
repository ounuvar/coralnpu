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

#include "sw/opt/litert-micro/glue_ops.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "sw/opt/litert-micro/dma_tile.h"
#include "sw/opt/litert-micro/row_tiled_core.h"
#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/c/common.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/tensor_ctypes.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/quantize.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/micro_utils.h"

namespace coralnpu_v2::opt::litert_micro {
namespace {

constexpr uint32_t kGlueChainCopies = 4;
constexpr uint32_t kGlueChainBytes  = CopyChain::StorageBytes(kGlueChainCopies);

constexpr uint32_t AlignUp32(uint32_t x) { return (x + 31u) & ~31u; }

TfLiteStatus EvalQuantizeOpt(TfLiteContext *context, TfLiteNode *node) {
  auto *data                    = static_cast<tflite::OpDataQuantizeReference *>(node->user_data);
  const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, 0);
  TfLiteEvalTensor *output      = tflite::micro::GetEvalOutput(context, node, 0);

  const bool same_scale =
      (data->requantize_output_multiplier == (1 << 30) && data->requantize_output_shift == 1);
  const bool uint8_to_int8 = (input->type == kTfLiteUInt8 && output->type == kTfLiteInt8 &&
                              (data->input_zero_point - data->quantization_params.zero_point) == 128);
  const bool int8_to_uint8 =
      (input->type == kTfLiteInt8 && output->type == kTfLiteUInt8 &&
       (data->input_zero_point - data->quantization_params.zero_point) == -128);

  if (!same_scale || (!uint8_to_int8 && !int8_to_uint8)) {
    return tflite::EvalQuantizeReference(context, node);
  }

  const size_t size = tflite::ElementCount(*input->dims);
  if (size < 64) {
    return tflite::EvalQuantizeReference(context, node);
  }

  const uint32_t buf_off = AlignUp32(kGlueChainBytes);
  if (kTileArenaBytes <= buf_off + 64u) {
    return tflite::EvalQuantizeReference(context, node);
  }
  const size_t max_chunk = static_cast<size_t>((kTileArenaBytes - buf_off) & ~31u);

  const uint8_t *src  = reinterpret_cast<const uint8_t *>(input->data.raw);
  uint8_t *dst        = reinterpret_cast<uint8_t *>(output->data.raw);
  uint8_t *const base = TileArena();
  uint8_t *const buf  = base + buf_off;

  CopyChain chain;
  chain.Init(base, kGlueChainCopies);
  DrainOnExit drain(chain);

  size_t offset = 0;
  while (offset < size) {
    const size_t chunk = std::min(max_chunk, size - offset);
    chain.Clear();
    if (!chain.Add(src + offset, buf, static_cast<uint32_t>(chunk)) || !chain.Run()) {
      return tflite::EvalQuantizeReference(context, node);
    }

    size_t i = 0;
    while (i < chunk) {
      const size_t vl  = __riscv_vsetvl_e8m8(chunk - i);
      vuint8m8_t v     = __riscv_vle8_v_u8m8(buf + i, vl);
      vuint8m8_t v_out = __riscv_vxor_vx_u8m8(v, 0x80u, vl);
      __riscv_vse8_v_u8m8(buf + i, v_out, vl);
      i += vl;
    }

    chain.Clear();
    if (!chain.Add(buf, dst + offset, static_cast<uint32_t>(chunk)) || !chain.Run()) {
      return tflite::EvalQuantizeReference(context, node);
    }
    offset += chunk;
  }

  return kTfLiteOk;
}

TfLiteStatus EvalMeanOpt(TfLiteContext *context, TfLiteNode *node) {
  auto *op_data                 = static_cast<tflite::OpDataReduce *>(node->user_data);
  const TfLiteEvalTensor *input = tflite::micro::GetEvalInput(context, node, 0);
  const TfLiteEvalTensor *axis  = tflite::micro::GetEvalInput(context, node, 1);
  TfLiteEvalTensor *output      = tflite::micro::GetEvalOutput(context, node, 0);

  if (input->type != kTfLiteInt8 || output->type != kTfLiteInt8 || input->dims->size != 4) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }

  const int num_axis = static_cast<int>(tflite::ElementCount(*axis->dims));
  if (num_axis != 2) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }
  const int *axis_data = tflite::micro::GetTensorData<int>(axis);
  int a0               = axis_data[0] < 0 ? axis_data[0] + 4 : axis_data[0];
  int a1               = axis_data[1] < 0 ? axis_data[1] + 4 : axis_data[1];
  const bool spatial   = (a0 == 1 && a1 == 2) || (a0 == 2 && a1 == 1);

  const int batch      = input->dims->data[0];
  const int in_h       = input->dims->data[1];
  const int in_w       = input->dims->data[2];
  const int channels   = input->dims->data[3];
  const int out_elems  = static_cast<int>(tflite::ElementCount(*output->dims));
  const int num_pixels = in_h * in_w;

  if (!spatial || batch != 1 || num_pixels <= 0 || channels <= 0 || out_elems != channels) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }

  const uint32_t in_bytes  = static_cast<uint32_t>(num_pixels * channels);
  const uint32_t out_bytes = static_cast<uint32_t>(channels);
  const uint32_t in_off    = AlignUp32(kGlueChainBytes);
  const uint32_t out_off   = AlignUp32(in_off + in_bytes);
  if (out_off + out_bytes > kTileArenaBytes) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }

  uint8_t *const base       = TileArena();
  int8_t *const dtcm_in     = reinterpret_cast<int8_t *>(base + in_off);
  int8_t *const dtcm_out    = reinterpret_cast<int8_t *>(base + out_off);
  const int8_t *const src   = tflite::micro::GetTensorData<int8_t>(input);
  int8_t *const dst         = tflite::micro::GetTensorData<int8_t>(output);

  CopyChain chain;
  chain.Init(base, kGlueChainCopies);
  DrainOnExit drain(chain);

  chain.Clear();
  if (!chain.Add(src, dtcm_in, in_bytes) || !chain.Run()) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }

  // Match tflite::reference_ops::QuantizedMeanOrSum rescaling verbatim.
  const int64_t n = static_cast<int64_t>(num_pixels);
  int shift       = 63 - tflite::CountLeadingZeros(static_cast<uint64_t>(n));
  shift           = std::min(shift, 32);
  shift           = std::min(shift, 31 + op_data->shift);
  const int32_t mult =
      static_cast<int32_t>((static_cast<int64_t>(op_data->multiplier) << shift) / n);
  const int out_shift      = op_data->shift - shift;
  const int32_t init_bias  = -op_data->input_zp * num_pixels;
  const int32_t output_zp  = op_data->output_zp;

  int32_t acc_buf[16];
  int c = 0;
  while (c < channels) {
    const size_t vl = __riscv_vsetvl_e32m4(static_cast<size_t>(channels - c));
    vint32m4_t acc  = __riscv_vmv_v_x_i32m4(init_bias, vl);
    const int8_t *p = dtcm_in + c;
    for (int pix = 0; pix < num_pixels; ++pix, p += channels) {
      vint8m1_t v8   = __riscv_vle8_v_i8m1(p, vl);
      vint32m4_t v32 = __riscv_vsext_vf4_i32m4(v8, vl);
      acc            = __riscv_vadd_vv_i32m4(acc, v32, vl);
    }
    __riscv_vse32_v_i32m4(acc_buf, acc, vl);
    for (size_t j = 0; j < vl; ++j) {
      int32_t val     = tflite::MultiplyByQuantizedMultiplier(acc_buf[j], mult, out_shift) + output_zp;
      val             = std::min<int32_t>(std::max<int32_t>(val, -128), 127);
      dtcm_out[c + j] = static_cast<int8_t>(val);
    }
    c += static_cast<int>(vl);
  }

  chain.Clear();
  if (!chain.Add(dtcm_out, dst, out_bytes) || !chain.Run()) {
    return tflite::EvalMeanHelper(context, node, op_data);
  }

  return kTfLiteOk;
}

}  // namespace

TFLMRegistration Register_QUANTIZE() {
  TFLMRegistration reg = tflite::Register_QUANTIZE();
  reg.invoke           = EvalQuantizeOpt;
  return reg;
}

TFLMRegistration Register_MEAN() {
  TFLMRegistration reg = tflite::Register_MEAN();
  reg.invoke           = EvalMeanOpt;
  return reg;
}

}  // namespace coralnpu_v2::opt::litert_micro
