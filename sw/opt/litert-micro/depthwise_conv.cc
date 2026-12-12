// Copyright 2025 Google LLC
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

#include "sw/opt/litert-micro/depthwise_conv.h"

#include <riscv_vector.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "sw/opt/litert-micro/accumulator_util.h"
#include "sw/opt/litert-micro/memory_util.h"
#include "sw/opt/litert-micro/row_tiled_core.h"
#include "sw/opt/rvv_opt.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/kernel_util.h"

#ifdef USE_TFLM_COMPRESSION
#error "USE_TFLM_COMPRESSION is not supported"
#endif  // USE_TFLM_COMPRESSION

namespace coralnpu_v2::opt::litert_micro {

using tflite::DepthwiseParams;
using tflite::kDepthwiseConvBiasTensor;
using tflite::kDepthwiseConvInputTensor;
using tflite::kDepthwiseConvOutputTensor;
using tflite::kDepthwiseConvWeightsTensor;
using tflite::NumInputs;
using tflite::OpDataConv;
using tflite::RuntimeShape;
using tflite::micro::GetEvalInput;
using tflite::micro::GetEvalOutput;
using tflite::micro::GetOptionalTensorData;
using tflite::micro::GetTensorData;
using tflite::micro::GetTensorShape;

namespace {
// TODO(davidgao): move away?
inline int idiv_ceil(int x, int y) { return (x + y - 1) / y; }

void DepthwiseConvPerChannelPatch(const DepthwiseParams &params, const int32_t *output_multiplier,
                                  const uint8_t *shift_left, const uint8_t *shift_right,
                                  const RuntimeShape &in_shape, const int8_t *in_data,
                                  const RuntimeShape &f_shape, const int8_t *f_data,
                                  const RuntimeShape &bias_shape, const int32_t *bias_data,
                                  const RuntimeShape &out_shape, int8_t *out_data, int out_y_st,
                                  int out_y_ed, int out_x_st, int out_x_ed, int32_t *accs) {
  // Get parameters.
  const int stride_w                 = params.stride_width;
  const int stride_h                 = params.stride_height;
  const int dilation_w               = params.dilation_width_factor;
  const int dilation_h               = params.dilation_height_factor;
  const int pad_w                    = params.padding_values.width;
  const int pad_h                    = params.padding_values.height;
  const int depth_multiplier         = params.depth_multiplier;
  const int32_t output_offset        = params.output_offset;
  const int8_t output_activation_min = params.quantized_activation_min;
  const int8_t output_activation_max = params.quantized_activation_max;
  const int16_t input_offset         = params.input_offset;

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  const int batches = MatchingDim(in_shape, 0, out_shape, 0);
  const int out_d   = MatchingDim(f_shape, 3, out_shape, 3);
  const int in_h    = in_shape.Dims(1);
  const int in_w    = in_shape.Dims(2);
  const int in_d    = in_shape.Dims(3);
  const int f_h     = f_shape.Dims(1);
  const int f_w     = f_shape.Dims(2);

  for (int batch = 0; batch < batches; ++batch) {
    for (int out_y = out_y_st; out_y < out_y_ed; ++out_y) {
      const int in_y_orig = (out_y * stride_h) - pad_h;
      const int f_y_st    = idiv_ceil(std::max(0, -in_y_orig), dilation_h);
      const int f_y_ed    = std::min(f_h, idiv_ceil(in_h - in_y_orig, dilation_h));
      // Accumulators are at this scope.
      for (int out_x = out_x_st; out_x < out_x_ed; ++out_x) {
        const int in_x_orig   = (out_x * stride_w) - pad_w;
        const int f_x_st      = idiv_ceil(std::max(0, -in_x_orig), dilation_w);
        const int f_x_ed      = std::min(f_w, idiv_ceil(in_w - in_x_orig, dilation_w));
        const int in_index_o2 = Offset(in_shape, batch, in_y_orig + dilation_h * f_y_st,
                                       in_x_orig + dilation_w * f_x_st, 0);
        int in_ch             = 0;
        size_t in_ch_rem      = in_d;
        // TODO(davidgao): Consider moving this loop out. This could allow
        // systems with cache to reduce filter access cost.
        while (in_ch_rem > 0) {
          // Scalable with vlmax.
          const size_t vl = __riscv_vsetvl_e32m8(in_ch_rem);
          for (int m = 0; m < depth_multiplier; ++m) {
            const int out_ch = m + in_ch * depth_multiplier;
            // Initialize ACC
            vint32m8_t acc = __riscv_vmv_v_x_i32m8(0, vl);
            // This pair of ugly for loops are just doing scalar optimization
            // work for the compiler...
            for (int f_y = f_y_st, in_index_o1 = in_index_o2 + in_ch,
                     f_index_o1 = Offset(f_shape, 0, f_y_st, f_x_st, out_ch);
                 f_y < f_y_ed;
                 ++f_y, in_index_o1 += dilation_h * in_w * in_d, f_index_o1 += f_w * out_d) {
              for (int f_x = f_x_st, in_index_inner = in_index_o1, f_index_inner = f_index_o1;
                   f_x < f_x_ed;
                   ++f_x, in_index_inner += dilation_w * in_d, f_index_inner += out_d) {
                const vint8m2_t in_val8 = __riscv_vle8_v_i8m2(&in_data[in_index_inner], vl);
                const vint8m2_t f_val8  = __riscv_vlse8_v_i8m2(
                    &f_data[f_index_inner], sizeof(int8_t) * depth_multiplier, vl);
                vint16m4_t in_val16           = __riscv_vsext_vf2_i16m4(in_val8, vl);
                const vint16m4_t filter_val16 = __riscv_vsext_vf2_i16m4(f_val8, vl);
                // Input offset is applied.
                // Ref kernel does not apply filter offset.
                in_val16 = __riscv_vadd_vx_i16m4(in_val16, input_offset, vl);
                // Multiply-accumulate
                acc = __riscv_vwmacc_vv_i32m8(acc, in_val16, filter_val16, vl);
              }
            }
            // Spill accumulators and postprocess later.
            __riscv_vsse32_v_i32m8(&accs[(out_x - out_x_st) * out_d + out_ch],
                                   sizeof(int32_t) * depth_multiplier, acc, vl);
          }
          in_ch += vl;
          in_ch_rem -= vl;
        }
      }

      PostprocessAcc(accs, bias_data, shift_left, output_multiplier, shift_right, output_offset,
                     output_activation_min, output_activation_max,
                     &out_data[Offset(out_shape, batch, out_y, out_x_st, 0)],
                     /*out_w=*/out_x_ed - out_x_st, /*out_d=*/out_d);
    }
  }
}

void DepthwiseConvPerChannelPatchCenter3x3Reuse6(
    const DepthwiseParams &params, const int32_t *output_multiplier, const uint8_t *shift_left,
    const uint8_t *shift_right, const RuntimeShape &in_shape, const int8_t *in_data,
    const RuntimeShape &f_shape, const int8_t *f_data, const RuntimeShape &bias_shape,
    const int32_t *bias_data, const RuntimeShape &out_shape, int8_t *out_data, int out_y_st,
    int out_y_ed, int out_x_st, int out_x_ed, int32_t *accs) {
  // Get parameters.
  const int stride_w                 = params.stride_width;
  const int stride_h                 = params.stride_height;
  const int dilation_w               = params.dilation_width_factor;
  const int dilation_h               = params.dilation_height_factor;
  const int pad_w                    = params.padding_values.width;
  const int pad_h                    = params.padding_values.height;
  const int depth_multiplier         = params.depth_multiplier;
  const int32_t output_offset        = params.output_offset;
  const int8_t output_activation_min = params.quantized_activation_min;
  const int8_t output_activation_max = params.quantized_activation_max;
  const int16_t input_offset         = params.input_offset;

  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);
  TFLITE_DCHECK_LE(stride_w, dilation_w);

  const int batches = MatchingDim(in_shape, 0, out_shape, 0);
  const int out_d   = MatchingDim(f_shape, 3, out_shape, 3);
  // const int in_h = in_shape.Dims(1);
  // const int in_w = in_shape.Dims(2);
  const int in_d = in_shape.Dims(3);
  // const int f_h = f_shape.Dims(1);
  // const int f_w = f_shape.Dims(2);
  const int out_patch_h      = out_y_ed - out_y_st;
  const int out_patch_w      = out_x_ed - out_x_st;
  const int32_t acc_shape_[] = {1, out_patch_h, out_patch_w, out_d};
  const tflite::RuntimeShape acc_shape(4, acc_shape_);

  for (int batch = 0; batch < batches; ++batch) {
    // Accumulators in memory are at this scope.
    int in_ch        = 0;
    size_t in_ch_rem = in_d;
    while (in_ch_rem > 0) {
      // Scalable with vlmax.
      const size_t vl = __riscv_vsetvl_e32m4(in_ch_rem);
      for (int m = 0; m < depth_multiplier; ++m) {
        const int out_ch = m + in_ch * depth_multiplier;
        // Load filter
        const vint8m1_t f00_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 0, 0, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f01_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 0, 1, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f02_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 0, 2, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f10_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 1, 0, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f11_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 1, 1, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f12_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 1, 2, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f20_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 2, 0, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f21_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 2, 1, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        const vint8m1_t f22_v8 = __riscv_vlse8_v_i8m1(&f_data[Offset(f_shape, 0, 2, 2, out_ch)],
                                                      sizeof(int8_t) * depth_multiplier, vl);
        for (int out_y = out_y_st; out_y < out_y_ed; ++out_y) {
          const int in_y_orig = (out_y * stride_h) - pad_h;

          int out_x     = out_x_st;
          int in_x_orig = (out_x * stride_w) - pad_w;
          vint8m1_t in00_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 0 * dilation_h,
                                                  in_x_orig + 0 * dilation_w, in_ch)],
                                  vl);
          vint8m1_t in01_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 0 * dilation_h,
                                                  in_x_orig + 1 * dilation_w, in_ch)],
                                  vl);
          vint8m1_t in10_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 1 * dilation_h,
                                                  in_x_orig + 0 * dilation_w, in_ch)],
                                  vl);
          vint8m1_t in11_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 1 * dilation_h,
                                                  in_x_orig + 1 * dilation_w, in_ch)],
                                  vl);
          vint8m1_t in20_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 2 * dilation_h,
                                                  in_x_orig + 0 * dilation_w, in_ch)],
                                  vl);
          vint8m1_t in21_v8 =
              __riscv_vle8_v_i8m1(&in_data[Offset(in_shape, batch, in_y_orig + 2 * dilation_h,
                                                  in_x_orig + 1 * dilation_w, in_ch)],
                                  vl);
          const int8_t *in_ptr0 = &in_data[Offset(in_shape, batch, in_y_orig + 0 * dilation_h,
                                                  in_x_orig + 2 * dilation_w, in_ch)];
          const int8_t *in_ptr1 = &in_data[Offset(in_shape, batch, in_y_orig + 1 * dilation_h,
                                                  in_x_orig + 2 * dilation_w, in_ch)];
          const int8_t *in_ptr2 = &in_data[Offset(in_shape, batch, in_y_orig + 2 * dilation_h,
                                                  in_x_orig + 2 * dilation_w, in_ch)];
          while (out_x < out_x_ed) {
            // Initialize ACC
            vint32m4_t acc;
            // Fighting the compiler who wants to save a reg of 0s
            asm volatile(
                "vsetvli zero, %[vl], e32, m4, ta, ma;"
                "vmv.v.i %[acc], 0;"
                : [acc] "=vr"(acc)
                : [vl] "r"(vl)
                : "vl", "vtype");
            // Load and process input
            {
              // Row 0
              asm("vsetvli zero, %[vl], e16, m2, ta, ma;"
                  "vsext.vf2 v2, %[in0_v8];"
                  "vle8.v v1, %[in_ptr];"  // in2_v8
                  "vsext.vf2 v4, %[f0_v8];"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v6, %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vadd.vx v6, v6, %[in_offset];"
                  "vsext.vf2 v4, %[f1_v8];"
                  "vsext.vf2 v2, v1;"  // Moved
                  "vwmacc.vv %[acc], v6, v4;"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v4, %[f2_v8];"
                  "vmv1r.v %[in0_v8], %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vmv1r.v %[in1_v8], v1;"
                  : [acc] "+vr"(acc), [in0_v8] "+vr"(in00_v8), [in1_v8] "+vr"(in01_v8)
                  : [f0_v8] "vr"(f00_v8), [f1_v8] "vr"(f01_v8), [f2_v8] "vr"(f02_v8),
                    [in_offset] "r"(input_offset), [in_ptr] "A"(*in_ptr0), [vl] "r"(vl)
                  : "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype");
            }
            {
              // Row 1
              asm("vsetvli zero, %[vl], e16, m2, ta, ma;"
                  "vsext.vf2 v2, %[in0_v8];"
                  "vle8.v v1, %[in_ptr];"  // in2_v8
                  "vsext.vf2 v4, %[f0_v8];"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v6, %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vadd.vx v6, v6, %[in_offset];"
                  "vsext.vf2 v4, %[f1_v8];"
                  "vsext.vf2 v2, v1;"  // Moved
                  "vwmacc.vv %[acc], v6, v4;"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v4, %[f2_v8];"
                  "vmv1r.v %[in0_v8], %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vmv1r.v %[in1_v8], v1;"
                  : [acc] "+vr"(acc), [in0_v8] "+vr"(in10_v8), [in1_v8] "+vr"(in11_v8)
                  : [f0_v8] "vr"(f10_v8), [f1_v8] "vr"(f11_v8), [f2_v8] "vr"(f12_v8),
                    [in_offset] "r"(input_offset), [in_ptr] "A"(*in_ptr1), [vl] "r"(vl)
                  : "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype");
            }
            {
              // Row 2
              asm("vsetvli zero, %[vl], e16, m2, ta, ma;"
                  "vsext.vf2 v2, %[in0_v8];"
                  "vle8.v v1, %[in_ptr];"  // in2_v8
                  "vsext.vf2 v4, %[f0_v8];"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v6, %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vadd.vx v6, v6, %[in_offset];"
                  "vsext.vf2 v4, %[f1_v8];"
                  "vsext.vf2 v2, v1;"  // Moved
                  "vwmacc.vv %[acc], v6, v4;"
                  "vadd.vx v2, v2, %[in_offset];"
                  "vsext.vf2 v4, %[f2_v8];"
                  "vmv1r.v %[in0_v8], %[in1_v8];"  // Moved
                  "vwmacc.vv %[acc], v2, v4;"
                  "vmv1r.v %[in1_v8], v1;"
                  : [acc] "+vr"(acc), [in0_v8] "+vr"(in20_v8), [in1_v8] "+vr"(in21_v8)
                  : [f0_v8] "vr"(f20_v8), [f1_v8] "vr"(f21_v8), [f2_v8] "vr"(f22_v8),
                    [in_offset] "r"(input_offset), [in_ptr] "A"(*in_ptr2), [vl] "r"(vl)
                  : "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype");
            }
            // Spill accumulators and postprocess later.
            __riscv_vsse32_v_i32m4(
                &accs[Offset(acc_shape, 0, out_y - out_y_st, out_x - out_x_st, out_ch)],
                sizeof(int32_t) * depth_multiplier, acc, vl);
            // End of iteration
            ++out_x;
            in_x_orig += stride_w;
            in_ptr0 += stride_w * in_d;
            in_ptr1 += stride_w * in_d;
            in_ptr2 += stride_w * in_d;
          }
        }
      }
      in_ch += vl;
      in_ch_rem -= vl;
    }

    for (int out_y = out_y_st; out_y < out_y_ed; ++out_y) {
      PostprocessAcc(&accs[Offset(acc_shape, 0, out_y - out_y_st, 0, 0)], bias_data, shift_left,
                     output_multiplier, shift_right, output_offset, output_activation_min,
                     output_activation_max, &out_data[Offset(out_shape, batch, out_y, out_x_st, 0)],
                     /*out_w=*/out_patch_w, /*out_d=*/out_d);
    }
  }
}

// One past the last output index whose filter taps all fall inside an input of size `in`:
// o * stride - pad + (f - 1) * dilation <= in - 1. Can be negative or past the output; the
// caller clamps it.
int CenterEnd(int in, int pad, int f, int dilation, int stride) {
  const int n = in - 1 + pad - (f - 1) * dilation;
  const int q = n >= 0 ? n / stride : -((-n + stride - 1) / stride);  // floor(n / stride)
  return q + 1;
}

#if defined(CORALNPU_QMACC_DEPTHWISE) && defined(CORALNPU_FUSED_REQUANT)
// Idea 3 (#10): 3x3 depthwise conv using vqmacc.vv (quad-widening signed
// int8 x int8 -> int32 MAC at SEW=32, LMUL=4) + in-register vrequant/vrqclamp.
//
// 2-pixel interleaved register map (all 32 vector registers used, zero accumulator spills,
// zero vmv1r.v sliding-window copies, alternating acc0/acc1 to hide MAC RAW latency):
//   v0..v3   : output_multiplier (e32m4)
//   v4..v7   : acc0 — pixel k+0 (e32m4)
//   v8..v11  : acc1 — pixel k+1 (e32m4)
//   v12..v15 : output_shift = shift_left - shift_right (e32m4)
//   v16..v24 : 9 filter taps f00..f22 (e8m1 each)
//   v25..v30 : reused input columns (6 for stride_w=1, 3+3 for stride_w=2)
//   v31      : scratch input load (e8m1)
inline void QmaccBorderPixel(size_t vl, uint32_t clamp, const int32_t *eb, const int8_t *p0,
                             const int8_t *p1, const int8_t *p2, const int8_t *p3, const int8_t *p4,
                             const int8_t *p5, const int8_t *p6, const int8_t *p7, const int8_t *p8,
                             int8_t *out_ptr) {
  asm volatile(
      "vsetvli zero, %[vl], e32, m4, ta, ma\n"
      "vle32.v v4, (%[eb])\n"
      "vle8.v v31, (%[p0])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x16, x31\n"
      "vle8.v v31, (%[p1])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x17, x31\n"
      "vle8.v v31, (%[p2])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x18, x31\n"
      "vle8.v v31, (%[p3])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x19, x31\n"
      "vle8.v v31, (%[p4])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x20, x31\n"
      "vle8.v v31, (%[p5])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x21, x31\n"
      "vle8.v v31, (%[p6])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x22, x31\n"
      "vle8.v v31, (%[p7])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x23, x31\n"
      "vle8.v v31, (%[p8])\n"
      ".insn r 0x57, 0x2, 0x73, x4, x24, x31\n"
      ".insn r 0x57, 0x2, 0x27, x4, x12, x0\n"
      ".insn r 0x57, 0x6, 0x23, x4, %[clamp], x4\n"
      "vsetvli zero, %[vl], e16, m2, ta, ma\n"
      "vnsrl.wi v4, v4, 0\n"
      "vsetvli zero, %[vl], e8, m1, ta, ma\n"
      "vnsrl.wi v4, v4, 0\n"
      "vse8.v v4, (%[out])\n"
      :
      : [vl] "r"(vl), [clamp] "r"(clamp), [eb] "r"(eb), [p0] "r"(p0), [p1] "r"(p1), [p2] "r"(p2),
        [p3] "r"(p3), [p4] "r"(p4), [p5] "r"(p5), [p6] "r"(p6), [p7] "r"(p7), [p8] "r"(p8),
        [out] "r"(out_ptr)
      : "v4", "v5", "v6", "v7", "v31", "memory");
}

void DepthwiseConv3x3Qmacc(const DepthwiseParams &params, const int32_t *output_multiplier,
                           const uint8_t *shift_left, const uint8_t *shift_right,
                           const RuntimeShape &in_shape, const int8_t *in_data,
                           const int8_t *f_local, const int32_t *bias_local,
                           const RuntimeShape &out_shape, int8_t *out_data, int out_y_top,
                           int out_y_bottom, int out_x_left, int out_x_right) {
  if (out_y_top >= out_y_bottom || out_x_left >= out_x_right) return;
  const int stride_w                 = params.stride_width;
  const int stride_h                 = params.stride_height;
  const int pad_w                    = params.padding_values.width;
  const int pad_h                    = params.padding_values.height;
  const int32_t input_offset         = params.input_offset;
  const int32_t output_offset        = params.output_offset;
  const int8_t output_activation_min = params.quantized_activation_min;
  const int8_t output_activation_max = params.quantized_activation_max;

  const int batches = MatchingDim(in_shape, 0, out_shape, 0);
  const int in_h    = in_shape.Dims(1);
  const int in_w    = in_shape.Dims(2);
  const int in_d    = in_shape.Dims(3);
  const int out_h   = out_shape.Dims(1);
  const int out_w   = out_shape.Dims(2);
  const int out_d   = out_shape.Dims(3);

  const uint32_t clamp = (static_cast<uint32_t>(static_cast<uint8_t>(output_activation_max)) << 24) |
                         (static_cast<uint32_t>(static_cast<uint8_t>(output_activation_min)) << 16) |
                         (static_cast<uint32_t>(output_offset) & 0xffff);
  int32_t eff_bias[16] __attribute__((aligned(16)));
  int32_t shift_buf[16] __attribute__((aligned(16)));

  const int in_row_stride  = in_w * in_d;
  const int out_row_stride = out_w * out_d;

  for (int batch = 0; batch < batches; ++batch) {
    const int8_t *in_batch = in_data + batch * in_h * in_row_stride;
    int8_t *out_batch      = out_data + batch * out_h * out_row_stride;

    int ch = 0;
    while (ch < out_d) {
      const size_t vl = __riscv_vsetvl_e32m4(out_d - ch);
      for (size_t i = 0; i < vl; ++i) {
        const int c  = ch + static_cast<int>(i);
        int32_t fsum = 0;
        for (int k = 0; k < 9; ++k) {
          fsum += static_cast<int32_t>(f_local[k * out_d + c]);
        }
        eff_bias[i]  = (bias_local ? bias_local[c] : 0) + input_offset * fsum;
        shift_buf[i] = static_cast<int32_t>(shift_left[c]) - static_cast<int32_t>(shift_right[c]);
      }

      // Load channel-group constants: mult (v0..v3), shift (v12..v15),
      // and 9 filter taps (v16..v24). eff_bias stays in 1-cycle DTCM stack.
      asm volatile(
          "vsetvli zero, %[vl], e32, m4, ta, ma\n"
          "vle32.v v0, (%[mul])\n"
          "vle32.v v12, (%[sh])\n"
          "vle8.v v16, (%[f0])\n"
          "vle8.v v17, (%[f1])\n"
          "vle8.v v18, (%[f2])\n"
          "vle8.v v19, (%[f3])\n"
          "vle8.v v20, (%[f4])\n"
          "vle8.v v21, (%[f5])\n"
          "vle8.v v22, (%[f6])\n"
          "vle8.v v23, (%[f7])\n"
          "vle8.v v24, (%[f8])\n"
          :
          : [vl] "r"(vl), [mul] "r"(&output_multiplier[ch]), [sh] "r"(shift_buf),
            [f0] "r"(&f_local[0 * out_d + ch]), [f1] "r"(&f_local[1 * out_d + ch]),
            [f2] "r"(&f_local[2 * out_d + ch]), [f3] "r"(&f_local[3 * out_d + ch]),
            [f4] "r"(&f_local[4 * out_d + ch]), [f5] "r"(&f_local[5 * out_d + ch]),
            [f6] "r"(&f_local[6 * out_d + ch]), [f7] "r"(&f_local[7 * out_d + ch]),
            [f8] "r"(&f_local[8 * out_d + ch])
          : "v0", "v1", "v2", "v3", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",
            "v21", "v22", "v23", "v24", "memory");

      for (int out_y = out_y_top; out_y < out_y_bottom; ++out_y) {
        if (out_x_left >= out_x_right) continue;

        // Interior [out_x_left, out_x_right)
        const int in_y0       = out_y * stride_h - pad_h;
        const int in_x_start  = out_x_left * stride_w - pad_w;
        const int8_t *row0    = in_batch + (in_y0 + 0) * in_row_stride + in_x_start * in_d + ch;
        const int8_t *row1    = in_batch + (in_y0 + 1) * in_row_stride + in_x_start * in_d + ch;
        const int8_t *row2    = in_batch + (in_y0 + 2) * in_row_stride + in_x_start * in_d + ch;
        int8_t *out_ptr       = out_batch + out_y * out_row_stride + out_x_left * out_d + ch;
        const int interior_w  = out_x_right - out_x_left;

        if (stride_w == 1) {
          // Preload columns 0 and 1 of all 3 rows into v25..v30.
          asm volatile(
              "vsetvli zero, %[vl], e32, m4, ta, ma\n"
              "vle8.v v25, (%[r00])\n"
              "vle8.v v26, (%[r01])\n"
              "vle8.v v27, (%[r10])\n"
              "vle8.v v28, (%[r11])\n"
              "vle8.v v29, (%[r20])\n"
              "vle8.v v30, (%[r21])\n"
              :
              : [vl] "r"(vl), [r00] "r"(row0), [r01] "r"(row0 + in_d), [r10] "r"(row1),
                [r11] "r"(row1 + in_d), [r20] "r"(row2), [r21] "r"(row2 + in_d)
              : "v25", "v26", "v27", "v28", "v29", "v30", "memory");
          const int8_t *p0 = row0 + 2 * in_d;
          const int8_t *p1 = row1 + 2 * in_d;
          const int8_t *p2 = row2 + 2 * in_d;
          int k = 0;
          // 2-pixel interleaved loop: zero vmv1r.v, alternating acc0 (v4..v7) & acc1 (v8..v11).
          for (; k + 1 < interior_w; k += 2) {
            const int8_t *p0b = p0 + in_d;
            const int8_t *p1b = p1 + in_d;
            const int8_t *p2b = p2 + in_d;
            int8_t *out_ptr1  = out_ptr + out_d;
            asm volatile(
                "vsetvli zero, %[vl], e32, m4, ta, ma\n"
                "vle32.v v4, (%[eb])\n"
                "vle32.v v8, (%[eb])\n"
                // Row 0: v25=col0, v26=col1 -> leaves v25=col2, v26=col3
                ".insn r 0x57, 0x2, 0x73, x4, x16, x25\n"
                ".insn r 0x57, 0x2, 0x73, x8, x16, x26\n"
                "vle8.v v25, (%[p0a])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x17, x26\n"
                "vle8.v v26, (%[p0b])\n"
                ".insn r 0x57, 0x2, 0x73, x8, x17, x25\n"
                ".insn r 0x57, 0x2, 0x73, x4, x18, x25\n"
                ".insn r 0x57, 0x2, 0x73, x8, x18, x26\n"
                // Row 1: v27=col0, v28=col1 -> leaves v27=col2, v28=col3
                ".insn r 0x57, 0x2, 0x73, x4, x19, x27\n"
                ".insn r 0x57, 0x2, 0x73, x8, x19, x28\n"
                "vle8.v v27, (%[p1a])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x20, x28\n"
                "vle8.v v28, (%[p1b])\n"
                ".insn r 0x57, 0x2, 0x73, x8, x20, x27\n"
                ".insn r 0x57, 0x2, 0x73, x4, x21, x27\n"
                ".insn r 0x57, 0x2, 0x73, x8, x21, x28\n"
                // Row 2: v29=col0, v30=col1 -> leaves v29=col2, v30=col3
                ".insn r 0x57, 0x2, 0x73, x4, x22, x29\n"
                ".insn r 0x57, 0x2, 0x73, x8, x22, x30\n"
                "vle8.v v29, (%[p2a])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x23, x30\n"
                "vle8.v v30, (%[p2b])\n"
                ".insn r 0x57, 0x2, 0x73, x8, x23, x29\n"
                ".insn r 0x57, 0x2, 0x73, x4, x24, x29\n"
                ".insn r 0x57, 0x2, 0x73, x8, x24, x30\n"
                // Interleaved in-register requantize & store
                ".insn r 0x57, 0x2, 0x27, x4, x12, x0\n"
                ".insn r 0x57, 0x2, 0x27, x8, x12, x0\n"
                ".insn r 0x57, 0x6, 0x23, x4, %[clamp], x4\n"
                ".insn r 0x57, 0x6, 0x23, x8, %[clamp], x8\n"
                "vsetvli zero, %[vl], e16, m2, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vnsrl.wi v8, v8, 0\n"
                "vsetvli zero, %[vl], e8, m1, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vnsrl.wi v8, v8, 0\n"
                "vse8.v v4, (%[out0])\n"
                "vse8.v v8, (%[out1])\n"
                :
                : [vl] "r"(vl), [eb] "r"(eff_bias), [p0a] "r"(p0), [p0b] "r"(p0b), [p1a] "r"(p1),
                  [p1b] "r"(p1b), [p2a] "r"(p2), [p2b] "r"(p2b), [clamp] "r"(clamp),
                  [out0] "r"(out_ptr), [out1] "r"(out_ptr1)
                : "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v25", "v26", "v27", "v28",
                  "v29", "v30", "memory");
            p0 += 2 * in_d;
            p1 += 2 * in_d;
            p2 += 2 * in_d;
            out_ptr += 2 * out_d;
          }
          if (k < interior_w) {
            asm volatile(
                "vsetvli zero, %[vl], e32, m4, ta, ma\n"
                "vle32.v v4, (%[eb])\n"
                "vle8.v v31, (%[p0])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x16, x25\n"
                ".insn r 0x57, 0x2, 0x73, x4, x17, x26\n"
                ".insn r 0x57, 0x2, 0x73, x4, x18, x31\n"
                "vle8.v v31, (%[p1])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x19, x27\n"
                ".insn r 0x57, 0x2, 0x73, x4, x20, x28\n"
                ".insn r 0x57, 0x2, 0x73, x4, x21, x31\n"
                "vle8.v v31, (%[p2])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x22, x29\n"
                ".insn r 0x57, 0x2, 0x73, x4, x23, x30\n"
                ".insn r 0x57, 0x2, 0x73, x4, x24, x31\n"
                ".insn r 0x57, 0x2, 0x27, x4, x12, x0\n"
                ".insn r 0x57, 0x6, 0x23, x4, %[clamp], x4\n"
                "vsetvli zero, %[vl], e16, m2, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vsetvli zero, %[vl], e8, m1, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vse8.v v4, (%[out])\n"
                :
                : [vl] "r"(vl), [eb] "r"(eff_bias), [p0] "r"(p0), [p1] "r"(p1), [p2] "r"(p2),
                  [clamp] "r"(clamp), [out] "r"(out_ptr)
                : "v4", "v5", "v6", "v7", "v31", "memory");
          }
        } else {
          // stride_w == 2: preload column 0 of all 3 rows into v25, v27, v29.
          asm volatile(
              "vsetvli zero, %[vl], e32, m4, ta, ma\n"
              "vle8.v v25, (%[r00])\n"
              "vle8.v v27, (%[r10])\n"
              "vle8.v v29, (%[r20])\n"
              :
              : [vl] "r"(vl), [r00] "r"(row0), [r10] "r"(row1), [r20] "r"(row2)
              : "v25", "v27", "v29", "memory");
          const int8_t *p0 = row0 + in_d;
          const int8_t *p1 = row1 + in_d;
          const int8_t *p2 = row2 + in_d;
          const int step2  = 2 * in_d;
          int k = 0;
          // 2-pixel interleaved stride-2 loop: zero vmv1r.v.
          for (; k + 1 < interior_w; k += 2) {
            const int8_t *q0 = p0;
            const int8_t *q1 = p1;
            const int8_t *q2 = p2;
            int8_t *out_ptr1 = out_ptr + out_d;
            asm volatile(
                "vsetvli zero, %[vl], e32, m4, ta, ma\n"
                "vle32.v v4, (%[eb])\n"
                "vle32.v v8, (%[eb])\n"
                // Row 0: v25=col0; load col1,col2,col3,col4 -> leaves v25=col4
                "vle8.v v26, (%[q0])\n"
                "add %[q0], %[q0], %[id]\n"
                "vle8.v v31, (%[q0])\n"
                "add %[q0], %[q0], %[id]\n"
                ".insn r 0x57, 0x2, 0x73, x4, x16, x25\n"
                ".insn r 0x57, 0x2, 0x73, x8, x16, x31\n"
                ".insn r 0x57, 0x2, 0x73, x4, x17, x26\n"
                "vle8.v v26, (%[q0])\n"
                "add %[q0], %[q0], %[id]\n"
                "vle8.v v25, (%[q0])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x18, x31\n"
                ".insn r 0x57, 0x2, 0x73, x8, x17, x26\n"
                ".insn r 0x57, 0x2, 0x73, x8, x18, x25\n"
                // Row 1: v27=col0 -> leaves v27=col4
                "vle8.v v28, (%[q1])\n"
                "add %[q1], %[q1], %[id]\n"
                "vle8.v v31, (%[q1])\n"
                "add %[q1], %[q1], %[id]\n"
                ".insn r 0x57, 0x2, 0x73, x4, x19, x27\n"
                ".insn r 0x57, 0x2, 0x73, x8, x19, x31\n"
                ".insn r 0x57, 0x2, 0x73, x4, x20, x28\n"
                "vle8.v v28, (%[q1])\n"
                "add %[q1], %[q1], %[id]\n"
                "vle8.v v27, (%[q1])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x21, x31\n"
                ".insn r 0x57, 0x2, 0x73, x8, x20, x28\n"
                ".insn r 0x57, 0x2, 0x73, x8, x21, x27\n"
                // Row 2: v29=col0 -> leaves v29=col4
                "vle8.v v30, (%[q2])\n"
                "add %[q2], %[q2], %[id]\n"
                "vle8.v v31, (%[q2])\n"
                "add %[q2], %[q2], %[id]\n"
                ".insn r 0x57, 0x2, 0x73, x4, x22, x29\n"
                ".insn r 0x57, 0x2, 0x73, x8, x22, x31\n"
                ".insn r 0x57, 0x2, 0x73, x4, x23, x30\n"
                "vle8.v v30, (%[q2])\n"
                "add %[q2], %[q2], %[id]\n"
                "vle8.v v29, (%[q2])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x24, x31\n"
                ".insn r 0x57, 0x2, 0x73, x8, x23, x30\n"
                ".insn r 0x57, 0x2, 0x73, x8, x24, x29\n"
                // Interleaved in-register requantize & store
                ".insn r 0x57, 0x2, 0x27, x4, x12, x0\n"
                ".insn r 0x57, 0x2, 0x27, x8, x12, x0\n"
                ".insn r 0x57, 0x6, 0x23, x4, %[clamp], x4\n"
                ".insn r 0x57, 0x6, 0x23, x8, %[clamp], x8\n"
                "vsetvli zero, %[vl], e16, m2, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vnsrl.wi v8, v8, 0\n"
                "vsetvli zero, %[vl], e8, m1, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vnsrl.wi v8, v8, 0\n"
                "vse8.v v4, (%[out0])\n"
                "vse8.v v8, (%[out1])\n"
                : [q0] "+r"(q0), [q1] "+r"(q1), [q2] "+r"(q2)
                : [vl] "r"(vl), [eb] "r"(eff_bias), [id] "r"(in_d), [clamp] "r"(clamp),
                  [out0] "r"(out_ptr), [out1] "r"(out_ptr1)
                : "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v25", "v26", "v27", "v28",
                  "v29", "v30", "v31", "memory");
            p0 += 2 * step2;
            p1 += 2 * step2;
            p2 += 2 * step2;
            out_ptr += 2 * out_d;
          }
          if (k < interior_w) {
            asm volatile(
                "vsetvli zero, %[vl], e32, m4, ta, ma\n"
                "vle32.v v4, (%[eb])\n"
                "vle8.v v26, (%[p01])\n"
                "vle8.v v31, (%[p02])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x16, x25\n"
                ".insn r 0x57, 0x2, 0x73, x4, x17, x26\n"
                ".insn r 0x57, 0x2, 0x73, x4, x18, x31\n"
                "vle8.v v28, (%[p11])\n"
                "vle8.v v31, (%[p12])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x19, x27\n"
                ".insn r 0x57, 0x2, 0x73, x4, x20, x28\n"
                ".insn r 0x57, 0x2, 0x73, x4, x21, x31\n"
                "vle8.v v30, (%[p21])\n"
                "vle8.v v31, (%[p22])\n"
                ".insn r 0x57, 0x2, 0x73, x4, x22, x29\n"
                ".insn r 0x57, 0x2, 0x73, x4, x23, x30\n"
                ".insn r 0x57, 0x2, 0x73, x4, x24, x31\n"
                ".insn r 0x57, 0x2, 0x27, x4, x12, x0\n"
                ".insn r 0x57, 0x6, 0x23, x4, %[clamp], x4\n"
                "vsetvli zero, %[vl], e16, m2, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vsetvli zero, %[vl], e8, m1, ta, ma\n"
                "vnsrl.wi v4, v4, 0\n"
                "vse8.v v4, (%[out])\n"
                :
                : [vl] "r"(vl), [eb] "r"(eff_bias), [p01] "r"(p0), [p02] "r"(p0 + in_d),
                  [p11] "r"(p1), [p12] "r"(p1 + in_d), [p21] "r"(p2), [p22] "r"(p2 + in_d),
                  [clamp] "r"(clamp), [out] "r"(out_ptr)
                : "v4", "v5", "v6", "v7", "v26", "v28", "v30", "v31", "memory");
          }
        }

      }

      ch += static_cast<int>(vl);
    }
  }
}
#endif  // defined(CORALNPU_QMACC_DEPTHWISE) && defined(CORALNPU_FUSED_REQUANT)
}  // namespace

// The untiled kernel. With `pre_left` and `pre_right` (the shifts already split for vectorization)
// the filter, bias and shifts are used as given, because the row-tiled path (#11) already holds
// them in DTCM; otherwise they are copied and prepared here.
static void DepthwiseConvPerChannelUntiled(
    const DepthwiseParams &params, const int32_t *output_multiplier, const int32_t *output_shift,
    const RuntimeShape &in_shape, const int8_t *in_data, const RuntimeShape &f_shape,
    const int8_t *f_data, const RuntimeShape &bias_shape, const int32_t *bias_data,
    const RuntimeShape &out_shape, int8_t *out_data, int32_t *accs_buf,
    const uint8_t *pre_left = nullptr, const uint8_t *pre_right = nullptr) {
  // Check dimensions of the tensors.
  TFLITE_DCHECK_EQ(in_shape.DimensionsCount(), 4);
  TFLITE_DCHECK_EQ(f_shape.DimensionsCount(), 4);
  TFLITE_DCHECK_EQ(out_shape.DimensionsCount(), 4);

  const int stride_w         = params.stride_width;
  const int stride_h         = params.stride_height;
  const int dilation_w       = params.dilation_width_factor;
  const int dilation_h       = params.dilation_height_factor;
  const int pad_w            = params.padding_values.width;
  const int pad_h            = params.padding_values.height;
  const int depth_multiplier = params.depth_multiplier;

  const int out_h = out_shape.Dims(1);
  const int out_w = out_shape.Dims(2);
  const int out_d = MatchingDim(f_shape, 3, out_shape, 3);
  const int in_d  = in_shape.Dims(3);
  const int f_h   = f_shape.Dims(1);
  const int f_w   = f_shape.Dims(2);

  TFLITE_DCHECK_EQ(out_d, in_d * depth_multiplier);
  TFLITE_DCHECK_EQ(bias_shape.FlatSize(), out_d);

  // Copy filter and bias to dtcm.
  aligned_array<int8_t> f_data_copy;
  aligned_array<int32_t> bias_data_copy;
  aligned_array<uint8_t> shift_left_own, shift_right_own;
  const int8_t *f_local       = f_data;
  const int32_t *bias_local   = bias_data;
  const uint8_t *shift_left_p = pre_left, *shift_right_p = pre_right;
  if (pre_left == nullptr) {
    f_data_copy = make_aligned_array<int8_t>(16, f_shape.FlatSize(), f_data);
    // TODO(davidgao): if allocation fails, don't copy, use orig
    TFLITE_DCHECK_NE(f_data_copy, nullptr);
    f_local = f_data_copy.get();
    if (bias_data) {
      bias_data_copy = make_aligned_array<int32_t>(16, out_d, bias_data);
      // TODO(davidgao): if allocation fails, don't copy, use orig
      TFLITE_DCHECK_NE(bias_data_copy, nullptr);
      bias_local = bias_data_copy.get();
    } else {
      bias_local = nullptr;
    }

    // Shifting from quantization params.
    shift_left_own = make_aligned_array<uint8_t>(16, out_d);
    TFLITE_DCHECK_NE(shift_left_own, nullptr);
    shift_right_own = make_aligned_array<uint8_t>(16, out_d);
    TFLITE_DCHECK_NE(shift_right_own, nullptr);
    PrepareShiftParams(shift_left_own.get(), shift_right_own.get(), output_shift, out_d);
    shift_left_p  = shift_left_own.get();
    shift_right_p = shift_right_own.get();
  }

  // Cut down into sections
  const int out_y_top  = idiv_ceil(pad_h, stride_h);
  const int out_x_left = idiv_ceil(pad_w, stride_w);
  int out_y_bottom     = idiv_ceil(out_h + pad_h - f_h * dilation_h, stride_h);
  int out_x_right      = idiv_ceil(out_w + pad_w - f_w * dilation_w, stride_w);
  // The row-tiled path (#11): end the center section at the last output row (column) whose
  // filter taps all fall inside the input. The formula above works from the output size, which on
  // a tile is unrelated to the input rows it holds: it sent 3 rows of every stride-1 tile and
  // about half of every stride-2 tile to the generic patch, and went negative on tiles with fewer
  // output rows than the filter is tall. Clamped so that no section starts before the previous
  // one ends. The untiled call keeps the upstream bounds, so the default build is unchanged.
  if (pre_left != nullptr) {
    out_y_bottom =
        std::clamp(CenterEnd(in_shape.Dims(1), pad_h, f_h, dilation_h, stride_h), out_y_top, out_h);
    out_x_right = std::clamp(CenterEnd(in_shape.Dims(2), pad_w, f_w, dilation_w, stride_w),
                             out_x_left, out_w);
  }

  // Top
  DepthwiseConvPerChannelPatch(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                               in_data, f_shape, f_local, bias_shape, bias_local, out_shape,
                               out_data, 0, out_y_top, 0, out_w, accs_buf);
  // Middle-left
  DepthwiseConvPerChannelPatch(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                               in_data, f_shape, f_local, bias_shape, bias_local, out_shape,
                               out_data, out_y_top, out_y_bottom, 0, out_x_left, accs_buf);
  // Center
  do {
    if ((f_h == 3) && (f_w == 3)) {
#if defined(CORALNPU_QMACC_DEPTHWISE) && defined(CORALNPU_FUSED_REQUANT)
      if (dilation_h == 1 && dilation_w == 1 && depth_multiplier == 1 &&
          (stride_w == 1 || stride_w == 2) && params.input_offset >= -127 &&
          params.input_offset <= 128) {
        DepthwiseConv3x3Qmacc(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                              in_data, f_local, bias_local, out_shape, out_data, out_y_top,
                              out_y_bottom, out_x_left, out_x_right);
        break;
      }
#endif
      if (stride_w == dilation_w) {
        DepthwiseConvPerChannelPatchCenter3x3Reuse6(
            params, output_multiplier, shift_left_p, shift_right_p, in_shape, in_data, f_shape,
            f_local, bias_shape, bias_local, out_shape, out_data, out_y_top, out_y_bottom,
            out_x_left, out_x_right, accs_buf);
        break;
      }
      // More variations to be added here
    }
    DepthwiseConvPerChannelPatch(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                                 in_data, f_shape, f_local, bias_shape, bias_local, out_shape,
                                 out_data, out_y_top, out_y_bottom, out_x_left, out_x_right,
                                 accs_buf);
  } while (false);
  // Middle-right
  DepthwiseConvPerChannelPatch(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                               in_data, f_shape, f_local, bias_shape, bias_local, out_shape,
                               out_data, out_y_top, out_y_bottom, out_x_right, out_w, accs_buf);
  // Bottom
  DepthwiseConvPerChannelPatch(params, output_multiplier, shift_left_p, shift_right_p, in_shape,
                               in_data, f_shape, f_local, bias_shape, bias_local, out_shape,
                               out_data, out_y_bottom, out_h, 0, out_w, accs_buf);
}

namespace {

// The row geometry of a depthwise conv (dilation 1). False if the layer is not one the row tiler
// handles.
bool DepthwiseRowGeom(const DepthwiseParams &params, const RuntimeShape &in_shape,
                      const RuntimeShape &f_shape, const RuntimeShape &out_shape, RowGeom *geom) {
  if (in_shape.DimensionsCount() != 4 || f_shape.DimensionsCount() != 4 ||
      out_shape.DimensionsCount() != 4) {
    return false;
  }
  if (params.dilation_width_factor != 1 || params.dilation_height_factor != 1)
    return false;
  RowGeom g{};
  g.in_h              = in_shape.Dims(1);
  g.in_w              = in_shape.Dims(2);
  g.in_d              = in_shape.Dims(3);
  g.out_h             = out_shape.Dims(1);
  g.out_w             = out_shape.Dims(2);
  g.out_d             = out_shape.Dims(3);
  g.fh                = f_shape.Dims(1);
  g.fw                = f_shape.Dims(2);
  g.stride_h          = params.stride_height;
  g.pad_h             = params.padding_values.height;
  g.filter_bytes      = g.fh * g.fw * g.out_d;
  g.scratch_row_bytes = g.out_w * g.out_d * static_cast<int>(sizeof(int32_t));
  if (in_shape.Dims(0) != out_shape.Dims(0) || f_shape.Dims(0) != 1 || f_shape.Dims(3) != g.out_d ||
      g.out_d != g.in_d * params.depth_multiplier || g.stride_h < 1 || g.pad_h < 0 || g.in_h < 1) {
    return false;
  }
  *geom = g;
  return true;
}

// Runs a depthwise conv with `plan` (from PlanRowsInArena for the same RowGeom).
bool RunDepthwiseRow(const RowGeom &g, const RowPlan &plan, const DepthwiseParams &params,
                     const int32_t *output_multiplier, const int32_t *output_shift, int batches,
                     const int8_t *in_data, const RuntimeShape &f_shape, const int8_t *f_data,
                     const int32_t *bias_data, int8_t *out_data) {
  RowData d{};
  d.input      = in_data;
  d.output     = out_data;
  d.batches    = batches;
  d.filter     = f_data;
  d.bias       = bias_data;
  d.multiplier = output_multiplier;
  d.shift      = output_shift;
  return RunRowTiled(g, d, plan, [&](const RowTileArgs &a) {
    DepthwiseParams sub        = params;
    sub.padding_values.height  = a.pad_top;
    const int32_t in_dims[4]   = {1, a.in_rows, g.in_w, g.in_d};
    const int32_t out_dims[4]  = {1, a.out_rows, g.out_w, g.out_d};
    const int32_t bias_dims[1] = {g.out_d};
    DepthwiseConvPerChannelUntiled(sub, a.multiplier, a.shift_raw, RuntimeShape(4, in_dims), a.in,
                                   f_shape, a.filter, RuntimeShape(1, bias_dims), a.bias,
                                   RuntimeShape(4, out_dims), a.out, a.scratch, a.shift_left,
                                   a.shift_right);
    return true;
  });
}

}  // namespace

bool DepthwiseRowTiledWithBudget(const DepthwiseParams &params, const int32_t *output_multiplier,
                                 const int32_t *output_shift, const RuntimeShape &in_shape,
                                 const int8_t *in_data, const RuntimeShape &f_shape,
                                 const int8_t *f_data, const int32_t *bias_data,
                                 const RuntimeShape &out_shape, int8_t *out_data, uint32_t budget,
                                 RowPlan *plan_out) {
  RowGeom g{};
  const bool ok      = DepthwiseRowGeom(params, in_shape, f_shape, out_shape, &g);
  const RowPlan plan = ok ? PlanRowsInArena(g, budget, kTileArenaBytes) : RowPlan{};
  if (plan_out)
    *plan_out = plan;
  return ok && RunDepthwiseRow(g, plan, params, output_multiplier, output_shift, in_shape.Dims(0),
                               in_data, f_shape, f_data, bias_data, out_data);
}

LayerTilePlan PlanDepthwiseTiled(const DepthwiseParams &params, const RuntimeShape &in_shape,
                                 const RuntimeShape &f_shape, const RuntimeShape &out_shape) {
  LayerTilePlan p{};
  RowGeom g{};
  if (DepthwiseRowGeom(params, in_shape, f_shape, out_shape, &g)) {
    p.row = PlanRowsInArena(g, CORALNPU_TILE_BUDGET_BYTES, kTileArenaBytes);
    if (p.row.tiled)
      p.kind = LayerTilePlan::kRow;
  }
  return p;
}

void DepthwiseConvPerChannel(const DepthwiseParams &params, const int32_t *output_multiplier,
                             const int32_t *output_shift, const RuntimeShape &in_shape,
                             const int8_t *in_data, const RuntimeShape &f_shape,
                             const int8_t *f_data, const RuntimeShape &bias_shape,
                             const int32_t *bias_data, const RuntimeShape &out_shape,
                             int8_t *out_data, int32_t *accs_buf,
                             [[maybe_unused]] const LayerTilePlan *tile_plan) {
#ifdef CORALNPU_CONV_TILING
  // DMA-tiled path (#11), behind --//sw/opt/litert-micro:conv_tiling. The plan comes from
  // DepthwiseConvPrepare, or is made here for a direct call. Anything not tiled, or a DMA error,
  // continues on the untiled path below.
  const LayerTilePlan plan =
      tile_plan ? *tile_plan : PlanDepthwiseTiled(params, in_shape, f_shape, out_shape);
  RowGeom g{};
  if (plan.kind == LayerTilePlan::kRow &&
      DepthwiseRowGeom(params, in_shape, f_shape, out_shape, &g) &&
      RunDepthwiseRow(g, plan.row, params, output_multiplier, output_shift, in_shape.Dims(0),
                      in_data, f_shape, f_data, bias_data, out_data)) {
    return;
  }
#endif  // CORALNPU_CONV_TILING
  DepthwiseConvPerChannelUntiled(params, output_multiplier, output_shift, in_shape, in_data,
                                 f_shape, f_data, bias_shape, bias_data, out_shape, out_data,
                                 accs_buf);
}

void *DepthwiseConvInit(TfLiteContext *context, const char *buffer, size_t length) {
  TFLITE_DCHECK(context->AllocatePersistentBuffer != nullptr);
  return context->AllocatePersistentBuffer(context, sizeof(OpDataConvCustom));
}

#ifdef CORALNPU_CONV_TILING
// A tensor's shape at Prepare time, for the tile planner.
static RuntimeShape PrepareShape(const TfLiteTensor *t) {
  RuntimeShape s(t->dims->size);
  for (int i = 0; i < t->dims->size; ++i)
    s.SetDim(i, t->dims->data[i]);
  return s;
}
#endif  // CORALNPU_CONV_TILING

TfLiteStatus DepthwiseConvPrepare(TfLiteContext *context, TfLiteNode *node) {
  TF_LITE_ENSURE_OK(context, tflite::DepthwiseConvPrepare(context, node));

  OpDataConvCustom *data              = static_cast<OpDataConvCustom *>(node->user_data);
  tflite::MicroContext *micro_context = tflite::GetMicroContext(context);
  TfLiteTensor *output = micro_context->AllocateTempOutputTensor(node, kDepthwiseConvOutputTensor);
  TF_LITE_ENSURE(context, output != nullptr);

  const int batches       = output->dims->data[0];
  const int output_height = output->dims->data[1];
  const int output_width  = output->dims->data[2];
  const int output_depth  = output->dims->data[3];

  size_t required_bytes = batches * output_height * output_width * output_depth * sizeof(int32_t);

  TF_LITE_ENSURE_STATUS(
      context->RequestScratchBufferInArena(context, required_bytes, &data->accs_buffer_index));

  data->tile_plan = nullptr;
#ifdef CORALNPU_CONV_TILING
  // The DMA tile plan (#11) depends only on the shapes and parameters: plan once here, not on
  // every inference.
  {
    TfLiteTensor *input = micro_context->AllocateTempInputTensor(node, kDepthwiseConvInputTensor);
    TfLiteTensor *filter =
        micro_context->AllocateTempInputTensor(node, kDepthwiseConvWeightsTensor);
    TF_LITE_ENSURE(context, input != nullptr && filter != nullptr);
    auto *plan = static_cast<LayerTilePlan *>(
        context->AllocatePersistentBuffer(context, sizeof(LayerTilePlan)));
    TF_LITE_ENSURE(context, plan != nullptr);
    const auto &builtin = *reinterpret_cast<TfLiteDepthwiseConvParams *>(node->builtin_data);
    *plan = PlanDepthwiseTiled(DepthwiseConvParamsQuantized(builtin, *data), PrepareShape(input),
                               PrepareShape(filter), PrepareShape(output));
    data->tile_plan = plan;
    micro_context->DeallocateTempTfLiteTensor(input);
    micro_context->DeallocateTempTfLiteTensor(filter);
  }
#endif  // CORALNPU_CONV_TILING

  micro_context->DeallocateTempTfLiteTensor(output);

  return kTfLiteOk;
}

TfLiteStatus DepthwiseConvEval(TfLiteContext *context, TfLiteNode *node) {
  TFLITE_DCHECK(node->user_data != nullptr);
  TFLITE_DCHECK(node->builtin_data != nullptr);

  const auto &params = *(reinterpret_cast<TfLiteDepthwiseConvParams *>(node->builtin_data));
  const auto &data   = *(static_cast<const OpDataConvCustom *>(node->user_data));

  int32_t *accs_buf =
      static_cast<int32_t *>(context->GetScratchBuffer(context, data.accs_buffer_index));
  TFLITE_DCHECK_NE(accs_buf, nullptr);

  TfLiteEvalTensor *output       = GetEvalOutput(context, node, kDepthwiseConvOutputTensor);
  const TfLiteEvalTensor *input  = GetEvalInput(context, node, kDepthwiseConvInputTensor);
  const TfLiteEvalTensor *filter = GetEvalInput(context, node, kDepthwiseConvWeightsTensor);
  const TfLiteEvalTensor *bias =
      (NumInputs(node) == 3) ? GetEvalInput(context, node, kDepthwiseConvBiasTensor) : nullptr;

  switch (input->type) {  // Already know in/out types are same.
    case kTfLiteInt8: {
      switch (filter->type) {
        case kTfLiteInt8: {
          DepthwiseConvPerChannel(
              DepthwiseConvParamsQuantized(params, data), data.per_channel_output_multiplier,
              data.per_channel_output_shift, GetTensorShape(input), GetTensorData<int8_t>(input),
              GetTensorShape(filter), GetTensorData<int8_t>(filter), GetTensorShape(bias),
              GetOptionalTensorData<int32_t>(bias), GetTensorShape(output),
              GetTensorData<int8_t>(output), accs_buf, data.tile_plan);
          break;
        }
        default:
          return tflite::Register_DEPTHWISE_CONV_2D().invoke(context, node);
      }
      break;
    }
    default:
      return tflite::Register_DEPTHWISE_CONV_2D().invoke(context, node);
  }
  return kTfLiteOk;
}

TFLMRegistration Register_DEPTHWISE_CONV_2D() {
  auto registration    = tflite::Register_DEPTHWISE_CONV_2D();
  registration.init    = DepthwiseConvInit;
  registration.prepare = DepthwiseConvPrepare;
  registration.invoke  = DepthwiseConvEval;
  return registration;
}

}  // namespace coralnpu_v2::opt::litert_micro
