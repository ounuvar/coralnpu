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

// Scalar reference model for the quad-widening INT8xINT8->INT32 MAC
// instruction (idea 3, issue #10): vqmacc.vv.
//
// Encoding: opcode = 0x57 (OP-V), funct3 = 0b010 (OPMVV), funct6 = 0b111001.
//   .insn r 0x57, 0x2, 0x73, vd, vs1, vs2   (unmasked, vm=1)
//
// SEW must be 32, LMUL in {1, 2, 4, 8}. Source operands vs2 and vs1 have
// EEW=8, EMUL=LMUL/4; destination/accumulator vd has EEW=32, EMUL=LMUL.
// Each active element computes:
//
//   vd[i] = vd[i] + (int32_t)vs2[i] * (int32_t)vs1[i]   (mod 2^32)
//
// where vs2[i] and vs1[i] are signed int8 elements. Does not modify vxsat.

#ifndef SW_OPT_LITERT_MICRO_QMACC_REF_H_
#define SW_OPT_LITERT_MICRO_QMACC_REF_H_

#include <cstdint>

namespace coralnpu_v2::opt::litert_micro {

inline int32_t VqmaccRef(int32_t vd, int8_t vs2, int8_t vs1) {
  const int32_t prod = static_cast<int32_t>(vs2) * static_cast<int32_t>(vs1);
  return static_cast<int32_t>(static_cast<uint32_t>(vd) + static_cast<uint32_t>(prod));
}

}  // namespace coralnpu_v2::opt::litert_micro

#endif  // SW_OPT_LITERT_MICRO_QMACC_REF_H_
