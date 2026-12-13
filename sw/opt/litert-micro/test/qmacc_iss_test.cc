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

// Tests vqmacc.vv (idea 3, #10) across LMUL=1/2/4/8, partial vl, masking,
// signed extremes (-128 * -128, -128 * 127), and int32 wrapping against the
// scalar golden model VqmaccRef.

#include <riscv_vector.h>

#include <cstdint>

#include "sw/opt/litert-micro/qmacc_ref.h"
#include "sw/utils/utils.h"

using coralnpu_v2::opt::litert_micro::VqmaccRef;

extern "C" {
volatile uint32_t done             = 0;
volatile int32_t checks            = 0;
volatile int32_t lmul1_mismatches  = 0;
volatile int32_t lmul2_mismatches  = 0;
volatile int32_t lmul4_mismatches  = 0;
volatile int32_t lmul8_mismatches  = 0;
volatile int32_t masked_mismatches = 0;
volatile uint32_t vwmacc_cycles    = 0;
volatile uint32_t qmacc_cycles     = 0;
}

namespace {

int8_t kA[32] __attribute__((aligned(16))) = {
    -128, -128, 127, -128, 0,  1, -1, 42, -55, 100, -100, 127, -127, 64, -64, 33,
    -33,  17,   -17, 126,  -2, 3, -4, 5,  -6,  7,   -8,   9,   -10,  11, -12, 127,
};
int8_t kB[32] __attribute__((aligned(16))) = {
    -128, 127, 127, -1, 127, -128, -1, -73, 88, -12, 12, 1, -1, 64, -64, -33,
    33,   -17, 17,  -3, 125, -124, 12, -13, 14, -15, 16, 0, -1, 2,  -3,  -128,
};
int32_t kInit[32] __attribute__((aligned(16))) = {
    0x7fffffff, -0x7fffffff - 1,
    0,          -1,
    12345,      -67890,
    999999,     -999999,
    42,         -42,
    1000,       -1000,
    7,          -7,
    0x7fffc000, -0x7fffc000,
    1,          -1,
    2,          -2,
    3,          -3,
    4,          -4,
    5,          -5,
    6,          -6,
    7,          -7,
    8,          -8,
};
int32_t kOut[32] __attribute__((aligned(16)));
uint8_t kMask[4] __attribute__((aligned(16))) = {0xaa, 0x55, 0x0f, 0xf0};

}  // namespace

int main() {
  // 1. LMUL=1 (vl=4)
  {
    const size_t vl = 4;
    asm volatile(
        "vsetvli zero, %[vl], e32, m1, ta, ma\n"
        "vle32.v v4, (%[init])\n"
        "vle8.v v8, (%[a])\n"
        "vle8.v v9, (%[b])\n"
        ".insn r 0x57, 0x2, 0x73, x4, x9, x8\n"
        "vse32.v v4, (%[out])\n"
        :
        : [vl] "r"(vl), [init] "r"(kInit), [a] "r"(kA), [b] "r"(kB), [out] "r"(kOut)
        : "v4", "v8", "v9", "memory");
    for (size_t i = 0; i < vl; ++i) {
      checks++;
      if (kOut[i] != VqmaccRef(kInit[i], kA[i], kB[i]))
        lmul1_mismatches++;
    }
  }

  // 2. LMUL=2 (vl=7, partial)
  {
    const size_t vl = 7;
    asm volatile(
        "vsetvli zero, %[vl], e32, m2, ta, ma\n"
        "vle32.v v4, (%[init])\n"
        "vle8.v v8, (%[a])\n"
        "vle8.v v9, (%[b])\n"
        ".insn r 0x57, 0x2, 0x73, x4, x9, x8\n"
        "vse32.v v4, (%[out])\n"
        :
        : [vl] "r"(vl), [init] "r"(kInit), [a] "r"(kA), [b] "r"(kB), [out] "r"(kOut)
        : "v4", "v5", "v8", "v9", "memory");
    for (size_t i = 0; i < vl; ++i) {
      checks++;
      if (kOut[i] != VqmaccRef(kInit[i], kA[i], kB[i]))
        lmul2_mismatches++;
    }
  }

  // 3. LMUL=4 (vl=16)
  {
    const size_t vl = 16;
    asm volatile(
        "vsetvli zero, %[vl], e32, m4, ta, ma\n"
        "vle32.v v4, (%[init])\n"
        "vle8.v v16, (%[a])\n"
        "vle8.v v17, (%[b])\n"
        ".insn r 0x57, 0x2, 0x73, x4, x17, x16\n"
        "vse32.v v4, (%[out])\n"
        :
        : [vl] "r"(vl), [init] "r"(kInit), [a] "r"(kA), [b] "r"(kB), [out] "r"(kOut)
        : "v4", "v5", "v6", "v7", "v16", "v17", "memory");
    for (size_t i = 0; i < vl; ++i) {
      checks++;
      if (kOut[i] != VqmaccRef(kInit[i], kA[i], kB[i]))
        lmul4_mismatches++;
    }
  }

  // 4. LMUL=8 (vl=32)
  {
    const size_t vl = 32;
    asm volatile(
        "vsetvli zero, %[vl], e32, m8, ta, ma\n"
        "vle32.v v8, (%[init])\n"
        "vle8.v v16, (%[a])\n"
        "vle8.v v18, (%[b])\n"
        ".insn r 0x57, 0x2, 0x73, x8, x18, x16\n"
        "vse32.v v8, (%[out])\n"
        :
        : [vl] "r"(vl), [init] "r"(kInit), [a] "r"(kA), [b] "r"(kB), [out] "r"(kOut)
        : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19",
          "memory");
    for (size_t i = 0; i < vl; ++i) {
      checks++;
      if (kOut[i] != VqmaccRef(kInit[i], kA[i], kB[i]))
        lmul8_mismatches++;
    }
  }

  // 5. Masked (vm=0, mu, LMUL=4, vl=16): funct7 = (0x39 << 1) | 0 = 0x72
  {
    const size_t vl = 16;
    asm volatile(
        "vsetvli zero, %[vl], e32, m4, ta, mu\n"
        "vlm.v v0, (%[mask])\n"
        "vle32.v v4, (%[init])\n"
        "vle8.v v16, (%[a])\n"
        "vle8.v v17, (%[b])\n"
        ".insn r 0x57, 0x2, 0x72, x4, x17, x16\n"
        "vse32.v v4, (%[out])\n"
        :
        : [vl] "r"(vl), [mask] "r"(kMask), [init] "r"(kInit), [a] "r"(kA), [b] "r"(kB),
          [out] "r"(kOut)
        : "v0", "v4", "v5", "v6", "v7", "v16", "v17", "memory");
    for (size_t i = 0; i < vl; ++i) {
      checks++;
      const bool active  = ((kMask[i >> 3] >> (i & 7)) & 1) != 0;
      const int32_t want = active ? VqmaccRef(kInit[i], kA[i], kB[i]) : kInit[i];
      if (kOut[i] != want)
        masked_mismatches++;
    }
  }

  // 6. Quick 9-tap MAC cycle comparison (vl=16): vsext+vadd+vwmacc vs vqmacc
  {
    const size_t vl   = 16;
    const int16_t off = 128;
    uint32_t t0       = mcycle_read();
    asm volatile(
        "vsetvli zero, %[vl], e32, m4, ta, ma\n"
        "vmv.v.i v12, 0\n"
        "vsetvli zero, %[vl], e16, m2, ta, ma\n"
        "vsext.vf2 v2, v16\n"
        "vsext.vf2 v4, v17\n"
        "vadd.vx v2, v2, %[off]\n"
        "vwmacc.vv v12, v2, v4\n"
        "vsext.vf2 v2, v16\n"
        "vsext.vf2 v4, v17\n"
        "vadd.vx v2, v2, %[off]\n"
        "vwmacc.vv v12, v2, v4\n"
        "vsext.vf2 v2, v16\n"
        "vsext.vf2 v4, v17\n"
        "vadd.vx v2, v2, %[off]\n"
        "vwmacc.vv v12, v2, v4\n"
        :
        : [vl] "r"(vl), [off] "r"(off)
        : "v2", "v3", "v4", "v5", "v12", "v13", "v14", "v15");
    uint32_t t1   = mcycle_read();
    vwmacc_cycles = t1 - t0;

    t0 = mcycle_read();
    asm volatile(
        "vsetvli zero, %[vl], e32, m4, ta, ma\n"
        "vmv.v.i v12, 0\n"
        ".insn r 0x57, 0x2, 0x73, x12, x17, x16\n"
        ".insn r 0x57, 0x2, 0x73, x12, x17, x16\n"
        ".insn r 0x57, 0x2, 0x73, x12, x17, x16\n"
        :
        : [vl] "r"(vl)
        : "v12", "v13", "v14", "v15");
    t1           = mcycle_read();
    qmacc_cycles = t1 - t0;
  }

  done = 1;
  return 0;
}
