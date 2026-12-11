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

// Pointwise (1x1 conv) VME inner-loop microbenchmark: one GemmGroup<4> worth
// of work (16 pixels x 64 output channels x K input channels), timed with
// mcycle on RTL. Variants:
//   base     : MatmulStep<4> exactly as conv_vme.cc uses it (A v8.., B v16..).
//   bdb      : B double-buffered (v16.. / v24..): the next tile's B loads are
//              issued before the current matmul, so a matmul waiting on its
//              own loads (in-order dispatch, RAW) has the next loads in flight.
//   full     : bdb plus A double-buffered across K steps (v8.. / v0..), so the
//              next step's A and first B tile load before the last matmul.
//   loadonly : base's 20 loads per step, no matmuls (load-path floor).
//   mmonly   : base's 4 matmuls per step, no loads (matrix-unit floor).
//   load_m2/m4: loadonly's bytes with 32 B / 64 B loads (per-instruction vs
//              per-byte load cost).
// bdb and full must produce accumulators identical to base, and base must
// match a scalar int32 reference.

#include <cstdint>

#include "sw/opt/litert-micro/vme_util.h"
#include "sw/utils/utils.h"

namespace vme = coralnpu_v2::opt::litert_micro::vme;

namespace {

constexpr int kK     = 128;  // input channels (multiple of 8: full runs 2 steps per iteration)
constexpr int kSteps = kK / vme::kTileK;
constexpr int kM     = vme::kTileDim;          // pixels
constexpr int kN     = 4 * vme::kTileDim;      // output channels (4 accumulator tiles)
constexpr int kBTile = kK * vme::kTileDim;     // bytes per B tile
constexpr int kPad   = 64;                     // full over-reads one step past the end

alignas(16) int8_t a_block[kK * kM + kPad];
alignas(16) int8_t b_group[4 * kBTile + kPad];
alignas(16) int32_t acc_base[kM * kN];
// Timing-only operands for the blocked / padded variants: a second pixel tile,
// and a padded layout (each 16 B row followed by 16 B pad, 128 B per operand per
// step) so one whole-register vl8re8 lands rows in vs, vs+2, vs+4, vs+6.
alignas(16) int8_t a_block2[kK * kM + kPad];
alignas(16) int8_t a_pad[2][kSteps * 128];
alignas(16) int8_t b_pad[4][kSteps * 128];
alignas(16) int32_t acc_test[kM * kN];

constexpr uint32_t Mm(uint32_t tile, uint32_t areg, uint32_t breg) {
  return vme::ZvtWord(0x3C, areg, breg, 0, (vme::AccTile(tile) << 1) | 1, 0x77);
}

}  // namespace

extern "C" {
volatile uint32_t done              = 0;
volatile uint32_t k_steps           = 0;
volatile uint32_t ref_mismatches    = 0;
volatile uint32_t bdb_mismatches    = 0;
volatile uint32_t full_mismatches   = 0;
volatile uint32_t base_cycles       = 0;
volatile uint32_t bdb_cycles        = 0;
volatile uint32_t full_cycles       = 0;
volatile uint32_t loadonly_cycles   = 0;
volatile uint32_t mmonly_cycles     = 0;
volatile uint32_t load_m2_cycles    = 0;
volatile uint32_t load_m4_cycles    = 0;
volatile uint32_t blk22_cycles      = 0;
volatile uint32_t pad8_cycles       = 0;
volatile uint32_t blk22pad8_cycles  = 0;
volatile uint32_t blk22padA_cycles  = 0;
volatile uint32_t blk22padA_mismatches = 0;
volatile uint32_t ordBfirst_cycles  = 0;
volatile uint32_t ordAllLd_cycles   = 0;
volatile uint32_t ordPipe_cycles    = 0;
}

namespace {

void Begin() {
  vme::ConfigureTileMoves();
  vme::ZeroAccTiles<4>();
  vme::ConfigureInt8Matmul();
}

void StoreAcc(int32_t *dst) {
  vme::ConfigureTileMoves();
  for (int m = 0; m < kM; ++m) {
    int32_t *row = dst + m * kN;
    vme::StoreAccRow<0>(m, row);
    vme::StoreAccRow<1>(m, row + 16);
    vme::StoreAccRow<2>(m, row + 32);
    vme::StoreAccRow<3>(m, row + 48);
  }
}

uint32_t RunBase() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    vme::MatmulStep<4>(a_block + k * kM, b_group + k * vme::kTileDim, kBTile);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// Four 16-byte row loads from PTR+OFF into R0..R3 (via t1).
#define LD4(R0, R1, R2, R3, PTR, OFF)                                         \
  "addi t1, " PTR ", " #OFF "\n"                                              \
  "vle8.v " R0 ", (t1)\n"                                                     \
  "addi t1, t1, 16\n"                                                         \
  "vle8.v " R1 ", (t1)\n"                                                     \
  "addi t1, t1, 16\n"                                                         \
  "vle8.v " R2 ", (t1)\n"                                                     \
  "addi t1, t1, 16\n"                                                         \
  "vle8.v " R3 ", (t1)\n"
#define LD_A0(P, O)  LD4("v8", "v10", "v12", "v14", P, O)
#define LD_A1(P, O)  LD4("v0", "v2", "v4", "v6", P, O)
#define LD_B0(P, O)  LD4("v16", "v18", "v20", "v22", P, O)
#define LD_B1(P, O)  LD4("v24", "v26", "v28", "v30", P, O)
#define MM(N)        ".word %" #N "\n"
#define VCLOBBERS                                                               \
  "t1", "v0", "v2", "v4", "v6", "v8", "v10", "v12", "v14", "v16", "v18", "v20", \
      "v22", "v24", "v26", "v28", "v30", "memory"

uint32_t RunBdb() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    const int8_t *a  = a_block + k * kM;
    const int8_t *b0 = b_group + k * vme::kTileDim;
    asm volatile(
        LD_A0("%0", 0) LD_B0("%1", 0)
        LD_B1("%2", 0) MM(5)   // tile 0: A v8, B v16
        LD_B0("%3", 0) MM(6)   // tile 1: A v8, B v24
        LD_B1("%4", 0) MM(7)   // tile 2: A v8, B v16
        MM(8)                  // tile 3: A v8, B v24
        :
        : "r"(a), "r"(b0), "r"(b0 + kBTile), "r"(b0 + 2 * kBTile), "r"(b0 + 3 * kBTile),
          "i"(Mm(0, 8, 16)), "i"(Mm(1, 8, 24)), "i"(Mm(2, 8, 16)), "i"(Mm(3, 8, 24))
        : VCLOBBERS);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

uint32_t RunFull() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  // Prologue: A(0) -> v8.., B(0, tile 0) -> v16..
  asm volatile(LD_A0("%0", 0) LD_B0("%1", 0) : : "r"(a_block), "r"(b_group) : VCLOBBERS);
  for (int k = 0; k < kK; k += 2 * vme::kTileK) {
    const int8_t *a  = a_block + k * kM;        // A(s); A(s+1) at +64, A(s+2) at +128
    const int8_t *b0 = b_group + k * vme::kTileDim;  // tile t of step s at bt + 0, s+1 at +64
    asm volatile(
        // step s, A in v8..
        LD_B1("%2", 0)   MM(5)    // t0: B v16
        LD_B0("%3", 0)   MM(6)    // t1: B v24
        LD_B1("%4", 0)   MM(7)    // t2: B v16
        LD_A1("%0", 64) LD_B0("%1", 64) MM(8)  // t3: B v24; prefetch A(s+1), B(s+1,0)
        // step s+1, A in v0..
        LD_B1("%2", 64)  MM(9)    // t0: B v16
        LD_B0("%3", 64)  MM(10)   // t1: B v24
        LD_B1("%4", 64)  MM(11)   // t2: B v16
        LD_A0("%0", 128) LD_B0("%1", 128) MM(12)  // t3: B v24; prefetch A(s+2), B(s+2,0)
        :
        : "r"(a), "r"(b0), "r"(b0 + kBTile), "r"(b0 + 2 * kBTile), "r"(b0 + 3 * kBTile),
          "i"(Mm(0, 8, 16)), "i"(Mm(1, 8, 24)), "i"(Mm(2, 8, 16)), "i"(Mm(3, 8, 24)),
          "i"(Mm(0, 0, 16)), "i"(Mm(1, 0, 24)), "i"(Mm(2, 0, 16)), "i"(Mm(3, 0, 24))
        : VCLOBBERS);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

uint32_t RunLoadOnly() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    const int8_t *a  = a_block + k * kM;
    const int8_t *b0 = b_group + k * vme::kTileDim;
    asm volatile(LD_A0("%0", 0) LD_B0("%1", 0) LD_B0("%2", 0) LD_B0("%3", 0) LD_B0("%4", 0)
                 :
                 : "r"(a), "r"(b0), "r"(b0 + kBTile), "r"(b0 + 2 * kBTile),
                   "r"(b0 + 3 * kBTile)
                 : VCLOBBERS);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

uint32_t RunMmOnly() {
  Begin();
  asm volatile(LD_A0("%0", 0) LD_B0("%1", 0) : : "r"(a_block), "r"(b_group) : VCLOBBERS);
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    asm volatile(MM(0) MM(1) MM(2) MM(3)
                 :
                 : "i"(Mm(0, 8, 16)), "i"(Mm(1, 8, 16)), "i"(Mm(2, 8, 16)), "i"(Mm(3, 8, 16))
                 : "memory");
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// Same bytes per step as loadonly (A 64 B + 4 x 64 B of B), but with wider
// unit-stride loads: LMUL=2 (32 B, 10 loads/step) or LMUL=4 (64 B, 5 loads/step).
uint32_t RunLoadM2() {
  const uint32_t avl = 32;
  asm volatile("vsetvli t0, %0, e8, m2, ta, ma" : : "r"(avl) : "t0");
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    const int8_t *a  = a_block + k * kM;
    const int8_t *b0 = b_group + k * vme::kTileDim;
    asm volatile(
        "vle8.v v8, (%0)\n addi t1, %0, 32\n vle8.v v10, (t1)\n"
        "vle8.v v16, (%1)\n addi t1, %1, 32\n vle8.v v18, (t1)\n"
        "vle8.v v20, (%2)\n addi t1, %2, 32\n vle8.v v22, (t1)\n"
        "vle8.v v24, (%3)\n addi t1, %3, 32\n vle8.v v26, (t1)\n"
        "vle8.v v28, (%4)\n addi t1, %4, 32\n vle8.v v30, (t1)\n"
        :
        : "r"(a), "r"(b0), "r"(b0 + kBTile), "r"(b0 + 2 * kBTile), "r"(b0 + 3 * kBTile)
        : VCLOBBERS);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

uint32_t RunLoadM4() {
  const uint32_t avl = 64;
  asm volatile("vsetvli t0, %0, e8, m4, ta, ma" : : "r"(avl) : "t0");
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    const int8_t *a  = a_block + k * kM;
    const int8_t *b0 = b_group + k * vme::kTileDim;
    asm volatile("vle8.v v8, (%0)\n vle8.v v16, (%1)\n vle8.v v20, (%2)\n"
                 "vle8.v v24, (%3)\n vle8.v v28, (%4)\n"
                 :
                 : "r"(a), "r"(b0), "r"(b0 + kBTile), "r"(b0 + 2 * kBTile),
                   "r"(b0 + 3 * kBTile)
                 : VCLOBBERS, "v9", "v10", "v11", "v17", "v18", "v19", "v21", "v22", "v23", "v25",
                   "v27", "v29", "v31");
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// 2x2 blocking: 2 pixel tiles (A0 v0.., A1 v8..) x 2 channel tiles (B0 v16..,
// B1 v24..) -> 4 accumulators, 16 x 16 B loads per 4 matmuls. Timing only.
uint32_t RunBlk22() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int k = 0; k < kK; k += vme::kTileK) {
    const int8_t *a0 = a_block + k * kM;
    const int8_t *a1 = a_block2 + k * kM;
    const int8_t *b0 = b_group + k * vme::kTileDim;
    asm volatile(LD_A1("%0", 0) LD_A0("%1", 0) LD_B0("%2", 0) MM(4) MM(5) LD_B1("%3", 0) MM(6)
                     MM(7)
                 :
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b0 + kBTile), "i"(Mm(0, 0, 16)),
                   "i"(Mm(1, 8, 16)), "i"(Mm(2, 0, 24)), "i"(Mm(3, 8, 24))
                 : VCLOBBERS);
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// Padded layout, base data flow: A + 4 B tiles per step, one vl8re8 each;
// B alternates v16.. / v24.. so the next tile loads before the current matmul.
uint32_t RunPad8() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int s = 0; s < kSteps; ++s) {
    asm volatile("vl8re8.v v8, (%0)\n vl8re8.v v16, (%1)\n"
                 "vl8re8.v v24, (%2)\n .word %5\n"
                 "vl8re8.v v16, (%3)\n .word %6\n"
                 "vl8re8.v v24, (%4)\n .word %7\n .word %8\n"
                 :
                 : "r"(a_pad[0] + s * 128), "r"(b_pad[0] + s * 128), "r"(b_pad[1] + s * 128),
                   "r"(b_pad[2] + s * 128), "r"(b_pad[3] + s * 128), "i"(Mm(0, 8, 16)),
                   "i"(Mm(1, 8, 24)), "i"(Mm(2, 8, 16)), "i"(Mm(3, 8, 24))
                 : "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18",
                   "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29",
                   "v30", "v31", "memory");
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// Padded layout + 2x2 blocking: 4 vl8re8 per 4 matmuls.
uint32_t RunBlk22Pad8() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int s = 0; s < kSteps; ++s) {
    asm volatile("vl8re8.v v0, (%0)\n vl8re8.v v8, (%1)\n vl8re8.v v16, (%2)\n"
                 ".word %4\n .word %5\n vl8re8.v v24, (%3)\n .word %6\n .word %7\n"
                 :
                 : "r"(a_pad[0] + s * 128), "r"(a_pad[1] + s * 128), "r"(b_pad[0] + s * 128),
                   "r"(b_pad[1] + s * 128), "i"(Mm(0, 0, 16)), "i"(Mm(1, 8, 16)),
                   "i"(Mm(2, 0, 24)), "i"(Mm(3, 8, 24))
                 : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                   "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
                   "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory");
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// 2x2 blocking with only A padded (vl8re8 from a padded copy of a_block /
// a_block2) and B compact (4 x 16 B loads per tile). Checked bit-exact.
uint32_t RunBlk22PadA() {
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int s = 0; s < kSteps; ++s) {
    const int8_t *b0 = b_group + s * 64;
    asm volatile("vl8re8.v v0, (%0)\n vl8re8.v v8, (%1)\n" LD_B0("%2", 0) MM(4) MM(5)
                     LD_B1("%3", 0) MM(6) MM(7)
                 :
                 : "r"(a_pad[0] + s * 128), "r"(a_pad[1] + s * 128), "r"(b0), "r"(b0 + kBTile),
                   "i"(Mm(0, 0, 16)), "i"(Mm(1, 8, 16)), "i"(Mm(2, 0, 24)), "i"(Mm(3, 8, 24))
                 : "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                   "v12", "v13", "v14", "v15", "v16", "v18", "v20", "v22", "v24", "v26", "v28",
                   "v30", "memory");
  }
  const uint32_t t1 = static_cast<uint32_t>(mcycle_read());
  return t1 - t0;
}

// Ordering variants of blk22padA (timing only).
#define PADA_CLOBBERS                                                                         \
  "t1", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", \
      "v14", "v15", "v16", "v18", "v20", "v22", "v24", "v26", "v28", "v30", "memory"
uint32_t RunOrdBfirst() {  // B0 loads, A loads, 2 mm, B1 loads, 2 mm
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int s = 0; s < kSteps; ++s) {
    const int8_t *b0 = b_group + s * 64;
    asm volatile(LD_B0("%2", 0) "vl8re8.v v0, (%0)\n vl8re8.v v8, (%1)\n" MM(4) MM(5)
                     LD_B1("%3", 0) MM(6) MM(7)
                 :
                 : "r"(a_pad[0] + s * 128), "r"(a_pad[1] + s * 128), "r"(b0), "r"(b0 + kBTile),
                   "i"(Mm(0, 0, 16)), "i"(Mm(1, 8, 16)), "i"(Mm(2, 0, 24)), "i"(Mm(3, 8, 24))
                 : PADA_CLOBBERS);
  }
  return static_cast<uint32_t>(mcycle_read()) - t0;
}
uint32_t RunOrdAllLd() {  // all loads, then 4 mm
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  for (int s = 0; s < kSteps; ++s) {
    const int8_t *b0 = b_group + s * 64;
    asm volatile("vl8re8.v v0, (%0)\n vl8re8.v v8, (%1)\n" LD_B0("%2", 0) LD_B1("%3", 0) MM(4)
                     MM(5) MM(6) MM(7)
                 :
                 : "r"(a_pad[0] + s * 128), "r"(a_pad[1] + s * 128), "r"(b0), "r"(b0 + kBTile),
                   "i"(Mm(0, 0, 16)), "i"(Mm(1, 8, 16)), "i"(Mm(2, 0, 24)), "i"(Mm(3, 8, 24))
                 : PADA_CLOBBERS);
  }
  return static_cast<uint32_t>(mcycle_read()) - t0;
}
uint32_t RunOrdPipe() {  // next step's B0 loads hoisted above this step's last 2 mm
  Begin();
  const uint32_t t0 = static_cast<uint32_t>(mcycle_read());
  asm volatile(LD_B0("%0", 0) : : "r"(b_group) : PADA_CLOBBERS);
  for (int s = 0; s < kSteps; ++s) {
    const int8_t *b0 = b_group + s * 64;
    asm volatile("vl8re8.v v0, (%0)\n vl8re8.v v8, (%1)\n" MM(5) MM(6) LD_B1("%3", 0)
                     LD_B0("%2", 64) MM(7) MM(8)
                 :
                 : "r"(a_pad[0] + s * 128), "r"(a_pad[1] + s * 128), "r"(b0), "r"(b0 + kBTile),
                   "r"(0), "i"(Mm(0, 0, 16)), "i"(Mm(1, 8, 16)), "i"(Mm(2, 0, 24)),
                   "i"(Mm(3, 8, 24))
                 : PADA_CLOBBERS);
  }
  return static_cast<uint32_t>(mcycle_read()) - t0;
}

uint32_t CountMismatches(const int32_t *x, const int32_t *y) {
  uint32_t bad = 0;
  for (int i = 0; i < kM * kN; ++i) bad += (x[i] != y[i]);
  return bad;
}

}  // namespace

int main() {
  uint32_t seed = 12345;
  for (auto &v : a_block) { seed = seed * 1664525u + 1013904223u; v = static_cast<int8_t>(seed >> 24); }
  for (auto &v : a_block2) { seed = seed * 1664525u + 1013904223u; v = static_cast<int8_t>(seed >> 24); }
  for (auto &v : b_group) { seed = seed * 1664525u + 1013904223u; v = static_cast<int8_t>(seed >> 24); }

  k_steps     = kSteps;
  base_cycles = RunBase();
  StoreAcc(acc_base);

  // Scalar reference: acc[m][t*16+j] = sum_k A[k][m] * B_t[k][j] (both signed).
  uint32_t bad = 0;
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      const int8_t *bt = b_group + (n / 16) * kBTile + (n % 16);
      int32_t sum      = 0;
      for (int k = 0; k < kK; ++k) sum += a_block[k * kM + m] * bt[k * 16];
      bad += (sum != acc_base[m * kN + n]);
    }
  }
  ref_mismatches = bad;

  bdb_cycles = RunBdb();
  StoreAcc(acc_test);
  bdb_mismatches = CountMismatches(acc_base, acc_test);

  full_cycles = RunFull();
  StoreAcc(acc_test);
  full_mismatches = CountMismatches(acc_base, acc_test);

  loadonly_cycles = RunLoadOnly();
  mmonly_cycles   = RunMmOnly();
  load_m2_cycles  = RunLoadM2();
  load_m4_cycles  = RunLoadM4();
  // Padded A copies: row k of tile t at a_pad[t] + 32 k (rest of each 32 B is pad).
  for (int k = 0; k < kK; ++k) {
    for (int m = 0; m < kM; ++m) {
      a_pad[0][k * 32 + m] = a_block[k * kM + m];
      a_pad[1][k * 32 + m] = a_block2[k * kM + m];
    }
  }
  blk22padA_cycles = RunBlk22PadA();
  StoreAcc(acc_test);  // slot 0: tile0 x ch0-15, 1: tile1 x ch0-15, 2: tile0 x ch16-31, 3: tile1 x ch16-31
  {
    uint32_t bad2 = 0;
    for (int slot = 0; slot < 4; ++slot) {
      const int8_t *a  = (slot & 1) ? a_block2 : a_block;
      const int8_t *bt = b_group + (slot >> 1) * kBTile;
      for (int m = 0; m < kM; ++m) {
        for (int j = 0; j < 16; ++j) {
          int32_t sum = 0;
          for (int k = 0; k < kK; ++k) sum += a[k * kM + m] * bt[k * 16 + j];
          bad2 += (sum != acc_test[m * kN + slot * 16 + j]);
        }
      }
    }
    blk22padA_mismatches = bad2;
  }
  ordBfirst_cycles = RunOrdBfirst();
  ordAllLd_cycles  = RunOrdAllLd();
  ordPipe_cycles   = RunOrdPipe();
  blk22_cycles     = RunBlk22();
  pad8_cycles      = RunPad8();
  blk22pad8_cycles = RunBlk22Pad8();

  done = 1;
  return 0;
}
