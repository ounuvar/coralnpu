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

// Host tests for the DMA-staged VME pointwise conv tile planner.

#include "sw/opt/litert-micro/vme_tile_plan.h"

#include "gtest/gtest.h"

namespace coralnpu_v2::opt::litert_micro::vme {
namespace {

TEST(VmeLayout, InputStationaryIsAlignedAndDisjoint) {
  const VmeInputStatLayout l = VmeInputStatLayoutFor(/*pixels=*/49, /*in_d=*/1024, /*chunk=*/64,
                                                     /*buffers=*/2, /*chunked=*/true);
  EXPECT_EQ(l.chain % 32u, 0u);
  for (uint32_t off : {l.in_buf, l.a_blocks, l.accs, l.b_buf[0], l.b_buf[1], l.bias[0], l.bias[1],
                       l.mult[0], l.mult[1], l.shift_left[0], l.shift_left[1], l.shift_right[0],
                       l.shift_right[1], l.out_buf[0], l.out_buf[1]}) {
    EXPECT_EQ(off % 16u, 0u);
    EXPECT_LT(off, l.total);
  }
  EXPECT_GE(l.a_blocks, l.in_buf + 49u * 1024u);
  EXPECT_GE(l.accs, l.a_blocks + 4u * 1024u * 16u);
  EXPECT_GE(l.b_buf[1], l.out_buf[0] + 49u * 64u);
  EXPECT_LE(l.total, 512u * 1024u);
}

TEST(VmeLayout, PixelTiledIsAlignedAndDisjoint) {
  const VmePixelTiledLayout l =
      VmePixelTiledLayoutFor(/*in_d=*/256, /*chunk=*/256, /*tile_pixels=*/32,
                             /*buffers=*/2, /*chunked=*/false);
  EXPECT_EQ(l.chain % 32u, 0u);
  for (uint32_t off : {l.b_buf, l.bias, l.mult, l.shift_left, l.shift_right, l.a_block, l.accs,
                       l.in_buf[0], l.in_buf[1], l.out_buf[0], l.out_buf[1]}) {
    EXPECT_EQ(off % 16u, 0u);
    EXPECT_LT(off, l.total);
  }
  EXPECT_GE(l.in_buf[1], l.out_buf[0] + 32u * 256u);
  EXPECT_LE(l.total, 512u * 1024u);
}

TEST(PlanVmePointwise, MobileNetV1_1_0_All14PointwiseLayersFitIn512KB) {
  struct PwShape {
    int layer;
    int pixels;
    int in_d;
    int out_d;
    VmeTileMode expected_mode;
  };
  constexpr PwShape kShapes[] = {
      {2, 112 * 112, 32, 64, VmeTileMode::kPixelTiled},
      {4, 56 * 56, 64, 128, VmeTileMode::kPixelTiled},
      {6, 56 * 56, 128, 128, VmeTileMode::kPixelTiled},
      {8, 28 * 28, 128, 256, VmeTileMode::kPixelTiled},
      {10, 28 * 28, 256, 256, VmeTileMode::kPixelTiled},
      {12, 14 * 14, 256, 512, VmeTileMode::kInputStationary},
      {14, 14 * 14, 512, 512, VmeTileMode::kInputStationary},
      {16, 14 * 14, 512, 512, VmeTileMode::kInputStationary},
      {18, 14 * 14, 512, 512, VmeTileMode::kInputStationary},
      {20, 14 * 14, 512, 512, VmeTileMode::kInputStationary},
      {22, 14 * 14, 512, 512, VmeTileMode::kInputStationary},
      {24, 7 * 7, 512, 1024, VmeTileMode::kInputStationary},
      {26, 7 * 7, 1024, 1024, VmeTileMode::kInputStationary},
      {27, 1, 1024, 1001, VmeTileMode::kInputStationary},
  };
  constexpr uint32_t kBudget = 512u * 1024u;
  for (const PwShape &s : kShapes) {
    const VmeTilePlan p = PlanVmePointwise(s.pixels, s.in_d, s.out_d, kBudget);
    EXPECT_EQ(p.mode, s.expected_mode) << "layer " << s.layer;
    EXPECT_TRUE(p.double_buffer) << "layer " << s.layer;
    EXPECT_LE(p.footprint, kBudget) << "layer " << s.layer;
    if (s.expected_mode == VmeTileMode::kPixelTiled) {
      // Weight-stationary in DTCM: single channel chunk, every input/weight read once.
      EXPECT_EQ(p.num_chunks, 1) << "layer " << s.layer;
      EXPECT_GE(p.num_tiles, 2) << "layer " << s.layer;
    } else {
      // Input-stationary in DTCM: 64-channel double-buffered weight streaming.
      EXPECT_EQ(p.channel_chunk, 64) << "layer " << s.layer;
      EXPECT_GE(p.num_chunks, 2) << "layer " << s.layer;
    }
  }
}

TEST(PlanVmePointwise, EdgeCasesAndSmallBudgets) {
  // Invalid shapes return kNone.
  EXPECT_EQ(PlanVmePointwise(0, 32, 64, 512u * 1024u).mode, VmeTileMode::kNone);
  EXPECT_EQ(PlanVmePointwise(16, 0, 64, 512u * 1024u).mode, VmeTileMode::kNone);
  EXPECT_EQ(PlanVmePointwise(16, 32, 0, 512u * 1024u).mode, VmeTileMode::kNone);

  // Tiny budget returns kNone.
  EXPECT_EQ(PlanVmePointwise(64, 128, 128, 512u).mode, VmeTileMode::kNone);

  // Small budget forces multi-chunk kPixelTiled fallback (128*256 = 32 KiB > 24 KiB).
  const VmeTilePlan p24 = PlanVmePointwise(256, 128, 256, 24u * 1024u);
  EXPECT_EQ(p24.mode, VmeTileMode::kPixelTiled);
  EXPECT_GE(p24.num_chunks, 2);
  EXPECT_LE(p24.footprint, 24u * 1024u);

  // Single-pixel odd-channel layer fits kInputStationary.
  const VmeTilePlan p1 = PlanVmePointwise(1, 37, 53, 64u * 1024u);
  EXPECT_EQ(p1.mode, VmeTileMode::kInputStationary);
  EXPECT_LE(p1.footprint, 64u * 1024u);
}

}  // namespace
}  // namespace coralnpu_v2::opt::litert_micro::vme
