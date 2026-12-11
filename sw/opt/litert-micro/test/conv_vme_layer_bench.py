# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Times two MobileNet v1 1.0 pointwise layers through conv_vme on RTL."""

import os

from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

_SYMBOLS = [
    "done",
    "l8_cycles",
    "l8_checksum",
    "l8_mode",
    "l12_cycles",
    "l12_checksum",
    "l12_mode",
]
_MODES = {0: "none", 1: "input-stationary", 2: "pixel-tiled"}


@coralflow_test()
async def run_conv_vme_layer_bench(fixture):
    r = runfiles.Create()
    target = os.environ.get("TEST_TARGET", "")
    variant = target.split("conv_vme_layer_bench_sim_test")[-1].rsplit(
        "_verilator", 1)[0]
    elf_file = r.Rlocation(
        f"coralnpu_hw/sw/opt/litert-micro/test/conv_vme_layer_bench{variant}.elf")
    if not os.path.exists(elf_file):
        raise FileNotFoundError(f"ELF file not found: {elf_file}")
    await fixture.load_elf_and_lookup_symbols(elf_file, _SYMBOLS)
    await fixture.run_to_halt(timeout_cycles=200_000_000)
    v = {s: await fixture.read_word(s) for s in _SYMBOLS}
    print(
        f"conv_vme_layer_bench{variant or '_default'}: "
        f"L8 28x28 128->256 {v['l8_cycles']} cycles "
        f"({_MODES.get(v['l8_mode'], v['l8_mode'])}, sum 0x{v['l8_checksum']:08x}); "
        f"L12 14x14 256->512 {v['l12_cycles']} cycles "
        f"({_MODES.get(v['l12_mode'], v['l12_mode'])}, sum 0x{v['l12_checksum']:08x})",
        flush=True)
    assert v["done"] == 1, "program did not finish"
    assert v["l8_checksum"] != 0 and v["l12_checksum"] != 0, v


if __name__ == "__main__":
    coralflow_main()
