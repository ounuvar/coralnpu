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
"""Runs vme_pw_microbench.elf (pointwise VME inner loop) and reports cycles."""

import os

from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

_SYMBOLS = [
    "done",
    "k_steps",
    "ref_mismatches",
    "bdb_mismatches",
    "full_mismatches",
    "base_cycles",
    "bdb_cycles",
    "full_cycles",
    "loadonly_cycles",
    "mmonly_cycles",
    "load_m2_cycles",
    "load_m4_cycles",
    "blk22_cycles",
    "pad8_cycles",
    "blk22pad8_cycles",
    "blk22padA_cycles",
    "blk22padA_mismatches",
    "ordBfirst_cycles",
    "ordAllLd_cycles",
    "ordPipe_cycles",
]


@coralflow_test()
async def run_vme_pw_microbench(fixture):
    r = runfiles.Create()
    elf_file = r.Rlocation(
        "coralnpu_hw/sw/opt/litert-micro/test/vme_pw_microbench.elf")
    if not os.path.exists(elf_file):
        raise FileNotFoundError(f"ELF file not found: {elf_file}")
    await fixture.load_elf_and_lookup_symbols(elf_file, _SYMBOLS)
    await fixture.run_to_halt(timeout_cycles=50_000_000)

    v = {s: await fixture.read_word(s) for s in _SYMBOLS}
    steps = max(v["k_steps"], 1)
    lines = ["vme_pw_microbench (16 px x 64 ch, K steps = %d):" % steps]
    for name in ("base", "bdb", "full", "loadonly", "load_m2", "load_m4", "mmonly", "blk22", "pad8", "blk22pad8", "blk22padA", "ordBfirst", "ordAllLd", "ordPipe"):
        c = v[f"{name}_cycles"]
        lines.append(f"  {name:9s} {c:8d} cycles  {c / steps:7.2f} cycles/step")
    lines.append(
        f"  mismatches: ref={v['ref_mismatches']} bdb={v['bdb_mismatches']} "
        f"full={v['full_mismatches']} blk22padA={v['blk22padA_mismatches']}")
    print("\n".join(lines), flush=True)
    assert v["done"] == 1, "program did not finish"
    assert v["ref_mismatches"] == 0, v
    assert v["bdb_mismatches"] == 0, v
    assert v["full_mismatches"] == 0, v
    assert v["blk22padA_mismatches"] == 0, v


if __name__ == "__main__":
    coralflow_main()
