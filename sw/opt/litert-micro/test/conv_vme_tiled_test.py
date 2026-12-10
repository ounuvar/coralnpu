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
"""Runs conv_vme_tiled_test.elf on npusim: tiled VME matches reference."""

import os

from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

_SYMBOLS = [
    "done",
    "cases_run",
    "cases_tiled",
    "cases_not_tiled",
    "cases_input_stat",
    "cases_pixel_tiled",
    "cases_double_buffer",
    "cases_single_buffer",
    "cases_multi_chunk",
    "guard_violations",
    "plan_failures",
    "first_failure",
    "mismatches",
    "plus_one_ties",
    "mismatch_cases",
    "mismatch_budgets",
    "selftest_detected",
]


@coralflow_test()
async def run_conv_vme_tiled_test(fixture):
    r = runfiles.Create()
    target = os.environ.get("TEST_TARGET", "")
    variant = target.split("conv_vme_tiled_sim_test")[-1].rsplit("_npusim",
                                                                 1)[0]
    elf_file = r.Rlocation(
        f"coralnpu_hw/sw/opt/litert-micro/test/conv_vme_tiled_test{variant}.elf"
    )
    if not os.path.exists(elf_file):
        raise FileNotFoundError(f"ELF file not found: {elf_file}")
    await fixture.load_elf_and_lookup_symbols(elf_file, _SYMBOLS)
    await fixture.run_to_halt(timeout_cycles=2_000_000_000)

    v = {s: await fixture.read_word(s) for s in _SYMBOLS}
    print(
        f"conv_vme_tiled_test: runs={v['cases_run']} tiled={v['cases_tiled']} "
        f"not_tiled={v['cases_not_tiled']} input_stat={v['cases_input_stat']} "
        f"pixel_tiled={v['cases_pixel_tiled']} double={v['cases_double_buffer']} "
        f"single={v['cases_single_buffer']} multi_chunk={v['cases_multi_chunk']} "
        f"mismatches={v['mismatches']} plus_one={v['plus_one_ties']} "
        f"cases={v['mismatch_cases']:#x} budgets={v['mismatch_budgets']:#x} "
        f"guard={v['guard_violations']} plan_failures={v['plan_failures']} "
        f"variant='{variant}'",
        flush=True,
    )
    assert v["done"] == 1, "program did not finish"
    assert v["mismatches"] == 0, v
    assert v["guard_violations"] == 0, (
        "tiled VME wrote past the end of the output: " + str(v)
    )
    assert v["plan_failures"] == 0, v
    assert v["selftest_detected"] == 1, "self-test failed"
    assert v["cases_tiled"] > 0, v
    assert v["cases_input_stat"] > 0, "no case exercised kInputStationary"
    assert v["cases_pixel_tiled"] > 0, "no case exercised kPixelTiled"
    assert v["cases_double_buffer"] > 0, "no case exercised double buffering"
    assert v["cases_single_buffer"] > 0, "no case exercised single buffering"
    assert v["cases_multi_chunk"] > 0, "no case exercised multi-chunk"
    assert v["cases_tiled"] + v["cases_not_tiled"] == v["cases_run"], v


if __name__ == "__main__":
    coralflow_main()
