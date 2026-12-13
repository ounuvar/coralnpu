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
"""Runs qmacc_iss_test.elf (idea 3, #10) on npusim and Verilator RTL."""

import os

from bazel_tools.tools.python.runfiles import runfiles
from coralnpu_test_utils.coralflow.runner import coralflow_main, coralflow_test

_SYMBOLS = [
    "done",
    "checks",
    "lmul1_mismatches",
    "lmul2_mismatches",
    "lmul4_mismatches",
    "lmul8_mismatches",
    "masked_mismatches",
    "vwmacc_cycles",
    "qmacc_cycles",
]


@coralflow_test()
async def run_qmacc_iss_test(fixture):
    r = runfiles.Create()
    elf_file = r.Rlocation(
        "coralnpu_hw/sw/opt/litert-micro/test/qmacc_iss_test_highmem.elf"
    )
    if not elf_file or not os.path.exists(elf_file):
        elf_file = r.Rlocation(
            "coralnpu_hw/sw/opt/litert-micro/test/qmacc_iss_test.elf"
        )
    if not os.path.exists(elf_file):
        raise FileNotFoundError(f"ELF file not found: {elf_file}")
    await fixture.load_elf_and_lookup_symbols(elf_file, _SYMBOLS)
    await fixture.run_to_halt(timeout_cycles=50_000_000)

    values = {s: await fixture.read_word(s) for s in _SYMBOLS}
    print(
        f"qmacc_iss_test: checks={values['checks']} "
        f"mismatches=(m1:{values['lmul1_mismatches']}, "
        f"m2:{values['lmul2_mismatches']}, m4:{values['lmul4_mismatches']}, "
        f"m8:{values['lmul8_mismatches']}, mask:{values['masked_mismatches']}) "
        f"3-tap cycles: vwmacc={values['vwmacc_cycles']} vs "
        f"qmacc={values['qmacc_cycles']} "
        f"({values['vwmacc_cycles'] / max(values['qmacc_cycles'], 1):.2f}x)",
        flush=True,
    )
    assert values["done"] == 1, "program did not finish"
    assert values["checks"] > 0, values
    assert values["lmul1_mismatches"] == 0, values
    assert values["lmul2_mismatches"] == 0, values
    assert values["lmul4_mismatches"] == 0, values
    assert values["lmul8_mismatches"] == 0, values
    assert values["masked_mismatches"] == 0, values
    assert values["qmacc_cycles"] < values["vwmacc_cycles"], values


if __name__ == "__main__":
    coralflow_main()
