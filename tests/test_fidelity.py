#!/usr/bin/env python3
"""test_fidelity.py -- the two behavioral guards of rise-pim-eval.

Guard 1 (baseline fidelity): the vendored, unmodified pLUTo simulator must
reproduce the upstream-shipped pysim_reference/*.csv rows. This is the
sentence in the paper: 'our framework first reproduces pLUTo's published
results exactly before reporting anything new.'

Guard 2 (extension cross-check): the RisePim model, fed a trace matching
ImgBin's characterization (VC=0.763, VS=0.777), must land on Table II's
row: ~23.7% activation-energy reduction, ~1.07x speedup at tXAW=0.

Runnable standalone (python3 tests/test_fidelity.py) or via pytest.
"""
import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads, pluto_configs, Operations   # noqa: E402
from memory_models import DDR4                                # noqa: E402
from pluto_sim import pLUTo                                   # noqa: E402
from rise_ext import RisePim, QueryTrace                      # noqa: E402

REF = ROOT / "third_party" / "pluto" / "pluto_sim" / "pysim_reference"


def _load_reference(config):
    rows = {}
    with open(REF / f"pysim_{config}.csv") as f:
        for r in csv.DictReader(f):
            key = (r["workload"].strip(), r["memory"].strip(),
                   int(r["parallelism"]), float(r["tXAW"]))
            rows[key] = (float(r["energy (nJ)"]),
                         float(r["execution time (ns)"]))
    return rows


def test_baseline_fidelity_ddr4():
    """Every DDR4 reference row, all three configs, must reproduce."""
    mem = DDR4()
    checked = 0
    for config in pluto_configs:
        ref = _load_reference(config)
        for (wname, mname, p, txaw), (e_ref, t_ref) in ref.items():
            if mname != "DDR4":
                continue
            w = Workloads[wname]
            sim = pLUTo(config, w, mem, p, txaw)
            e = sim.get_energy()
            t = sim.get_execution_time()[0]
            assert math.isclose(e, e_ref, rel_tol=0, abs_tol=5e-4), \
                f"{config}/{wname}/p={p}/tXAW={txaw}: energy {e} != {e_ref}"
            assert math.isclose(t, t_ref, rel_tol=0, abs_tol=5e-4), \
                f"{config}/{wname}/p={p}/tXAW={txaw}: time {t} != {t_ref}"
            checked += 1
    print(f"baseline fidelity: {checked} reference rows reproduced exactly")
    assert checked > 100


def test_rise_imgbin_crosscheck():
    """RISE trace at (VC=0.763, VS=0.777) lands on Table II's ImgBin row."""
    mem = DDR4()
    gmc = pLUTo("GMC", Workloads.ImgBin, mem, 16, 0.0)
    rise = RisePim(Workloads.ImgBin, mem, 16, 0.0)
    inst = rise.InstructionQueue[0]
    n = inst.LUT.num_entries
    rise.traces = {0: QueryTrace.from_vc_vs(0.763, 0.777, n,
                                            rise._batches(inst))}
    gmc_act = n * mem.Energy[Operations.ACT] * (inst.input_size_bytes /
                                                mem.row_size_bytes)
    e_red = 100.0 * (1 - rise.act_energy_only() / gmc_act)
    speedup = gmc.get_execution_time()[0] / rise.get_execution_time()[0]
    print(f"RISE ImgBin: act-energy reduction {e_red:.1f}% "
          f"(target 23.7), speedup {speedup:.2f}x (target 1.07)")
    assert abs(e_red - 23.7) < 0.5      # K rounding: 195/256 = 0.762
    assert abs(speedup - 1.07) < 0.02


if __name__ == "__main__":
    test_baseline_fidelity_ddr4()
    test_rise_imgbin_crosscheck()
    print("ALL GUARDS PASSED")
