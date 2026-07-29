#!/usr/bin/env python3
"""test_workload_smoke.py -- mechanical coverage + conservative-fallback guards.

1. Every pLUTo workload skeleton executes end-to-end through RisePim and
   RisePimPartner (no traces attached).
2. The pLUTo-op census of each skeleton is pinned. This locks structural
   facts the paper relies on (LeNet's 14 per-layer LUT instructions; the
   VecAdd workloads containing ZERO LUT ops -- nothing for RISE-PIM to
   accelerate, stated honestly). A re-vendor that changes the census
   fails here first.
3. Conservative-fallback property: with no trace, RisePim assumes a full
   sweep (VC=VS=1) at T_hit and therefore must be SLOWER than pLUTo-GMC
   on every skeleton containing LUT ops. Missing data can only make
   RISE-PIM look worse, never better.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads, Operations      # noqa: E402
from memory_models import DDR4                    # noqa: E402
from pluto_sim import pLUTo                       # noqa: E402
from rise_ext import RisePim                      # noqa: E402
from rise_partner import RisePimPartner           # noqa: E402

EXPECTED_PLUTO_OPS = {
    "VecAdd4_KSA": 0, "VecAdd8": 0, "VecMulQ8": 4, "VecMulQ16": 16,
    "CRC8": 1, "CRC16": 1, "CRC32": 1, "Salsa20": 1, "VMPC": 4,
    "BitWiseOps": 1, "BitCount": 1, "BitCount_short": 1,
    "ImgBin": 1, "ColorGrade": 1, "LeNet4": 14, "LeNet1": 14,
}


def test_all_skeletons_execute_and_census():
    m = DDR4()
    for w in Workloads:
        r = RisePim(w, m, 16, 13.328)
        p = RisePimPartner(w, m, 16, 13.328, P=2, mode="interleave")
        for sim in (r, p):
            e, (t, _) = sim.get_energy(), sim.get_execution_time()
            assert e >= 0 and t >= 0, w.name
        nops = sum(1 for i in r.InstructionQueue
                   if i.op == Operations.pLUTo)
        assert nops == EXPECTED_PLUTO_OPS[w.name], (
            f"{w.name}: pLUTo-op census changed "
            f"({nops} != {EXPECTED_PLUTO_OPS[w.name]}) -- re-vendor drift?")
    print(f"all {len(list(Workloads))} skeletons execute; census pinned "
          f"(incl. LeNet=14, VecAdd*=0)")


def test_conservative_fallback_never_flatters():
    m = DDR4()
    checked = 0
    for w in Workloads:
        if EXPECTED_PLUTO_OPS[w.name] == 0:
            continue
        t_rise = RisePim(w, m, 16, 13.328).get_execution_time()[0]
        t_gmc = pLUTo("GMC", w, m, 16, 13.328).get_execution_time()[0]
        assert t_rise >= t_gmc, (
            f"{w.name}: traceless RISE ({t_rise:.0f} ns) beat GMC "
            f"({t_gmc:.0f} ns) -- fallback is no longer conservative")
        checked += 1
    print(f"conservative fallback verified on {checked} LUT-bearing "
          f"skeletons: no trace => no win")


if __name__ == "__main__":
    test_all_skeletons_execute_and_census()
    test_conservative_fallback_never_flatters()
    print("ALL WORKLOAD SMOKE GUARDS PASSED")
