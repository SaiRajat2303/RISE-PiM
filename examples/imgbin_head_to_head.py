#!/usr/bin/env python3
"""imgbin_head_to_head.py -- E1-lite: RISE-PIM (single + partnered) vs all
three pLUTo variants on ImgBin with REAL image traces.

Reports, per image: total energy (nJ), activation-energy reduction vs GMC,
and latency at saturated (par=16 == batches) and spare (par=32) subarray
budgets, nominal tFAW.

Caveats printed with the numbers: RISE periphery energies are placeholder
zeros until the ASAP7 constants land (DRAM-command energy only); partner
designs replicate the LUT 2x (capacity cost, not shown in nJ/ns).
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads, Operations
from memory_models import DDR4
from pluto_sim import pLUTo
from rise_ext import RisePim
from rise_partner import RisePimPartner
from trace_loader import load_traces, load_partitioned

TXAW = 13.328
IMAGES = ["camera.png", "grace_hopper.jpg", "baboon.jpg"]


def build(par, mode=None, P=2):
    m = DDR4()
    if mode is None:
        r = RisePim(Workloads.ImgBin, m, par, TXAW)
        r.traces = load_traces(r, "ImgBin")
        return r
    p = RisePimPartner(Workloads.ImgBin, m, par, TXAW, P=P, mode=mode)
    p.traces = load_partitioned(p, "ImgBin", P, mode)
    return p


def main():
    m = DDR4()
    for img in IMAGES:
        subprocess.run([sys.executable, str(ROOT / "traces/gen_imgbin.py"),
                        "--image", str(ROOT / "traces/_inputs" / img)],
                       check=True, capture_output=True)
        # baselines (vendored, untouched)
        base = {c: {par: pLUTo(c, Workloads.ImgBin, m, par, TXAW)
                    for par in (16, 32)} for c in ("GSA", "BSA", "GMC")}
        rise = {par: build(par) for par in (16, 32)}
        prng = {par: build(par, "range") for par in (16, 32)}
        pint = {par: build(par, "interleave") for par in (16, 32)}

        tr = rise[16].traces[0]
        ks = [k for k, _ in tr.ks]
        n = tr.n
        gmc_act = n * m.Energy[Operations.ACT] * len(tr.ks)
        t_gmc = {par: base["GMC"][par].get_execution_time()[0]
                 for par in (16, 32)}

        print(f"\n{img}  VC={tr.vc():.3f} VS={tr.vs():.3f}  "
              f"per-batch K {min(ks)}-{max(ks)}  (LUT n={n}, 16 batches)")
        print(f"{'design':12} {'E (nJ)':>8} {'act-E vs GMC':>13} "
              f"{'t@par16':>9} {'x-GMC':>6} {'t@par32':>9} {'x-GMC':>6}")
        rows = [("pLUTo-GSA", base["GSA"], None),
                ("pLUTo-BSA", base["BSA"], None),
                ("pLUTo-GMC", base["GMC"], None),
                ("RISE", rise, "act"),
                ("RISE-P2-rng", prng, "act"),
                ("RISE-P2-int", pint, "act")]
        for name, sims, kind in rows:
            e = sims[16].get_energy()
            if kind == "act":
                red = 100 * (1 - sims[16].act_energy_only() / gmc_act)
                red_s = f"-{red:5.1f}%"
            else:
                red_s = "--"
            t16 = sims[16].get_execution_time()[0]
            t32 = sims[32].get_execution_time()[0]
            print(f"{name:12} {e:8.1f} {red_s:>13} "
                  f"{t16:9.0f} {t_gmc[16]/t16:6.2f} "
                  f"{t32:9.0f} {t_gmc[32]/t32:6.2f}")
    print("\n(nominal tFAW; RISE periphery energy = placeholder 0 until "
          "ASAP7 constants; partner designs cost 2x LUT capacity)")


if __name__ == "__main__":
    main()
