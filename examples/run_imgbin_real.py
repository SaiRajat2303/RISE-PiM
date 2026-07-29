#!/usr/bin/env python3
"""First real-data RISE-PIM runs: ImgBin on actual photographs."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads
from memory_models import DDR4
from pluto_sim import pLUTo
from rise_ext import RisePim
from rise_partner import RisePimPartner
from trace_loader import load_traces, load_partitioned

m, par, txaw = DDR4(), 16, 0.0
for img in ["camera.png", "grace_hopper.jpg", "baboon.jpg"]:
    subprocess.run([sys.executable, str(ROOT / "traces/gen_imgbin.py"),
                    "--image", str(ROOT / "traces/_inputs" / img)],
                   check=True, capture_output=True)
    gmc = pLUTo("GMC", Workloads.ImgBin, m, par, txaw)
    rise = RisePim(Workloads.ImgBin, m, par, txaw)
    rise.traces = load_traces(rise, "ImgBin")
    tr = rise.traces[0]
    ks = [k for k, _ in tr.ks]
    t_g, t_s = gmc.get_execution_time()[0], rise.get_execution_time()[0]
    n = tr.n
    e_red = 100 * (1 - tr.vc())        # activation-energy reduction = 1-VC
    print(f"{img:18} VC={tr.vc():.3f} VS={tr.vs():.3f}  "
          f"per-batch K: {min(ks)}-{max(ks)}")
    line = [f"  vs GMC: single {t_g/t_s:4.2f}x, act-E -{e_red:4.1f}%"]
    for mode in ("range", "interleave"):
        pp = RisePimPartner(Workloads.ImgBin, m, par, txaw, P=2, mode=mode)
        pp.traces = load_partitioned(pp, "ImgBin", 2, mode)
        line.append(f"{mode[:5]}-P2 {t_g/pp.get_execution_time()[0]:4.2f}x")
    print(" | ".join(line))
