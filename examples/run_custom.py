#!/usr/bin/env python3
"""run_custom.py -- template for your own RISE-PIM simulation runs.

Run from the repository root:  python3 examples/run_custom.py
Swap the workload, memory (DDR4/HMC), trace source, P/mode/completion as
needed. Numbers are citable only when the trace is real (see traces/).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads
from memory_models import DDR4, HMC
from pluto_sim import pLUTo
from rise_ext import RisePim, QueryTrace
from rise_partner import RisePimPartner, PartitionedQueryTrace

mem, par, txaw = DDR4(), 16, 13.328

gmc = pLUTo("GMC", Workloads.ImgBin, mem, par, txaw)   # upstream, untouched

rise = RisePim(Workloads.ImgBin, mem, par, txaw)
inst = rise.InstructionQueue[0]
n, nb = inst.LUT.num_entries, rise._batches(inst)
batches = [[i % 200 for i in range(1000)]] * nb        # your index streams
rise.traces = {0: QueryTrace.from_index_stream(batches, n)}

pp = RisePimPartner(Workloads.ImgBin, mem, par, txaw,
                    P=2, mode="interleave", completion="hardwired")
pp.traces = {0: PartitionedQueryTrace(batches, n, 2, "interleave")}

for name, sim in [("GMC", gmc), ("RISE", rise), ("RISE-P2", pp)]:
    print(f"{name:8} {sim.get_energy():12.1f} nJ   "
          f"{sim.get_execution_time()[0]:12.1f} ns")
print(f"derived VC={rise.traces[0].vc():.3f}  VS={rise.traces[0].vs():.3f}  "
      f"(one definition, in code)")
