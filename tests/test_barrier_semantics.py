#!/usr/bin/env python3
"""Barrier guard: with heterogeneous batches, instruction latency is
governed by the WORST batch in each wave, never by the first or the mean.
(Found by the first real-image trace: camera.png's batch 0 is sky, K=14,
while its worst batch has K=252.)"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads                       # noqa: E402
from memory_models import DDR4                         # noqa: E402
from rise_ext import RisePim, QueryTrace               # noqa: E402


def test_worst_batch_governs():
    m = DDR4()
    r = RisePim(Workloads.ImgBin, m, 16, 0.0)
    n = r.InstructionQueue[0].LUT.num_entries
    light = list(range(10))                 # K=10, S=10
    heavy = list(range(n))                  # K=n, S=n
    # one wave of 16: 15 light + 1 heavy -> latency == heavy batch alone
    r.traces = {0: QueryTrace.from_index_stream([light]*15 + [heavy], n)}
    t_mixed = r.get_execution_time()[0]
    r.traces = {0: QueryTrace.from_index_stream([heavy]*16, n)}
    t_heavy = r.get_execution_time()[0]
    assert abs(t_mixed - t_heavy) < 1e-6, (t_mixed, t_heavy)
    # two waves at par=8: exactly 2x one wave for uniform heavy batches
    r8 = RisePim(Workloads.ImgBin, m, 8, 0.0)
    r8.traces = {0: QueryTrace.from_index_stream([heavy]*16, n)}
    assert abs(r8.get_execution_time()[0] - 2*t_heavy) < 1e-6
    print("barrier semantics: worst batch governs; waves serialize correctly")


if __name__ == "__main__":
    test_worst_batch_governs()
    print("BARRIER GUARD PASSED")
