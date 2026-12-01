#!/usr/bin/env python3
"""test_query_model.py -- guards for rise_sim/query_model.py (the model every
paper number comes from).

  1. Baseline fidelity: the per-query pLUTo formulas equal the vendored
     simulator (time at par=1 and par=16 with nominal tFAW, and energy) for
     all three variants.
  2. Legacy equivalence: RISE-G equals the original RisePim extension
     (which omits the final precharge slot) to the last digit.
  3. pLUTo's published worked example and the repeated-value case.
  4. Partition invariants (activations conserved, interleave spans bounded).
  5. Closed-form identity: mean per-query time is exactly the paper's
     equation evaluated at (VC, VS) -- what makes the tables verifiable.
  6. Scheduling bounds: barrier >= greedy >= perfectly balanced.
"""
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads                               # noqa: E402
from memory_models import DDR4                                 # noqa: E402
from pluto_sim import pLUTo                                    # noqa: E402
from rise_ext import RisePim, QueryTrace                       # noqa: E402
import query_model as qm                                       # noqa: E402

PER = qm.Periphery(d_hit_ns=17.31 - 14.16, t_miss_ns=3.39)


def _rand_pres(seed=7, nb=16, n=256, per_batch=8192, scale=0.2):
    rng = np.random.default_rng(seed)
    idx = np.minimum(n - 1, rng.exponential(scale * n, nb * per_batch)).astype(int)
    return qm.presence_matrix(idx, n, per_batch), idx


def test_baseline_fidelity():
    mem, tech = DDR4(), qm.Tech()
    for cfg in ("GSA", "BSA", "GMC"):
        sim1 = pLUTo(cfg, Workloads.ImgBin, mem, 1, 0.0)
        inst = sim1.InstructionQueue[0]
        n, nb = inst.LUT.num_entries, int(inst.input_size_bytes / mem.row_size_bytes)
        t, e, _ = qm.pluto_cost(cfg, n, nb, tech, 0.0)
        assert math.isclose(t.sum(), sim1.get_execution_time()[0], rel_tol=1e-12)
        assert math.isclose(e.sum(), sim1.get_energy(), rel_tol=1e-12)
        sim16 = pLUTo(cfg, Workloads.ImgBin, mem, 16, qm.TFAW_NOMINAL_NS)
        t16, _, _ = qm.pluto_cost(cfg, n, nb, tech, qm.TFAW_NOMINAL_NS)
        assert math.isclose(t16[0], sim16.get_execution_time()[0], rel_tol=1e-12)
    print("query model == vendored pLUTo simulator (GSA/BSA/GMC, time+energy)")


def test_legacy_equivalence():
    mem, tech = DDR4(), qm.Tech()
    pres, idx = _rand_pres()
    k, s = qm.ks(pres)
    rise = RisePim(Workloads.ImgBin, mem, 1, 0.0)
    rise.traces = {0: QueryTrace(list(zip(k.tolist(), s.tolist())), 256)}
    t, e = qm.rise_cost(k, s, "G", tech, PER)
    assert math.isclose((t - tech.t).sum(), rise.get_execution_time()[0], rel_tol=1e-12)
    assert math.isclose(e.sum(), rise.get_energy(), rel_tol=1e-12)
    print("RISE-G == legacy RisePim (+ one precharge slot per query)")


def test_worked_examples():
    pres = qm.presence_matrix([1, 0, 1, 3], 512, 4)
    k, s = qm.ks(pres)
    assert (k[0], s[0]) == (3, 4)            # 3 activations, exit after row 3
    pres = qm.presence_matrix([5, 5, 5, 5], 512, 4)
    k, s = qm.ks(pres)
    assert (k[0], s[0]) == (1, 6)            # one activation serves all four
    print("worked examples: [1,0,1,3] -> K=3,S=4 ; [5,5,5,5] -> K=1,S=6")


def test_partition_invariants():
    pres, _ = _rand_pres(seed=3)
    k, s = qm.ks(pres)
    for P in (2, 4):
        for mode in ("interleave", "range"):
            kp, sp = qm.ks_partitioned(pres, P, mode)
            assert (kp.sum(axis=1) == k).all()          # each index served once
        _, sp = qm.ks_partitioned(pres, P, "interleave")
        assert (sp.max(axis=1) <= np.ceil(s / P)).all()
    print("partition invariants: activations conserved; interleave span <= ceil(S/P)")


def test_closed_form_identity():
    tech = qm.Tech()
    pres, _ = _rand_pres(seed=11, n=512, per_batch=7281)
    c = qm.coverage(pres)
    k, s = qm.ks(pres)
    n = 512
    tb = qm.rise_cost(k, s, "B", tech, PER)[0].mean()
    tg = qm.rise_cost(k, s, "G", tech, PER)[0].mean()
    eq_b = n * (c["vc"] * (2 * tech.t + PER.d_hit_ns) + (c["vs"] - c["vc"]) * PER.t_miss_ns)
    eq_g = n * (c["vc"] * (tech.t + PER.d_hit_ns) + (c["vs"] - c["vc"]) * PER.t_miss_ns) + tech.t
    assert math.isclose(tb, eq_b, rel_tol=1e-12) and math.isclose(tg, eq_g, rel_tol=1e-12)
    print("closed form: mean query time == equation evaluated at (VC, VS)")


def test_scheduling_bounds():
    rng = np.random.default_rng(5)
    t = rng.uniform(100, 3000, 64)
    for par in (4, 16):
        b, g = qm.barrier_time(t, par), qm.greedy_time(t, par)
        assert b >= g - 1e-9 >= t.sum() / par - 1e-9
    assert math.isclose(qm.barrier_time(np.full(32, 5.0), 16), 10.0)
    print("scheduling: barrier >= greedy >= balanced lower bound")


if __name__ == "__main__":
    test_baseline_fidelity()
    test_legacy_equivalence()
    test_worked_examples()
    test_partition_invariants()
    test_closed_form_identity()
    test_scheduling_bounds()
    print("ALL QUERY-MODEL GUARDS PASSED")
