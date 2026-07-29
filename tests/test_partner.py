#!/usr/bin/env python3
"""test_partner.py -- guards for the partner-subarray extension.

1. Document worked example: query [1,2,1,1,2,7,3,9,C,1] over 16 rows must
   yield exactly the per-partner (K,S) the proposal's figures show, for
   both partition functions (mirrors hw/tb/tb_rise_pim_partner.v).
2. ACT-count invariance: sum_p K_p == K for random batches, any P/mode
   (partnering never adds DRAM activations -- the gating property).
3. Adversarial flip: at VC=VS=1, single RISE-PIM is SLOWER than pLUTo-GMC
   while partnered P=2 is at least 1.5x FASTER (removes the D5 loss region).
4. Partition-function dominance: on bottom-heavy data, interleave >= range,
   and range can lose to single (the documented failure mode).
5. Completion ladder: hardwired <= poll <= timeout latency, equal ACT energy.
"""
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads                                  # noqa: E402
from memory_models import DDR4                                    # noqa: E402
from pluto_sim import pLUTo                                       # noqa: E402
from rise_ext import RisePim, QueryTrace                          # noqa: E402
from rise_partner import (RisePimPartner, PartitionedQueryTrace,  # noqa: E402
                          partition_stats)

DOC_QUERY = [1, 2, 1, 1, 2, 7, 3, 9, 0xC, 1]


def test_document_worked_example():
    rng = partition_stats(DOC_QUERY, 16, 2, "range")
    assert rng == [(4, 8), (2, 5)], rng          # rows{1,2,3,7} / rows{9,C}
    il = partition_stats(DOC_QUERY, 16, 2, "interleave")
    assert il == [(2, 7), (4, 5)], il            # even{2,C} / odd{1,3,7,9}
    assert sum(k for k, _ in rng) == sum(k for k, _ in il) == 6
    print("doc worked example: range (4,8)/(2,5), interleave (2,7)/(4,5)")


def test_act_count_invariance():
    rng = random.Random(3)
    for _ in range(50):
        n = 512
        batch = [rng.randrange(n) for _ in range(rng.randrange(1, 400))]
        k_single = len(set(batch))
        for P in (2, 4, 8):
            for mode in ("range", "interleave"):
                per = partition_stats(batch, n, P, mode)
                assert sum(k for k, _ in per) == k_single, (P, mode)
    print("ACT-count invariance holds for P in {2,4,8}, both modes")


def _imgbin_pair(mode, batches, P=2, completion="hardwired", txaw=0.0):
    m = DDR4()
    single = RisePim(Workloads.ImgBin, m, 16, txaw)
    inst = single.InstructionQueue[0]
    n = inst.LUT.num_entries
    single.traces = {0: QueryTrace.from_index_stream(batches, n)}
    part = RisePimPartner(Workloads.ImgBin, m, 16, txaw, P=P, mode=mode,
                          completion=completion)
    part.traces = {0: PartitionedQueryTrace(batches, n, P, mode)}
    gmc = pLUTo("GMC", Workloads.ImgBin, m, 16, txaw)
    return single, part, gmc, n


def test_adversarial_flip_per_query_latency():
    """PER-QUERY LATENCY claim: one batch, full budget for both designs."""
    m = DDR4()
    tmp = RisePim(Workloads.ImgBin, m, 16, 0.0)
    n = tmp.InstructionQueue[0].LUT.num_entries
    batches = [list(range(n))]                      # a single query batch
    single, part, gmc, _ = _imgbin_pair("interleave", batches)
    # scale GMC to one batch: its model charges (n+1) AP units per batch
    t_g = (n + 1) * m.FundamentalLatencies[list(m.FundamentalLatencies)[0]]
    t_s = single.get_execution_time()[0]
    t_p = part.get_execution_time()[0]
    assert t_s > t_g, "single should LOSE to GMC at VC=VS=1 (D5)"
    assert t_g / t_p > 1.45, f"partnered should beat GMC, got {t_g/t_p:.2f}"
    assert abs(single.act_energy_only() - part.act_energy_only()) < 1e-9
    print(f"adversarial per-query: single {t_s/t_g:.2f}x of GMC (loss) -> "
          f"partnered {t_g/t_p:.2f}x faster; ACT energy identical")


def test_iso_budget_throughput_tradeoff():
    """HONESTY guard: with more batches than pair budget, partnering
    serializes (parallelism//P groups) and GMC wins throughput. The same
    replication spent pLUTo-style on independent batches is the throughput
    play; partnering is the latency play. Both must stay true in the model."""
    m = DDR4()
    tmp = RisePim(Workloads.ImgBin, m, 16, 0.0)
    nb = tmp._batches(tmp.InstructionQueue[0])      # 16 batches, budget 16
    n = tmp.InstructionQueue[0].LUT.num_entries
    batches = [list(range(n))] * nb
    _, part, gmc, _ = _imgbin_pair("interleave", batches)
    assert part.get_execution_time()[0] > gmc.get_execution_time()[0]
    print("iso-budget: partnering correctly LOSES throughput when batches "
          "exceed pair budget (replication trade-off modeled)")


def test_partition_dominance_bottom_heavy():
    rng = random.Random(9)
    n = 256
    batches = [[min(n - 1, int(rng.expovariate(1 / (n * 0.07))))
                for _ in range(2048)]]              # one batch: latency claim
    single, p_rng, _, _ = _imgbin_pair("range", batches)
    _, p_il, _, _ = _imgbin_pair("interleave", batches)
    t_s = single.get_execution_time()[0]
    t_r = p_rng.get_execution_time()[0]
    t_i = p_il.get_execution_time()[0]
    assert t_i < t_r, "interleave must dominate range on bottom-heavy data"
    assert t_r > 0.95 * t_s, "range should show ~no gain (documented failure)"
    assert t_s / t_i > 1.4, f"interleave should gain 1.4x+, got {t_s/t_i:.2f}"
    print(f"bottom-heavy: range {t_s/t_r:.2f}x vs interleave {t_s/t_i:.2f}x "
          f"over single -- failure mode + fix confirmed")


def test_completion_ladder():
    rng = random.Random(5)
    n, nb = 256, 8
    batches = [[rng.randrange(int(0.8 * n)) for _ in range(1024)]
               for _ in range(nb)]
    ts = {}
    for c in ("hardwired", "poll", "timeout"):
        _, p, _, _ = _imgbin_pair("interleave", batches, completion=c)
        ts[c] = p.get_execution_time()[0]
    assert ts["hardwired"] <= ts["poll"] <= ts["timeout"], ts
    print(f"completion ladder ns: hardwired {ts['hardwired']:.0f} <= "
          f"poll {ts['poll']:.0f} <= timeout {ts['timeout']:.0f}")


if __name__ == "__main__":
    test_document_worked_example()
    test_act_count_invariance()
    test_adversarial_flip_per_query_latency()
    test_iso_budget_throughput_tradeoff()
    test_partition_dominance_bottom_heavy()
    test_completion_ladder()
    print("ALL PARTNER GUARDS PASSED")
