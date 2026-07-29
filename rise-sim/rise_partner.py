#!/usr/bin/env python3
"""rise_partner.py -- Partner-Subarray RISE-PIM inside pLUTo's framework.

Extends rise_ext.RisePim with P-way partitioned sweeps over replicated LUTs
(the 'partner subarray' mechanism). Key modeled properties:

  * ACT-count invariance: each unique index is served by exactly one
    partner, so DRAM activation energy stays at K regardless of P. This is
    what gating buys: pLUTo Sec 5.6's cross-subarray partitioning multiplies
    activation energy P-fold because it cannot gate.
  * Latency = join over partners:  max_p [K_p*T_hit + (S_p-K_p)*T_miss]
    + merge + completion-signaling + T_pre.
  * Merge cost from pLUTo's OWN primitives (single-methodology rule):
    one inter-subarray row move (AAP, 3 AP units) + one in-DRAM OR of the
    disjoint partial outputs (12 AP units), latencies/energies from the
    vendored memory model.
  * Subarray budget honesty: a P-partnered query consumes P subarrays, so
    concurrent batches = parallelism // P (replication spends parallelism
    on latency instead of throughput).
  * Completion signaling (the fence ladder, see design notes):
      'hardwired' : pair-done AND wired to the local controller; no cost.
      'poll'      : memory-controller status-register read per batch
                    (+READ latency and energy).
      'timeout'   : controller assumes worst-case partition span N/P;
                    energy keeps early-exit savings, latency does not.
  * Partition functions: 'range' (the proposal's odd/even halves) and
    'interleave' (mod-P; load-balanced under concentrated distributions).

Storage cost (P-fold LUT replication) is a capacity effect, reported by
`replication_factor` for the paper's accounting; it does not enter nJ/ns.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rise_ext import RisePim, RiseConstants, QueryTrace          # noqa: E402
from pluto_core import Operations                                # noqa: E402


def partition_stats(indices, n, P, mode):
    """Per-partition (K_p, S_p) for one query batch.
    S_p counts this partner's sweep ticks up to its last pending index."""
    out = []
    for p in range(P):
        if mode == "range":
            lo, hi = p * n // P, (p + 1) * n // P
            sub = [i for i in indices if lo <= i < hi]
            k = len(set(sub))
            s = (max(sub) - lo + 1) if sub else 0
        elif mode == "interleave":
            sub = [i for i in indices if i % P == p]
            k = len(set(sub))
            s = ((max(sub) - p) // P + 1) if sub else 0
        else:
            raise ValueError(mode)
        out.append((k, s))
    return out


class PartitionedQueryTrace:
    """Per-batch, per-partition (K_p, S_p). Built from raw index batches so
    the partition function is applied by ONE implementation (the same code
    also yields single-sweep VC/VS -- definition frozen once)."""
    def __init__(self, batches_of_indices, lut_entries, P, mode):
        self.n = lut_entries
        self.P = P
        self.mode = mode
        self.batches = [list(b) for b in batches_of_indices]
        self.per = [partition_stats(b, lut_entries, P, mode)
                    for b in self.batches]
        self.single = QueryTrace.from_index_stream(self.batches, lut_entries)

    def vc(self):
        return self.single.vc()

    def vs(self):
        return self.single.vs()


class RisePimPartner(RisePim):
    """P-way partnered RISE-PIM. traces: instr index -> PartitionedQueryTrace."""

    # merge = 1 inter-subarray move (AAP = 3 AP units) + 1 in-DRAM OR
    # (12 AP units), per pLUTo's own getAPqueue_fast accounting.
    MERGE_AP_UNITS = 3 + 12

    def __init__(self, workload, memory, parallelism, tXAW=13.328,
                 constants=None, traces=None, P=2, mode="interleave",
                 completion="hardwired"):
        super().__init__(workload, memory, parallelism, tXAW,
                         constants=constants, traces=traces)
        assert P >= 1 and (P & (P - 1)) == 0, "P must be a power of two"
        assert completion in ("hardwired", "poll", "timeout")
        self.P = P
        self.mode = mode
        self.completion = completion
        self.config = f"RISE-P{P}-{mode[:3]}-{completion[:4]}"

    # ---- accounting helpers -------------------------------------------------
    def replication_factor(self):
        return self.P

    def _merge_time_ns(self):
        if self.P == 1:
            return 0.0
        # merge tree of depth log2(P): each level = move + OR
        return (self.MERGE_AP_UNITS
                * self.memory.FundamentalLatencies[Operations.ACT]
                * int(math.log2(self.P)))

    def _merge_energy_nj(self, n_batches):
        if self.P == 1:
            return 0.0
        per_level = (self.memory.Energy[Operations.AAP]
                     + self.memory.Energy[Operations.OR])
        return per_level * int(math.log2(self.P)) * n_batches

    def _completion_time_ns(self):
        if self.completion == "poll":
            return self.memory.FundamentalLatencies[Operations.READ]
        return 0.0

    def _completion_energy_nj(self, n_batches):
        if self.completion == "poll":
            return self.memory.Energy[Operations.READ] * n_batches
        return 0.0

    # ---- energy --------------------------------------------------------------
    def get_energy(self):
        E = self.memory.Energy
        s = 0.0
        for ix, inst in enumerate(self.InstructionQueue):
            rows = inst.input_size_bytes / self.memory.row_size_bytes
            if inst.op != Operations.pLUTo:
                if inst.op == Operations.Reduction:
                    t = inst.input_size_bytes / self.memory.cpu_clock / 4
                    s += t * self.memory.cpu_tdp * 1e9
                else:
                    s += E[inst.op] * rows
                continue
            tr = self.traces.get(ix)
            if tr is None:                       # no trace -> degenerate full
                n = inst.LUT.num_entries
                nb = max(1, math.ceil(rows))
                tr = PartitionedQueryTrace([list(range(n))] * nb, n,
                                           self.P, self.mode)
            nb = len(tr.per)
            hits = sum(k for batch in tr.per for k, _ in batch)   # == K total
            ticks = sum(s_ for batch in tr.per for _, s_ in batch)
            s += (hits * E[Operations.ACT]
                  + self.P * nb * E[Operations.PRE]     # each partner PREs
                  + ticks * self.k.e_tick_nj
                  + self.P * nb * self.k.e_query_nj
                  + self._merge_energy_nj(nb)
                  + self._completion_energy_nj(nb))
        return s

    def act_energy_only(self):
        E, s = self.memory.Energy, 0.0
        for ix, inst in enumerate(self.InstructionQueue):
            if inst.op == Operations.pLUTo and ix in self.traces:
                tr = self.traces[ix]
                s += sum(k for b in tr.per for k, _ in b) * E[Operations.ACT]
        return s

    # ---- time ----------------------------------------------------------------
    def get_execution_time(self):
        t_total, t_cpu = 0.0, 0.0
        lim = self.activation_limit
        for ix, inst in enumerate(self.InstructionQueue):
            if inst.op == Operations.Reduction:
                t_cpu += inst.input_size_bytes / self.memory.cpu_clock / 4
                continue
            if inst.op != Operations.pLUTo:
                par = min(self.parallelism, max(1, math.ceil(
                    inst.input_size_bytes / self.memory.row_size_bytes)))
                q = self.memory.getAPqueue_fast(
                    "GMC", inst,
                    inst.input_size_bytes / self.memory.row_size_bytes, par)
                t_total += q * self.memory.FundamentalLatencies[Operations.ACT]
                continue
            tr = self.traces.get(ix)
            if tr is None:
                n = inst.LUT.num_entries
                nb = max(1, math.ceil(inst.input_size_bytes /
                                      self.memory.row_size_bytes))
                tr = PartitionedQueryTrace([list(range(n))] * nb, n,
                                           self.P, self.mode)
            # subarray budget: P subarrays per batch -> `groups` pairs run
            # concurrently; WAVE-BARRIER over heterogeneous batches (max of
            # pair-max within each wave). Pair merges overlap across groups,
            # so merge/completion latency is charged once per wave.
            groups = max(1, min(self.parallelism,
                                self.memory.num_subarrays()) // self.P)
            t_i = 0.0
            for w in range(math.ceil(len(tr.per) / groups)):
                wave = tr.per[w * groups:(w + 1) * groups]
                worst = 0.0
                for batch in wave:
                    for (k, s_) in batch:
                        if self.completion == "timeout":
                            s_ = tr.n // self.P      # worst-case span
                        t_p = (k * self.k.t_hit_ns
                               + (s_ - k) * self.k.t_miss_ns)
                        if self.tXAW != 0 and groups * self.P > lim:
                            t_p += self.tXAW * (k // lim)
                        worst = max(worst, t_p)
                t_i += (worst + self._merge_time_ns()
                        + self._completion_time_ns())
            t_total += t_i
        return (t_total + t_cpu, t_cpu)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    from pluto_core import Workloads
    from memory_models import DDR4
    from pluto_sim import pLUTo
    import random

    m = DDR4()
    gmc = pLUTo("GMC", Workloads.ImgBin, m, 16, 0.0)
    single = RisePim(Workloads.ImgBin, m, 16, 0.0)
    inst = single.InstructionQueue[0]
    n = inst.LUT.num_entries
    nb = single._batches(inst)

    rng = random.Random(11)
    # single-batch scenarios: the partner mechanism is a PER-QUERY LATENCY
    # play; multi-batch throughput belongs to plain SALP (see the iso-budget
    # guard in tests/test_partner.py).
    scenarios = {
        "bottom-heavy": [[min(n - 1, int(rng.expovariate(1 / (n * 0.07))))
                          for _ in range(4096)]],
        "adversarial (VC=VS=1)": [list(range(n))],
    }
    t_gmc_1 = (n + 1) * m.FundamentalLatencies[
        list(m.FundamentalLatencies)[0]]
    print(f"ImgBin skeleton: LUT={n}, per-query GMC ref {t_gmc_1:.0f} ns")
    for name, batches in scenarios.items():
        single.traces = {0: QueryTrace.from_index_stream(batches, n)}
        t1 = single.get_execution_time()[0]
        line = [f"{name:22} single {t1:7.0f} ns"]
        for mode in ("range", "interleave"):
            pp = RisePimPartner(Workloads.ImgBin, m, 16, 0.0,
                                P=2, mode=mode)
            pp.traces = {0: PartitionedQueryTrace(batches, n, 2, mode)}
            t2 = pp.get_execution_time()[0]
            line.append(f"{mode[:5]}-P2 {t2:7.0f} ns ({t1 / t2:4.2f}x)")
        print("  " + " | ".join(line))
    print("(ACT energy identical across all of the above -- the invariance "
          "property; storage = 2x replication)")
