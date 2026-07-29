#!/usr/bin/env python3
"""rise_ext.py -- RISE-PIM as a fourth design inside pLUTo's own simulator.

Reuses (unmodified) the vendored pLUTo simulator in ../third_party/pluto
(upstream commit pinned in UPSTREAM.md):
  * memory_models.DDR4/HMC      : per-command CACTI energies + timings
  * pluto_core                  : Instruction / LUT / Workloads machinery
  * workload_* tables           : instruction queues incl. per-layer LeNet
  * pluto_sim.pLUTo             : execution-time throttling (tXAW) + energy

Adds:
  * RiseConstants  : periphery timing/energy slot (interim = paper's 90nm-
                     scaled values; final = JSON emitted by the ASAP7/OpenSTA
                     flow in risepim-syn/)
  * QueryTrace     : per-row-buffer (K, S) pairs -- the data-distribution
                     layer pLUTo's model has no place for. Real traces come
                     from the Phase-C loaders; synthetic generation from
                     (VC, VS) supports model cross-checks.
  * RisePim(pLUTo) : overrides get_energy / get_execution_time ONLY for
                     Operations.pLUTo instructions:
                        E  = sum_r [ K_r * E_ACT ] + E_PRE * rows + E_periph
                        T  = sum_r [ K_r * T_hit + (S_r - K_r) * T_miss ] / par
                     with tXAW throttling applied to the K ACTs only (misses
                     issue no ACT), inheriting pLUTo's own batching rule.

Baselines keep pLUTo's numbers untouched -> single-methodology comparisons.
"""
import json
import math
import sys

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "third_party" / "pluto" / "pluto_sim"))

from pluto_core import Operations, Workloads              # noqa: E402
from memory_models import DDR4                            # noqa: E402
from pluto_sim import pLUTo                               # noqa: E402


class RiseConstants:
    """Periphery constants. Interim values = RISE-PIM V4 (Genus 90nm ->
    Stillmaker-scaled 22nm). Replace via from_json() with ASAP7 numbers."""
    def __init__(self, t_hit_ns=17.31, t_miss_ns=3.39,
                 e_tick_nj=0.0, e_query_nj=0.0):
        self.t_hit_ns = t_hit_ns      # ACT + sense + writeback + periphery
        self.t_miss_ns = t_miss_ns    # counter-compare + OR evaluation only
        self.e_tick_nj = e_tick_nj    # periphery dynamic energy per tick
        self.e_query_nj = e_query_nj  # per-query fixed (buffer load, MUX)

    @classmethod
    def from_json(cls, path):
        with open(path) as f:
            return cls(**json.load(f))


class QueryTrace:
    """Per row-buffer batch: list of (K, S) with K = unique indices queried,
    S = max index + 1. VC/VS are DERIVED here (single definition in code)."""
    def __init__(self, ks_pairs, lut_entries):
        self.ks = list(ks_pairs)
        self.n = lut_entries

    @classmethod
    def from_vc_vs(cls, vc, vs, lut_entries, num_batches):
        k = max(1, round(vc * lut_entries))
        s = max(k, round(vs * lut_entries))
        return cls([(k, s)] * num_batches, lut_entries)

    @classmethod
    def from_index_stream(cls, batches_of_indices, lut_entries):
        ks = []
        for idxs in batches_of_indices:
            u = set(int(i) for i in idxs)
            ks.append((len(u), (max(u) + 1) if u else 0))
        return cls(ks, lut_entries)

    def vc(self):
        return sum(k for k, _ in self.ks) / (len(self.ks) * self.n)

    def vs(self):
        return sum(s for _, s in self.ks) / (len(self.ks) * self.n)


class RisePim(pLUTo):
    """Fourth config. `traces` maps instruction-queue position -> QueryTrace
    (positions without a trace fall back to (VC=1, VS=1) full sweeps)."""
    def __init__(self, workload, memory, parallelism, tXAW=13.328,
                 constants=None, traces=None):
        super().__init__("GMC", workload, memory, parallelism, tXAW)
        self.config = "RISE"
        self.k = constants or RiseConstants()
        self.traces = traces or {}

    # ---- helpers -----------------------------------------------------------
    def _batches(self, inst):
        return max(1, math.ceil(inst.input_size_bytes /
                                self.memory.row_size_bytes))

    def _trace_for(self, ix, inst):
        tr = self.traces.get(ix)
        if tr is None:
            n = inst.LUT.num_entries
            tr = QueryTrace([(n, n)] * self._batches(inst), n)
        return tr

    # ---- energy ------------------------------------------------------------
    def get_energy(self):
        E = self.memory.Energy
        s = 0.0
        for ix, inst in enumerate(self.InstructionQueue):
            rows = inst.input_size_bytes / self.memory.row_size_bytes
            if inst.op == Operations.pLUTo:
                tr = self._trace_for(ix, inst)
                hits = sum(k for k, _ in tr.ks)
                ticks = sum(s_ for _, s_ in tr.ks)
                s += (hits * E[Operations.ACT]
                      + len(tr.ks) * E[Operations.PRE]
                      + ticks * self.k.e_tick_nj
                      + len(tr.ks) * self.k.e_query_nj)
            elif inst.op == Operations.Reduction:
                t = inst.input_size_bytes / self.memory.cpu_clock / 4
                s += t * self.memory.cpu_tdp * 1e9
            else:
                s += E[inst.op] * rows
        return s

    def act_energy_only(self):
        """Activation-energy metric used by RISE-PIM Table II."""
        E, s = self.memory.Energy, 0.0
        for ix, inst in enumerate(self.InstructionQueue):
            if inst.op == Operations.pLUTo:
                tr = self._trace_for(ix, inst)
                s += sum(k for k, _ in tr.ks) * E[Operations.ACT]
        return s

    # ---- time --------------------------------------------------------------
    def get_execution_time(self):
        t_total, t_cpu = 0.0, 0.0
        lim = self.activation_limit
        for ix, inst in enumerate(self.InstructionQueue):
            if inst.op == Operations.Reduction:
                t_cpu += inst.input_size_bytes / self.memory.cpu_clock / 4
                continue
            if inst.op != Operations.pLUTo:
                par = min(self.parallelism,
                          max(1, math.ceil(inst.input_size_bytes /
                                           self.memory.row_size_bytes)))
                q = self.memory.getAPqueue_fast(
                    "GMC", inst, inst.input_size_bytes /
                    self.memory.row_size_bytes, par)
                t_total += q * self.memory.FundamentalLatencies[Operations.ACT]
                continue
            tr = self._trace_for(ix, inst)
            par = min(self.parallelism, self.memory.num_subarrays())
            # WAVE-BARRIER semantics: `par` batches run concurrently on
            # `par` subarrays; each wave completes at the barrier = the MAX
            # over its batches (real traces are heterogeneous -- the worst
            # batch governs). Conservative: greedy scheduling could only
            # improve on this.
            t_sub = 0.0
            for w in range(math.ceil(len(tr.ks) / par)):
                wave = tr.ks[w * par:(w + 1) * par]
                worst = 0.0
                for (k, s_) in wave:
                    t_q = k * self.k.t_hit_ns + (s_ - k) * self.k.t_miss_ns
                    # pLUTo's own tXAW batching rule, on ACTs (hits) only:
                    if self.tXAW != 0 and par > lim:
                        t_q += self.tXAW * (k // lim)
                    worst = max(worst, t_q)
                t_sub += worst
            t_total += t_sub
        return (t_total + t_cpu, t_cpu)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    m = DDR4()
    txaw_cases = [0.0, 13.328]
    print("=== Cross-check: RISE-PIM ImgBin row of Table II via pLUTo infra ===")
    print("targets: activation-energy reduction 23.7%, speedup 1.07x "
          "(VC=0.763, VS=0.777)\n")
    for txaw in txaw_cases:
        gmc = pLUTo("GMC", Workloads.ImgBin, m, 16, txaw)
        rise = RisePim(Workloads.ImgBin, m, 16, txaw)
        inst = rise.InstructionQueue[0]
        n = inst.LUT.num_entries
        batches = rise._batches(inst)
        rise.traces = {0: QueryTrace.from_vc_vs(0.763, 0.777, n, batches)}

        # activation-energy-only comparison (Table II's metric)
        gmc_act = n * m.Energy[Operations.ACT] * (inst.input_size_bytes /
                                                  m.row_size_bytes)
        r_act = rise.act_energy_only()
        e_red = 100.0 * (1 - r_act / gmc_act)

        t_g = gmc.get_execution_time()[0]
        t_r = rise.get_execution_time()[0]
        tr = rise.traces[0]
        print(f"tXAW={txaw:>6}: LUT={n} entries, batches={batches}, "
              f"derived VC={tr.vc():.3f} VS={tr.vs():.3f}")
        print(f"          act-energy reduction = {e_red:5.1f}%   "
              f"speedup vs GMC = {t_g / t_r:4.2f}x   "
              f"(GMC {t_g:.0f} ns -> RISE {t_r:.0f} ns)")
    print("\nNOTE: e_tick/e_query periphery energies are 0.0 placeholders "
          "until the ASAP7 JSON lands (plan 2.1) -- exactly the E_overhead "
          "slot D1/D6 require.")
