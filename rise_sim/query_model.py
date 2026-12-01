#!/usr/bin/env python3
"""query_model.py -- per-query cost model for every design in the paper.

One place, one set of constants, one definition of every metric.

A *query* is one source row buffer's worth of LUT indices (a "batch").
For a query against an N-row LUT:
    K = number of distinct indices present            (rows that must fire)
    S = largest index present + 1                     (span of the sweep)
Value Coverage  VC     = mean_b(K_b) / N     (energy lever)
Value Span      VS     = mean_b(S_b) / N     (latency lever)
Tail coverage   VC_max = max_b(K_b)  / N     (governs barrier latency)
These are the ONLY definitions used by characterization, model and paper.

DRAM constants come from the vendored, unmodified pLUTo memory model
(third_party/pluto/pluto_sim/memory_models.py): t = 14.16 ns per command
slot, E_ACT, E_PRE, E_AP. pLUTo baselines use pLUTo's own formulas:
    GSA: T = 4N t          E = 2N E_AP        (destructive read + reload)
    BSA: T = 2N t          E =  N E_AP        (ACT+PRE per row)
    GMC: T = (N+1) t       E =  N E_ACT + E_PRE
RISE-PIM is a sweep *front end* (counter, match, bitmask, early exit) that
sits on a pLUTo back end; the back end fixes what one hit costs:
    RISE-B (buffered back end, stock 1T1C array, pLUTo-BSA capture path):
        hit = ACT + PRE          T = K(2t + d_hit) + (S-K) t_miss
                                 E = K E_AP
    RISE-G (gated-cell back end, pLUTo-GMC 2T1C array):
        hit = ACT, one final PRE T = K(t + d_hit) + (S-K) t_miss + t
                                 E = K E_ACT + E_PRE
d_hit / t_miss are periphery constants (constants/risepim_periphery.json).
Periphery energy (e_tick per sweep tick, e_hit per hit, e_query per query) is added to
RISE-PIM only; pLUTo's published model charges its match logic nothing.

Ablations (same back end):
    selective-only : gate activations, no early exit  -> S := N
    early-exit-only: stop at the span, no gating      -> K := S
Partner sweeps (P replicas, index space partitioned 'interleave' or 'range'):
    T = max_p T_p + merge,  activations stay at K (each index served once)
Split-sweep baseline (ungated pLUTo sweep split over P replicas):
    T = (N/P) * tick + merge,  activations stay at N
tFAW: pLUTo's own throttling rule (tXAW * (ops // 4) when more than 4
subarrays run in parallel) applied to each design's command count.
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
from pluto_core import Operations                    # noqa: E402
from memory_models import DDR4                       # noqa: E402

TFAW_NOMINAL_NS = 13.328          # pLUTo's nominal tXAW
ACT_LIMIT = 4                     # pLUTo's activation_limit
MERGE_AP_UNITS = 3 + 12           # inter-subarray move (AAP) + in-DRAM OR


@dataclass
class Periphery:
    d_hit_ns: float = 3.15        # added to a hit tick (17.31 - 14.16)
    t_miss_ns: float = 3.39       # one miss tick (counter-compare-OR)
    e_tick_nj: float = 0.0        # RISE-only periphery energy per sweep tick
    e_hit_nj: float = 0.0         # RISE-only periphery energy per hit tick
    e_query_nj: float = 0.0       # RISE-only periphery energy per query

    @classmethod
    def from_json(cls, path):
        d = json.loads(Path(path).read_text())
        if "d_hit_ns" not in d and "t_hit_ns" in d:      # legacy schema
            d["d_hit_ns"] = d.pop("t_hit_ns") - DDR4.FundamentalLatencies[
                Operations.ACT]
        return cls(**{k: d[k] for k in
                      ("d_hit_ns", "t_miss_ns", "e_tick_nj", "e_hit_nj",
                       "e_query_nj")
                      if k in d})


def default_periphery():
    p = ROOT / "constants" / "risepim_periphery.json"
    return Periphery.from_json(p) if p.exists() else Periphery()


class Tech:
    def __init__(self, mem=None):
        m = mem or DDR4()
        self.t = m.FundamentalLatencies[Operations.ACT]
        self.e_act = m.Energy[Operations.ACT]
        self.e_pre = m.Energy[Operations.PRE]
        self.e_ap = m.Energy[Operations.AP]
        self.e_merge = m.Energy[Operations.AAP] + m.Energy[Operations.OR]
        self.t_merge = MERGE_AP_UNITS * self.t
        self.row_bytes = m.row_size_bytes


# ------------------------------------------------------------ statistics ----
def presence_matrix(idx, n, per_batch, drop_partial=True):
    """(batches, n) boolean: does batch b query LUT row v?"""
    idx = np.asarray(idx).reshape(-1)
    nb = len(idx) // per_batch
    if not drop_partial and len(idx) % per_batch:
        nb += 1
    if nb == 0:
        raise ValueError("trace shorter than one row buffer")
    idx = idx[:nb * per_batch]
    if idx.size and (idx.min() < 0 or idx.max() >= n):
        raise ValueError("index outside LUT range")
    pres = np.zeros((nb, n), dtype=bool)
    b = np.repeat(np.arange(nb), per_batch)[:idx.size]
    pres[b, idx.astype(np.int64)] = True
    return pres


def _ks(pres):
    k = pres.sum(axis=1)
    n = pres.shape[1]
    last = n - np.argmax(pres[:, ::-1], axis=1)
    return k, np.where(k > 0, last, 0)


def ks(pres):
    """Per-batch (K, S) for a single sweep."""
    return _ks(pres)


def ks_partitioned(pres, P, mode):
    """Per-batch, per-partner (K_p, S_p): arrays of shape (batches, P)."""
    n = pres.shape[1]
    K, S = [], []
    for p in range(P):
        sub = pres[:, p::P] if mode == "interleave" else \
            pres[:, p * n // P:(p + 1) * n // P]
        k, s = _ks(sub)
        K.append(k)
        S.append(s)
    return np.stack(K, 1), np.stack(S, 1)


def coverage(pres):
    k, s = ks(pres)
    n = pres.shape[1]
    return dict(n=int(n), batches=int(len(k)),
                vc=float(k.mean() / n), vs=float(s.mean() / n),
                vc_max=float(k.max() / n), vs_max=float(s.max() / n),
                vc_min=float(k.min() / n),
                vc_pooled=float(pres.any(axis=0).sum() / n))


# ----------------------------------------------------------------- costs ----
def _throttle(ops, tfaw):
    return tfaw * (np.asarray(ops) // ACT_LIMIT) if tfaw else 0.0


def pluto_cost(config, n, nb, tech, tfaw=0.0):
    """Per-query (time ns, energy nJ, activations) arrays for a baseline."""
    ops = {"GSA": 4 * n, "BSA": 2 * n, "GMC": n + 1}[config]
    e = {"GSA": 2 * n * tech.e_ap, "BSA": n * tech.e_ap,
         "GMC": n * tech.e_act + tech.e_pre}[config]
    acts = {"GSA": 2 * n, "BSA": n, "GMC": n}[config]
    t = ops * tech.t + _throttle(ops, tfaw)
    one = np.ones(nb)
    return t * one, e * one, acts * one


def rise_cost(k, s, backend, tech, per, tfaw=0.0):
    """Per-sweep (time, energy) for K hits within S ticks on a back end."""
    k = np.asarray(k, dtype=float)
    s = np.asarray(s, dtype=float)
    if backend == "B":
        t = k * (2 * tech.t + per.d_hit_ns) + (s - k) * per.t_miss_ns
        t = t + _throttle(2 * k, tfaw)
        e = k * tech.e_ap
    elif backend == "G":
        t = k * (tech.t + per.d_hit_ns) + (s - k) * per.t_miss_ns + tech.t
        t = t + _throttle(k + 1, tfaw)
        e = k * tech.e_act + tech.e_pre
    else:
        raise ValueError(backend)
    e = e + s * per.e_tick_nj + k * per.e_hit_nj + per.e_query_nj
    return t, e


def design_costs(pres, tech=None, per=None, tfaw=0.0, partners=(2, 4)):
    """All designs for one trace -> {name: dict(t=, e=, acts=)} per query."""
    tech = tech or Tech()
    per = per or default_periphery()
    nb, n = pres.shape
    k, s = ks(pres)
    out = {}
    for c in ("GSA", "BSA", "GMC"):
        t, e, a = pluto_cost(c, n, nb, tech, tfaw)
        out[f"pLUTo-{c}"] = dict(t=t, e=e, acts=a)
    full = np.full(nb, n)
    for be in ("B", "G"):
        t, e = rise_cost(k, s, be, tech, per, tfaw)
        out[f"RISE-{be}"] = dict(t=t, e=e, acts=k.astype(float))
        t, e = rise_cost(k, full, be, tech, per, tfaw)          # no early exit
        out[f"RISE-{be}/sel-only"] = dict(t=t, e=e, acts=k.astype(float))
        t, e = rise_cost(s, s, be, tech, per, tfaw)             # no gating
        out[f"RISE-{be}/ee-only"] = dict(t=t, e=e, acts=s.astype(float))
        for P in partners:
            lv = int(np.log2(P))
            for mode in ("interleave", "range"):
                kp, sp = ks_partitioned(pres, P, mode)
                tp, ep = rise_cost(kp, sp, be, tech, per, tfaw)
                out[f"RISE-{be}/P{P}-{mode[:3]}"] = dict(
                    t=tp.max(axis=1) + lv * tech.t_merge,
                    e=ep.sum(axis=1) + lv * tech.e_merge,
                    acts=kp.sum(axis=1).astype(float))
            # ungated split sweep on the same back end's pLUTo variant
            cfg = "BSA" if be == "B" else "GMC"
            ops = (2 * n // P) if be == "B" else (n // P + 1)
            e1 = (n // P) * (tech.e_ap if be == "B" else tech.e_act) + \
                (0 if be == "B" else tech.e_pre)
            out[f"pLUTo-{cfg}/split{P}"] = dict(
                t=np.full(nb, ops * tech.t + _throttle(ops, tfaw)
                          + lv * tech.t_merge),
                e=np.full(nb, P * e1 + lv * tech.e_merge),
                acts=np.full(nb, float(n)))
    return out


def large_lut_costs(pres, tech=None, per=None, rows=512, tfaw=0.0):
    """LUT larger than one subarray: N rows range-partitioned over
    P = N / rows subarrays that sweep concurrently (pLUTo Sec. 5.6).
    pLUTo: every subarray sweeps all its rows  -> time of one sweep,
           energy and activations multiplied by P.
    RISE : each subarray sweeps only what the query needs -> time is the
           slowest subarray, activations stay at K.
    The final merge of the P partial outputs is identical for both designs
    and is charged to neither. Returns {name: dict(t=, e=, acts=)}."""
    tech = tech or Tech()
    per = per or default_periphery()
    nb, n = pres.shape
    P = n // rows
    kp, sp = ks_partitioned(pres, P, "range")
    out = {}
    for be, cfg in (("B", "BSA"), ("G", "GMC")):
        t, e, a = pluto_cost(cfg, rows, nb, tech, tfaw)
        out[f"pLUTo-{cfg}"] = dict(t=t, e=P * e, acts=P * a)
        tp, ep = rise_cost(kp, sp, be, tech, per, tfaw)
        # a subarray with no pending index never starts its sweep
        idle = kp == 0
        tp = np.where(idle, 0.0, tp)
        ep = np.where(idle, 0.0, ep)
        out[f"RISE-{be}"] = dict(t=tp.max(axis=1), e=ep.sum(axis=1),
                                 acts=kp.sum(axis=1).astype(float),
                                 busy=(~idle).sum(axis=1).astype(float))
    return out


def barrier_time(t, par):
    """Instruction latency when `par` subarrays run queries concurrently and
    the instruction retires at a barrier: sum over waves of the wave max."""
    t = np.asarray(t, dtype=float)
    pad = (-len(t)) % par
    if pad:
        t = np.concatenate([t, np.zeros(pad)])
    return float(t.reshape(-1, par).max(axis=1).sum())


def greedy_time(t, par):
    """Makespan with per-subarray retirement (list scheduling on `par`
    subarrays, queries dispatched in order as subarrays free up)."""
    free = np.zeros(par)
    for x in np.asarray(t, dtype=float):
        i = int(np.argmin(free))
        free[i] += x
    return float(free.max())
