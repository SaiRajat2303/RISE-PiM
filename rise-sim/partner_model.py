#!/usr/bin/env python3
"""partner_model.py -- first-order model of the Partner-Subarray idea.

Single RISE-PIM (Eq. 6):      T = K*T_hit + (S-K)*T_miss + T_pre
Partnered (P partitions):     T = max_p [ K_p*T_hit + (S_p-K_p)*T_miss ]
                                  + T_pre + T_merge
  where partition p owns an index subset; S_p is the sweep depth inside
  that subset (ticks until its last pending index), K_p its unique hits.

Two partition functions:
  range(P):       partition by index range   [0,N/P), [N/P,2N/P), ...
                  (the uploaded proposal, P=2: odd/even HALVES)
  interleave(P):  partition by index mod P   (counter strides by P)
                  (proposed variant: balances load under concentration)

Merge cost: partners produce disjoint partial output rows; merging uses
existing primitives (1 inter-subarray move + 1 in-DRAM OR). Charged as
AAP + OR from pLUTo's own latency table: (3 + 12) AP units * tACT.

Energy: ACT count is K regardless of P (each unique index served once);
partnering adds merge energy + extra PRE + periphery ticks. Storage: the
LUT is replicated P times (capacity, not die-area, cost).
"""
import random
import sys
from pathlib import Path

T_HIT, T_MISS, T_PRE, T_ACT = 17.31, 3.39, 14.16, 14.16
N = 512
T_MERGE = (3 + 12) * T_ACT      # 1 AAP (move) + OR (12 AP) ~= 212 ns


def stats(indices, lo, hi):
    """K, S inside index window [lo, hi) swept from lo upward."""
    sub = [i for i in indices if lo <= i < hi]
    if not sub:
        return 0, 0
    return len(set(sub)), (max(sub) - lo + 1)


def stats_strided(indices, phase, P):
    """K, S for the partition {i : i % P == phase}; counter visits
    phase, phase+P, ... so sweep depth = position of last pending."""
    sub = [i for i in indices if i % P == phase]
    if not sub:
        return 0, 0
    return len(set(sub)), (max(sub) - phase) // P + 1


def t_single(indices):
    k, s = stats(indices, 0, N)
    return k * T_HIT + (s - k) * T_MISS + T_PRE


def t_partner(indices, P, mode):
    worst = 0.0
    for p in range(P):
        if mode == "range":
            k, s = stats(indices, p * N // P, (p + 1) * N // P)
        else:
            k, s = stats_strided(indices, p, P)
        worst = max(worst, k * T_HIT + (s - k) * T_MISS)
    return worst + T_PRE + T_MERGE


def workload(name, n_elems=4096, seed=7):
    rng = random.Random(seed)
    if name == "bottom-heavy (LeNet-act-like)":
        # mass concentrated at small indices (paper Fig. 1)
        return [min(N - 1, int(rng.expovariate(1 / 35))) for _ in range(n_elems)]
    if name == "wide-span (VGG16-ACT-like)":
        # few values but some large: VC low, VS high
        pool = sorted(rng.sample(range(int(0.82 * N)), int(0.33 * N)))
        return [rng.choice(pool) for _ in range(n_elems)]
    if name == "dense-mid (ImgBin-like)":
        return [rng.randrange(0, int(0.78 * N)) for _ in range(n_elems)]
    if name == "adversarial uniform (VC=VS=1)":
        return list(range(N)) * (n_elems // N)
    raise ValueError(name)


if __name__ == "__main__":
    t_gmc = N * T_ACT + T_PRE
    hdr = (f"{'workload':34} {'VC':>5} {'VS':>5} | {'single':>7} "
           f"{'rng-P2':>7} {'int-P2':>7} {'int-P4':>7} | "
           f"{'x rng2':>6} {'x int2':>6} {'x int4':>6} {'vsGMC(i2)':>9}")
    print(hdr)
    print("-" * len(hdr))
    for name in ["bottom-heavy (LeNet-act-like)",
                 "wide-span (VGG16-ACT-like)",
                 "dense-mid (ImgBin-like)",
                 "adversarial uniform (VC=VS=1)"]:
        idx = workload(name)
        k, s = stats(idx, 0, N)
        vc, vs = k / N, s / N
        ts = t_single(idx)
        tr2 = t_partner(idx, 2, "range")
        ti2 = t_partner(idx, 2, "interleave")
        ti4 = t_partner(idx, 4, "interleave")
        print(f"{name:34} {vc:5.2f} {vs:5.2f} | {ts:7.0f} {tr2:7.0f} "
              f"{ti2:7.0f} {ti4:7.0f} | {ts/tr2:6.2f} {ts/ti2:6.2f} "
              f"{ts/ti4:6.2f} {t_gmc/ti2:9.2f}")
    print(f"\n(times in ns; N={N}, T_hit={T_HIT}, T_miss={T_MISS}, "
          f"merge={T_MERGE:.0f} ns; GMC ref={t_gmc:.0f} ns)")
    print("x rng2 / x int2 / x int4 = speedup of range-P2 / interleaved-P2 "
          "/ interleaved-P4 over single RISE-PIM")
