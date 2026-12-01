#!/usr/bin/env python3
"""evaluate.py -- every number in the paper, from traces, in one pass.

Reads   traces/<workload>/*.npz   (keys: idx, n, per_batch [, idx_tc])
        constants/risepim_periphery.json
Writes  results/results.json

Per trace it records the characterization metrics (VC, VS, VC_max, ...)
and, for every design in rise_sim/query_model.py, the summed query time,
energy and activation count at tFAW = 0 and at nominal tFAW, plus the
instruction latency under a wave barrier and under per-subarray retirement
when 16 subarrays run in parallel. Derived ratios are computed in one
place (derive()) so that tables, figures and text cannot disagree.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rise_sim"))
import query_model as qm                                     # noqa: E402

PAR = 16
LENET_OPS = ["conv1_mul", "conv1_act", "conv2_mul", "conv2_act", "conv3_mul",
             "conv3_act", "fc1_mul", "fc1_act", "fc2_mul"]
WIDE = {"lenet5_w6a6": (6, 6), "lenet5_w8a8": (8, 8)}


def summarize(pres, tech, per):
    out = dict(cov=qm.coverage(pres), designs={})
    k, s = qm.ks(pres)
    out["k"] = k.tolist()
    out["s"] = s.tolist()
    out["sums"] = dict(k=float(k.sum()), s=float(s.sum()),
                       nb=float(len(k)), n=int(pres.shape[1]))
    out["presence_prob"] = pres.mean(axis=0).round(4).tolist()
    for label, tfaw in (("tfaw0", 0.0), ("tfawN", qm.TFAW_NOMINAL_NS)):
        costs = qm.design_costs(pres, tech, per, tfaw)
        for name, c in costs.items():
            d = out["designs"].setdefault(name, {})
            d[label] = dict(t=float(c["t"].sum()), e=float(c["e"].sum()),
                            acts=float(c["acts"].sum()),
                            t_max=float(c["t"].max()),
                            barrier=qm.barrier_time(c["t"], PAR),
                            greedy=qm.greedy_time(c["t"], PAR))
            if label == "tfaw0" and name in ("RISE-B", "RISE-G"):
                base = costs["pLUTo-BSA" if name == "RISE-B" else "pLUTo-GMC"]
                d["per_query_speedup"] = (base["t"] / c["t"]).tolist()
    return out


def derive(designs, lab="tfaw0"):
    """Ratios vs the matching pLUTo back end (B->BSA, G->GMC)."""
    D = {}
    for be, base in (("B", "pLUTo-BSA"), ("G", "pLUTo-GMC")):
        b = designs[base][lab]
        r = {}
        for name, d in designs.items():
            if not name.startswith(f"RISE-{be}") and \
                    not name.startswith(base + "/"):
                continue
            x = d[lab]
            key = name.split("/", 1)[1] if "/" in name else "full"
            r[key] = dict(speedup=b["t"] / x["t"],
                          energy_red=1 - x["e"] / b["e"],
                          act_red=1 - x["acts"] / b["acts"],
                          barrier_speedup=b["barrier"] / x["barrier"],
                          greedy_speedup=b["greedy"] / x["greedy"])
        D[be] = r
    g, rb = designs["pLUTo-GMC"][lab], designs["RISE-B"][lab]
    D["B_vs_GMC"] = dict(speedup=g["t"] / rb["t"], energy_red=1 - rb["e"] / g["e"])
    return D


def add_sums(a, b, w=1.0):
    for k in ("k", "s", "nb"):
        a[k] = a.get(k, 0.0) + w * b[k]
    a["n"] = b["n"]
    return a


def add(a, b, w=1.0):
    """Accumulate design totals (weighted) for group aggregates."""
    for name, d in b.items():
        for lab in ("tfaw0", "tfawN"):
            tgt = a.setdefault(name, {}).setdefault(
                lab, dict(t=0.0, e=0.0, acts=0.0, barrier=0.0, greedy=0.0))
            for k in tgt:
                tgt[k] += w * d[lab][k]
    return a


def wide_luts(tech, per):
    """Multiplication LUTs wider than one subarray (W6A6, W8A8)."""
    out = {}
    for grp, (wb, ab) in WIDE.items():
        d = ROOT / "traces" / grp
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        tot = {}
        vc_num = vc_den = busy = 0.0
        for op in [o for o in LENET_OPS if o.endswith("mul")]:
            z = np.load(d / f"{op}.npz")
            n, pb = int(z["n"]), int(z["per_batch"])
            pres = qm.presence_matrix(z["idx"], n, pb)
            costs = qm.large_lut_costs(pres, tech, per)
            st = meta["streams"][op]
            w = (st["queries"] / st["images"]) / (pres.shape[0] * pb)
            for name, c in costs.items():
                t = tot.setdefault(name, dict(t=0.0, e=0.0, acts=0.0))
                for k in t:
                    t[k] += w * float(c[k].sum())
            k, _ = qm.ks(pres)
            vc_num += w * float(k.sum())
            vc_den += w * pres.shape[0] * n
            busy += w * float(costs["RISE-G"]["busy"].sum())
            rows_w = w * pres.shape[0]
            tot.setdefault("_rows", 0.0)
            tot["_rows"] += rows_w
        nrows = tot.pop("_rows")
        r = dict(w_bits=wb, a_bits=ab, lut_rows=int(meta["mul_lut_rows"]),
                 subarrays=int(meta["mul_lut_rows"]) // 512,
                 elems_per_row=int(meta["elems_per_row_mul"]),
                 acc_int_model=meta["acc_int_model"],
                 acc_fp32=meta["acc_fp32"],
                 mismatches=meta["lut_vs_int_mismatches"],
                 vc=vc_num / vc_den, busy_subarrays=busy / nrows,
                 row_buffers_per_inference=nrows, designs=tot)
        for be, cfg in (("B", "BSA"), ("G", "GMC")):
            b, x = tot[f"pLUTo-{cfg}"], tot[f"RISE-{be}"]
            r[be] = dict(speedup=b["t"] / x["t"], energy_red=1 - x["e"] / b["e"],
                         act_red=1 - x["acts"] / b["acts"],
                         e_pluto_nj_per_query=b["e"] / nrows,
                         e_rise_nj_per_query=x["e"] / nrows)
        g_, b_ = tot["pLUTo-GMC"], tot["RISE-B"]
        r["B_vs_GMC"] = dict(speedup=g_["t"] / b_["t"],
                             energy_red=1 - b_["e"] / g_["e"])
        out[grp] = r
        print(f"{grp}: N={r['lut_rows']} P={r['subarrays']} VC={r['vc']:.4f} "
              f"busy={r['busy_subarrays']:.1f} | B x{r['B']['speedup']:.2f} "
              f"E-{100*r['B']['energy_red']:.1f}% | G x{r['G']['speedup']:.2f} "
              f"E-{100*r['G']['energy_red']:.1f}%")
    return out


def main():
    tech, per = qm.Tech(), qm.default_periphery()
    res = dict(constants=dict(t_ns=tech.t, e_act_nj=tech.e_act,
                              e_pre_nj=tech.e_pre, e_ap_nj=tech.e_ap,
                              t_merge_ns=tech.t_merge, e_merge_nj=tech.e_merge,
                              tfaw_ns=qm.TFAW_NOMINAL_NS, par=PAR,
                              **per.__dict__),
               traces={}, groups={})
    for grp_dir in sorted((ROOT / "traces").iterdir()):
        if not grp_dir.is_dir() or grp_dir.name.startswith("_"):
            continue
        if grp_dir.name in WIDE:
            continue                      # handled by wide_luts() below
        for f in sorted(grp_dir.glob("*.npz")):
            z = np.load(f)
            n, pb = int(z["n"]), int(z["per_batch"])
            for key in [k for k in z.files if k.startswith("idx")]:
                tag = f"{grp_dir.name}/{f.stem}" + \
                    ("" if key == "idx" else ":" + key[4:])
                pres = qm.presence_matrix(z[key], n, pb)
                r = summarize(pres, tech, per)
                r["derived"] = derive(r["designs"])
                r["derived_tfawN"] = derive(r["designs"], "tfawN")
                r["queries"] = int(pres.shape[0] * pb)
                res["traces"][tag] = r
                c = r["cov"]
                print(f"{tag:28} N={n:3d} nb={c['batches']:5d} VC={c['vc']:.3f} "
                      f"VS={c['vs']:.3f} VCmax={c['vc_max']:.3f} | "
                      f"B x{r['derived']['B']['full']['speedup']:.2f} "
                      f"E-{100*r['derived']['B']['full']['energy_red']:.1f}% | "
                      f"G x{r['derived']['G']['full']['speedup']:.2f} "
                      f"E-{100*r['derived']['G']['full']['energy_red']:.1f}%")

    # ---- group aggregates -------------------------------------------------
    T = res["traces"]
    for grp in ("imgbin_photos", "colorgrade_photos"):
        names = [t for t in T if t.startswith(grp + "/")]
        if not names:
            continue
        agg, sums = {}, {}
        for t in names:
            add(agg, T[t]["designs"])
            add_sums(sums, T[t]["sums"])
        covs = [T[t]["cov"] for t in names]
        nb = sum(c["batches"] for c in covs)
        res["groups"][grp] = dict(
            members=names, designs=agg, sums=sums, derived=derive(agg),
            derived_tfawN=derive(agg, "tfawN"),
            cov=dict(n=covs[0]["n"], batches=nb,
                     vc=sum(c["vc"] * c["batches"] for c in covs) / nb,
                     vs=sum(c["vs"] * c["batches"] for c in covs) / nb,
                     vc_max=max(c["vc_max"] for c in covs),
                     vc_lo=min(c["vc"] for c in covs),
                     vc_hi=max(c["vc"] for c in covs)))
    meta_p = ROOT / "traces" / "lenet5" / "meta.json"
    if meta_p.exists():
        meta = json.loads(meta_p.read_text())
        res["lenet_meta"] = {k: v for k, v in meta.items() if k != "streams"}
        agg, agg_mul, agg_act = {}, {}, {}
        sm = {"lenet5": {}, "lenet5_mul": {}, "lenet5_act": {}}
        res["lenet_weights"] = {}
        for op in LENET_OPS:
            st = meta["streams"][op]
            r = T[f"lenet5/{op}"]
            # weight = row buffers of this op needed per inference
            w = (st["queries"] / st["images"]) / r["queries"]
            res["lenet_weights"][op] = w
            add(agg, r["designs"], w)
            add(agg_mul if op.endswith("mul") else agg_act, r["designs"], w)
            add_sums(sm["lenet5"], r["sums"], w)
            add_sums(sm["lenet5_mul" if op.endswith("mul") else "lenet5_act"],
                     r["sums"], w)
        for nm, a in (("lenet5", agg), ("lenet5_mul", agg_mul),
                      ("lenet5_act", agg_act)):
            res["groups"][nm] = dict(designs=a, sums=sm[nm], derived=derive(a),
                                     derived_tfawN=derive(a, "tfawN"))
    res["wide"] = wide_luts(tech, per)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "results.json").write_text(json.dumps(res))
    print(f"wrote results/results.json ({len(T)} traces)")


if __name__ == "__main__":
    main()
