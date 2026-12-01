#!/usr/bin/env python3
"""report.py -- turn results/ into what the manuscript \\input's.

Reads   results/results.json, results/hardware.json
Writes  results/paper/numbers.tex      one \\newcommand per number cited in prose
        results/paper/tab_*.tex        table bodies (complete tabular envs)
        results/paper/fig_*.pdf        figures
The manuscript contains no hand-typed result: every number in a sentence is
a macro from numbers.tex and every table/figure is generated here.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
import numpy as np                                           # noqa: E402
from matplotlib.colors import LinearSegmentedColormap        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper"
R = json.loads((ROOT / "results" / "results.json").read_text())
HW = json.loads((ROOT / "results" / "hardware.json").read_text())
T, G, C = R["traces"], R["groups"], R["constants"]

BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = \
    "#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#1f1f1e", "#8a8a85"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.6, "grid.linewidth": 0.4,
    "grid.color": "#d9d9d4", "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

LAYER = {"conv1": "Conv1", "conv2": "Conv2", "conv3": "Conv3",
         "fc1": "FC1", "fc2": "FC2"}
OPS = ["conv1_mul", "conv2_mul", "conv3_mul", "fc1_mul", "fc2_mul",
       "conv1_act", "conv2_act", "conv3_act", "fc1_act"]


def opname(op):
    l, k = op.split("_")
    return f"{LAYER[l]}-{'M' if k == 'mul' else 'A'}"


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def x2(x):
    return f"{x:.2f}"


def gcov(g):
    s = G[g]["sums"]
    return s["k"] / s["nb"] / s["n"], s["s"] / s["nb"] / s["n"]


# ------------------------------------------------------------- macros ----
MAC = {}


def M(name, val):
    assert name.isalpha(), name
    MAC[name] = str(val)


def macros():
    M("NumPhotos", len(G["imgbin_photos"]["members"]))
    M("NumTraces", len(T))
    lm = R["lenet_meta"]
    M("LenAccFP", pct(lm["acc_fp32"], 2))
    M("LenAccQ", pct(lm["acc_int_model"], 2))
    M("LenChecked", lm["lut_checked_images"])
    M("LenMismatch", lm["lut_vs_int_mismatches"])
    for tag, g in (("Img", "imgbin_photos"), ("Col", "colorgrade_photos"),
                   ("Len", "lenet5"), ("LenM", "lenet5_mul"),
                   ("LenA", "lenet5_act")):
        vc, vs = gcov(g)
        d, dn = G[g]["derived"], G[g]["derived_tfawN"]
        M(tag + "VC", f"{vc:.3f}")
        M(tag + "VS", f"{vs:.3f}")
        M(tag + "ActRed", pct(1 - vc))
        for be in "BG":
            f = d[be]["full"]
            M(f"{tag}Spd{be}", x2(f["speedup"]))
            M(f"{tag}Ered{be}", pct(f["energy_red"]))
            M(f"{tag}SelSpd{be}", x2(d[be]["sel-only"]["speedup"]))
            M(f"{tag}EeSpd{be}", x2(d[be]["ee-only"]["speedup"]))
            M(f"{tag}PtwoSpd{be}", x2(d[be]["P2-int"]["speedup"]))
            M(f"{tag}PtwoRanSpd{be}", x2(d[be]["P2-ran"]["speedup"]))
            M(f"{tag}PfourSpd{be}", x2(d[be]["P4-int"]["speedup"]))
            M(f"{tag}Barrier{be}", x2(dn[be]["full"]["barrier_speedup"]))
            M(f"{tag}Greedy{be}", x2(dn[be]["full"]["greedy_speedup"]))
            M(f"{tag}SpdN{be}", x2(dn[be]["full"]["speedup"]))
        M(tag + "BvsGMCSpd", x2(d["B_vs_GMC"]["speedup"]))
        M(tag + "BvsGMCEred", pct(d["B_vs_GMC"]["energy_red"]))
        M(tag + "BvsGMCEinc", pct(-d["B_vs_GMC"]["energy_red"]))
    # per-image and per-layer extremes
    for tag, g in (("Img", "imgbin_photos"), ("Col", "colorgrade_photos")):
        mem = G[g]["members"]
        ar = [1 - T[m]["cov"]["vc"] for m in mem]
        M(tag + "ActRedMin", pct(min(ar)))
        M(tag + "ActRedMax", pct(max(ar)))
        M(tag + "VClo", f"{1 - max(ar):.2f}")
        M(tag + "VChi", f"{1 - min(ar):.2f}")
        for be in "BG":
            sp = [T[m]["derived"][be]["full"]["speedup"] for m in mem]
            M(f"{tag}SpdMin{be}", x2(min(sp)))
            M(f"{tag}SpdMax{be}", x2(max(sp)))
            M(f"{tag}Wins{be}", sum(s > 1 for s in sp))
        M(tag + "VCmaxMax", f"{max(T[m]['cov']['vc_max'] for m in mem):.3f}")
    mul = [f"lenet5/{o}" for o in OPS if o.endswith("mul")]
    act = [f"lenet5/{o}" for o in OPS if o.endswith("act")]
    for tag, ops in (("LenM", mul), ("LenA", act)):
        ar = [1 - T[o]["cov"]["vc"] for o in ops]
        M(tag + "ActRedMin", pct(min(ar)))
        M(tag + "ActRedMax", pct(max(ar)))
        M(tag + "VClo", f"{1 - max(ar):.2f}")
        M(tag + "VChi", f"{1 - min(ar):.2f}")
        for be in "BG":
            sp = [T[o]["derived"][be]["full"]["speedup"] for o in ops]
            M(f"{tag}SpdMin{be}", x2(min(sp)))
            M(f"{tag}SpdMax{be}", x2(max(sp)))
            er = [T[o]["derived"][be]["full"]["energy_red"] for o in ops]
            M(f"{tag}EredMin{be}", pct(min(er)))
            M(f"{tag}EredMax{be}", pct(max(er)))
    best = max(mul, key=lambda o: 1 - T[o]["cov"]["vc"])
    M("LenBestOp", opname(best.split("/")[1]))
    M("LenBestVC", f"{T[best]['cov']['vc']:.3f}")
    M("LenBestVS", f"{T[best]['cov']['vs']:.3f}")
    M("LenBestK", f"{T[best]['cov']['vc'] * 512:.1f}")
    M("LenBestS", f"{T[best]['cov']['vs'] * 512:.1f}")
    for be, base in (("B", "pLUTo-BSA"), ("G", "pLUTo-GMC")):
        nb = T[best]["sums"]["nb"]
        M(f"LenBestT{be}", f"{T[best]['designs']['RISE-' + be]['tfaw0']['t'] / nb:.0f}")
        M(f"LenBestTbase{be}", f"{T[best]['designs'][base]['tfaw0']['t'] / nb:.0f}")
        M(f"LenBestE{be}", f"{T[best]['designs']['RISE-' + be]['tfaw0']['e'] / nb:.1f}")
        M(f"LenBestEbase{be}", f"{T[best]['designs'][base]['tfaw0']['e'] / nb:.1f}")
        M(f"LenBestSpd{be}", x2(T[best]["derived"][be]["full"]["speedup"]))
        M(f"LenBestEred{be}", pct(T[best]["derived"][be]["full"]["energy_red"]))
    # per-operation mode selection (RISE sweep vs. bypass to the blind sweep)
    for be, base in (("B", "pLUTo-BSA"), ("G", "pLUTo-GMC")):
        tb = tr = eb = er = 0.0
        n_bypass = 0
        for op in OPS:
            w = R["lenet_weights"][op]
            d = T[f"lenet5/{op}"]["designs"]
            b, x = d[base]["tfaw0"], d["RISE-" + be]["tfaw0"]
            use = x["t"] < b["t"]
            n_bypass += (not use)
            tb += w * b["t"]
            eb += w * b["e"]
            tr += w * (x["t"] if use else b["t"])
            er += w * (x["e"] if use else b["e"])
        M(f"LenModeSpd{be}", x2(tb / tr))
        M(f"LenModeEred{be}", pct(1 - er / eb))
        M(f"LenModeBypass{be}", n_bypass)
    # index-encoding study (zigzag vs two's complement)
    zz = np.mean([T[o]["cov"]["vs"] for o in mul])
    tc = np.mean([T[o + ":tc"]["cov"]["vs"] for o in mul])
    M("EncVSzz", f"{zz:.2f}")
    M("EncVStc", f"{tc:.2f}")
    M("EncSpdGainB", pct(np.mean([T[o]["derived"]["B"]["full"]["speedup"] /
                                  T[o + ":tc"]["derived"]["B"]["full"]["speedup"]
                                  for o in mul]) - 1))
    u = T["adversarial/uniform8"]["derived"]
    for be in "BG":
        M(f"UniSpd{be}", x2(u[be]["full"]["speedup"]))
        M(f"UniPtwoSpd{be}", x2(u[be]["P2-int"]["speedup"]))
        M(f"UniPfourSpd{be}", x2(u[be]["P4-int"]["speedup"]))
        M(f"UniSplitSpd{be}", x2(u[be]["split2"]["speedup"]))
        M(f"UniEred{be}", pct(u[be]["full"]["energy_red"]))
    # wide LUTs
    for tag, g in (("Wsix", "lenet5_w6a6"), ("Weight", "lenet5_w8a8")):
        w = R["wide"][g]
        M(tag + "Rows", f"{w['lut_rows']:,}".replace(",", "{,}"))
        M(tag + "Sub", w["subarrays"])
        M(tag + "VC", f"{w['vc']:.3f}")
        M(tag + "Acc", pct(w["acc_int_model"], 2))
        M(tag + "Busy", f"{w['busy_subarrays']:.1f}")
        for be in "BG":
            M(f"{tag}Spd{be}", x2(w[be]["speedup"]))
            M(f"{tag}Ered{be}", pct(w[be]["energy_red"]))
            M(f"{tag}ActRed{be}", pct(w[be]["act_red"]))
        M(tag + "BvsGMCSpd", x2(w["B_vs_GMC"]["speedup"]))
        M(tag + "BvsGMCEred", pct(w["B_vs_GMC"]["energy_red"]))
    # constants and break-even
    t, dh, tm = C["t_ns"], C["d_hit_ns"], C["t_miss_ns"]
    M("Tslot", f"{t:.2f}")
    M("Dhit", f"{dh:.2f}")
    M("Tmiss", f"{tm:.2f}")
    M("ThitB", f"{2 * t + dh:.2f}")
    M("ThitG", f"{t + dh:.2f}")
    M("EAct", f"{C['e_act_nj']:.3f}")
    M("EPre", f"{C['e_pre_nj']:.3f}")
    M("EAp", f"{C['e_ap_nj']:.3f}")
    M("Ehit", f"{C['e_hit_nj']:.3f}")
    M("Equery", f"{C['e_query_nj']:.2f}")
    M("Etick", f"{1e3 * C['e_tick_nj']:.2f}")           # pJ
    M("Tfaw", f"{C['tfaw_ns']:.3f}")
    M("Tmerge", f"{C['t_merge_ns']:.1f}")
    M("BEdiagG", f"{t / (t + dh):.2f}")
    M("BEdiagB", f"{2 * t / (2 * t + dh):.2f}")
    M("BEcoefVCG", f"{t + dh - tm:.2f}")
    M("BEcoefVCB", f"{2 * t + dh - tm:.2f}")
    M("BErhsB", f"{2 * t:.2f}")
    M("BEenergyBvsGMC", f"{C['e_act_nj'] / (C['e_ap_nj'] + C['e_hit_nj']):.2f}")
    M("BEenergyG", f"{C['e_act_nj'] / (C['e_act_nj'] + C['e_hit_nj']):.2f}")
    M("BEenergyB", f"{C['e_ap_nj'] / (C['e_ap_nj'] + C['e_hit_nj']):.2f}")
    M("EhitPct", f"{100 * C['e_hit_nj'] / C['e_act_nj']:.0f}")
    # sensitivity read-outs quoted in the text (same closed forms as fig_sens)
    vc, vs = gcov("lenet5_mul")
    spd = lambda tmx: 2 * t / (vc * (2 * t + dh) + (vs - vc) * tmx)
    M("SensSpdDouble", x2(spd(2 * tm)))
    if HW["points"]:
        M("SensSpdAsap", x2(spd(HW["points"]["8"]["asap7_path_ps"] / 1e3)))
    for tag, g in (("LenM", "lenet5_mul"), ("Col", "colorgrade_photos"),
                   ("Img", "imgbin_photos")):
        sm = G[g]["sums"]
        k, sp_, n = sm["k"] / sm["nb"], sm["s"] / sm["nb"], sm["n"]
        per = k * C["e_hit_nj"] + sp_ * C["e_tick_nj"] + C["e_query_nj"]
        base = n * C["e_act_nj"] + C["e_pre_nj"]
        M(f"SensEredTwo{tag}G",
          pct(1 - (k * C["e_act_nj"] + C["e_pre_nj"] + 2 * per) / base))
        baseb = n * C["e_ap_nj"]
        M(f"SensEredTwo{tag}B", pct(1 - (k * C["e_ap_nj"] + 2 * per) / baseb))
    # hardware
    if HW["points"]:
        p8, p9 = HW["points"]["8"], HW["points"].get("9", HW["points"]["8"])
        M("HwCmpArea", f"{p8['area_cmp_um2_per_elem']:.2f}")
        M("HwAddArea", f"{p8['area_added_um2_per_elem']:.2f}")
        M("HwRatioEight", f"{p8['ratio_added_over_cmp']:.2f}")
        M("HwRatioNine", f"{p9['ratio_added_over_cmp']:.2f}")
        M("HwAddMM", f"{p8['added_mm2_chip']:.2f}")
        M("HwRiseB", f"{p8['rise_b_mm2']:.2f}")
        M("HwRiseG", f"{p8['rise_g_mm2']:.2f}")
        pa = HW["pluto_area_mm2"]
        M("HwRiseBoverBSA", pct(p8["rise_b_mm2"] / pa["BSA"] - 1))
        M("HwRiseGoverGMC", pct(p8["rise_g_mm2"] / pa["GMC"] - 1))
        M("HwRiseBoverBase", pct(p8["rise_b_mm2"] / pa["base"] - 1))
        M("HwRiseGoverBase", pct(p8["rise_g_mm2"] / pa["base"] - 1))
        M("HwPathPs", f"{p8['asap7_path_ps']:.0f}")
        M("HwPathElems", p8["path_elems"])
        M("HwKappaT", f"{p8['kappa_t_implied']:.1f}")
        M("HwKappaE", f"{HW['kappa_e']:.1f}")
        M("HwAddSub", f"{p8['area_added_um2_per_subarray']:,.0f}".replace(",", "{,}"))
        M("HwCmpSub", f"{p8['area_cmp_um2_per_subarray']:,.0f}".replace(",", "{,}"))
    lines = ["% AUTO-GENERATED by flow/report.py -- do not edit by hand.\n"]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(MAC.items())]
    (OUT / "numbers.tex").write_text("".join(lines))


# ------------------------------------------------------------- tables ----
def write(name, header, rows, colspec):
    body = ["% AUTO-GENERATED by flow/report.py -- do not edit by hand.\n",
            f"\\begin{{tabular}}{{{colspec}}}\n\\hline\n", header, "\\hline\n"]
    body += rows + ["\\hline\n\\end{tabular}\n"]
    (OUT / name).write_text("".join(body))


def tab_char():
    rows = []
    for lab, g in (("ImgBin", "imgbin_photos"), ("ColorGrade", "colorgrade_photos")):
        c = G[g]["cov"]
        rows.append(f"{lab} ({len(G[g]['members'])} photos) & {c['n']} & "
                    f"{c['batches']} & {c['vc']:.3f} & {c['vs']:.3f} & "
                    f"{c['vc_max']:.3f} \\\\\n")
        rows.append(f"\\quad per-photo range & & & {c['vc_lo']:.3f}--"
                    f"{c['vc_hi']:.3f} & & \\\\\n")
    rows.append("\\hline\n")
    for op in OPS:
        c = T[f"lenet5/{op}"]["cov"]
        rows.append(f"LeNet-5 {opname(op)} & {c['n']} & {c['batches']} & "
                    f"{c['vc']:.3f} & {c['vs']:.3f} & {c['vc_max']:.3f} \\\\\n")
        if op == "fc2_mul":
            rows.append("\\hline\n")
    rows.append("\\hline\n")
    c = T["adversarial/uniform8"]["cov"]
    rows.append(f"Uniform (cipher-like) & {c['n']} & {c['batches']} & "
                f"{c['vc']:.3f} & {c['vs']:.3f} & {c['vc_max']:.3f} \\\\\n")
    write("tab_char.tex",
          "Workload / LUT operation & $N$ & Queries & VC & VS & "
          "VC$_{\\max}$ \\\\\n", rows, "lrrrrr")


def _main_row(label, vc, vs, d):
    b, g = d["B"]["full"], d["G"]["full"]
    return (f"{label} & {vc:.3f} & {vs:.3f} & {pct(1 - vc)} & "
            f"{pct(b['energy_red'])} & {x2(b['speedup'])} & "
            f"{pct(g['energy_red'])} & {x2(g['speedup'])} \\\\\n")


def tab_main():
    rows = []
    for lab, g in (("ImgBin (all photos)", "imgbin_photos"),
                   ("ColorGrade (all photos)", "colorgrade_photos")):
        vc, vs = gcov(g)
        rows.append(_main_row(lab, vc, vs, G[g]["derived"]))
    rows.append("\\hline\n")
    for op in OPS:
        t = T[f"lenet5/{op}"]
        rows.append(_main_row("LeNet-5 " + opname(op), t["cov"]["vc"],
                              t["cov"]["vs"], t["derived"]))
    for lab, g in (("LeNet-5, all multiplications", "lenet5_mul"),
                   ("LeNet-5, all activations", "lenet5_act"),
                   ("LeNet-5, all LUT queries", "lenet5")):
        vc, vs = gcov(g)
        rows.append("\\hline\n" if g == "lenet5_mul" else "")
        rows.append(_main_row(lab, vc, vs, G[g]["derived"]))
    rows.append("\\hline\n")
    t = T["adversarial/uniform8"]
    rows.append(_main_row("Uniform (cipher-like)", t["cov"]["vc"],
                          t["cov"]["vs"], t["derived"]))
    hdr = (" & & & Act. & \\multicolumn{2}{c}{RISE-B vs.\\ pLUTo-BSA} & "
           "\\multicolumn{2}{c}{RISE-G vs.\\ pLUTo-GMC} \\\\\n"
           "Workload / LUT operation & VC & VS & red.\\ (\\%) & "
           "Energy red.\\ (\\%) & Speedup ($\\times$) & "
           "Energy red.\\ (\\%) & Speedup ($\\times$) \\\\\n")
    write("tab_main.tex", hdr, rows, "lrrrrrrr")


GROUP_ROWS = [("ImgBin", "imgbin_photos"), ("ColorGrade", "colorgrade_photos"),
              ("LeNet-5 mult.", "lenet5_mul"), ("LeNet-5 act.", "lenet5_act")]


def _uni():
    t = T["adversarial/uniform8"]
    return t["derived"], t["derived_tfawN"]


def tab_ablation():
    rows = []
    src = [(l, G[g]["derived"]) for l, g in GROUP_ROWS] + \
        [("Uniform", _uni()[0])]
    for lab, d in src:
        r = f"{lab}"
        for be in "BG":
            for k in ("sel-only", "ee-only", "full"):
                r += f" & {x2(d[be][k]['speedup'])}"
        for k in ("sel-only", "ee-only", "full"):
            r += f" & {pct(d['B'][k]['act_red'])}"
        rows.append(r + " \\\\\n")
    hdr = (" & \\multicolumn{3}{c}{Speedup, back end B ($\\times$)} & "
           "\\multicolumn{3}{c}{Speedup, back end G ($\\times$)} & "
           "\\multicolumn{3}{c}{Activation red.\\ (\\%)} \\\\\n"
           "Workload & SA & EE & SA+EE & SA & EE & SA+EE & SA & EE & SA+EE \\\\\n")
    write("tab_ablation.tex", hdr, rows, "lrrrrrrrrr")


def tab_sched():
    rows = []
    src = [(l, G[g]["derived_tfawN"], G[g]["cov"]["vc_max"] if "cov" in G[g]
            else max(T[f"lenet5/{o}"]["cov"]["vc_max"] for o in OPS
                     if o.endswith(g[-3:])))
           for l, g in GROUP_ROWS] + \
        [("Uniform", _uni()[1], 1.0)]
    for lab, d, vmax in src:
        r = f"{lab} & {vmax:.3f}"
        for be in "BG":
            f = d[be]["full"]
            r += (f" & {x2(f['speedup'])} & {x2(f['greedy_speedup'])} & "
                  f"{x2(f['barrier_speedup'])}")
        rows.append(r + " \\\\\n")
    hdr = (" & & \\multicolumn{3}{c}{RISE-B vs.\\ pLUTo-BSA ($\\times$)} & "
           "\\multicolumn{3}{c}{RISE-G vs.\\ pLUTo-GMC ($\\times$)} \\\\\n"
           "Workload & VC$_{\\max}$ & Per query & Retire & Barrier & "
           "Per query & Retire & Barrier \\\\\n")
    write("tab_sched.tex", hdr, rows, "lrrrrrrr")


def tab_partner():
    rows = []
    src = [(l, G[g]["derived"]) for l, g in GROUP_ROWS] + \
        [("Uniform", _uni()[0])]
    for be, base in (("B", "BSA"), ("G", "GMC")):
        for lab, d in src:
            x = d[be]
            rows.append(
                f"{lab} & {be} & {x2(x['full']['speedup'])} & "
                f"{x2(x['P2-ran']['speedup'])} & {x2(x['P2-int']['speedup'])} & "
                f"{x2(x['P4-int']['speedup'])} & {x2(x['split2']['speedup'])} & "
                f"{pct(x['P2-int']['energy_red'])} & "
                f"{pct(x['split2']['energy_red'])} \\\\\n")
        rows.append("\\hline\n" if be == "B" else "")
    hdr = (" & Back & \\multicolumn{5}{c}{Speedup over the pLUTo back end "
           "($\\times$)} & \\multicolumn{2}{c}{Energy red.\\ (\\%)} \\\\\n"
           "Workload & end & Single & $P{=}2$ range & $P{=}2$ interl. & "
           "$P{=}4$ interl. & Ungated split-2 & $P{=}2$ interl. & "
           "Ungated split-2 \\\\\n")
    write("tab_partner.tex", hdr, rows, "lcrrrrrrr")


def tab_wide():
    rows = []
    g = G["lenet5_mul"]
    vc, _ = gcov("lenet5_mul")
    nb = g["sums"]["nb"]
    lm = R["lenet_meta"]
    e_g = g["designs"]["pLUTo-GMC"]["tfaw0"]["e"] / nb
    d = g["derived"]
    rows.append(f"W4A5 & 512 & 1 & {lm['elems_per_row']:,} & "
                f"{pct(lm['acc_int_model'], 2)} & {vc:.3f} & 1.0 & "
                f"{e_g:.0f} & {pct(d['B']['full']['energy_red'])} & "
                f"{x2(d['B']['full']['speedup'])} & "
                f"{pct(d['G']['full']['energy_red'])} & "
                f"{x2(d['G']['full']['speedup'])} \\\\\n".replace(",", "{,}"))
    for lab, k in (("W6A6", "lenet5_w6a6"), ("W8A8", "lenet5_w8a8")):
        w = R["wide"][k]
        rows.append((f"{lab} & {w['lut_rows']:,} & {w['subarrays']} & "
                     f"{w['elems_per_row']:,} & {pct(w['acc_int_model'], 2)} & "
                     f"{w['vc']:.3f} & {w['busy_subarrays']:.1f} & "
                     f"{w['G']['e_pluto_nj_per_query']:,.0f} & "
                     f"{pct(w['B']['energy_red'])} & {x2(w['B']['speedup'])} & "
                     f"{pct(w['G']['energy_red'])} & {x2(w['G']['speedup'])} "
                     f"\\\\\n").replace(",", "{,}"))
    hdr = (" & LUT & Sub- & Queries & Acc. & & Busy & pLUTo-GMC & "
           "\\multicolumn{2}{c}{RISE-B vs.\\ BSA} & "
           "\\multicolumn{2}{c}{RISE-G vs.\\ GMC} \\\\\n"
           "Operands & rows $N$ & arrays & per row & (\\%) & VC & subarr. & "
           "nJ/query & E red.\\ (\\%) & Speedup & E red.\\ (\\%) & Speedup \\\\\n")
    write("tab_wide.tex", hdr, rows, "lrrrrrrrrrrr")


def tab_area():
    if not HW["points"]:
        return
    pa, p = HW["pluto_area_mm2"], HW["points"]["8"]
    rows = []
    for lab, a, be in (("Base DRAM", pa["base"], None),
                       ("pLUTo-GSA", pa["GSA"], None),
                       ("pLUTo-BSA", pa["BSA"], None),
                       ("pLUTo-GMC", pa["GMC"], None),
                       ("RISE-B (BSA back end)", p["rise_b_mm2"], pa["BSA"]),
                       ("RISE-G (GMC back end)", p["rise_g_mm2"], pa["GMC"])):
        ov = "--" if lab == "Base DRAM" else pct(a / pa["base"] - 1)
        ob = "--" if be is None else pct(a / be - 1)
        if lab.startswith("RISE-B"):
            rows.append("\\hline\n")
        rows.append(f"{lab} & {a:.2f} & {ov} & {ob} \\\\\n")
    hdr = ("Design & Area (mm$^2$) & vs.\\ base (\\%) & "
           "vs.\\ back end (\\%) \\\\\n")
    write("tab_area.tex", hdr, rows, "lrrr")


# ------------------------------------------------------------ figures ----
def fig_dist():
    panels = [("ImgBin, " + str(len(G["imgbin_photos"]["members"])) + " photos",
               np.mean([np.array(T[m]["presence_prob"]) *
                        T[m]["cov"]["batches"] for m in
                        G["imgbin_photos"]["members"]], axis=0) /
               np.mean([T[m]["cov"]["batches"] for m in
                        G["imgbin_photos"]["members"]]),
               gcov("imgbin_photos")),
              ("LeNet-5 Conv1-M", np.array(T["lenet5/conv1_mul"]["presence_prob"]),
               (T["lenet5/conv1_mul"]["cov"]["vc"], T["lenet5/conv1_mul"]["cov"]["vs"])),
              ("LeNet-5 Conv1-A", np.array(T["lenet5/conv1_act"]["presence_prob"]),
               (T["lenet5/conv1_act"]["cov"]["vc"], T["lenet5/conv1_act"]["cov"]["vs"]))]
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 1.7), sharey=True)
    for ax, (title, p, (vc, vs)) in zip(axs, panels):
        n = len(p)
        ax.fill_between(np.arange(n), p, step="mid", color=BLUE, lw=0)
        ax.axvline(vs * n, color=ORANGE, lw=1.0, ls="--")
        ax.set_title(title, pad=3)
        ax.text(0.98, 0.97, f"VC = {vc:.2f}\nVS = {vs:.2f}\n(dashed: mean span)",
                transform=ax.transAxes, ha="right", va="top", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
        ax.set_xlim(0, n)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("LUT row index")
        ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("Fraction of queries\nthat need the row")
    fig.savefig(OUT / "fig_dist.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def _speedup_grid(be, vc, vs):
    t, dh, tm = C["t_ns"], C["d_hit_ns"], C["t_miss_ns"]
    if be == "B":
        return 2 * t / (vc * (2 * t + dh) + (vs - vc) * tm)
    return t / (vc * (t + dh) + (vs - vc) * tm)


def fig_regime():
    cmap = LinearSegmentedColormap.from_list(
        "div", [ORANGE, "#f3c9b5", "#e9e9e6", "#b5cdee", BLUE])
    v = np.linspace(0.01, 1, 300)
    VC, VS = np.meshgrid(v, v)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 3.0), sharey=True)
    pts = [(T[m]["cov"]["vc"], T[m]["cov"]["vs"], "o", "ImgBin photo")
           for m in G["imgbin_photos"]["members"]]
    pts += [(T[m]["cov"]["vc"], T[m]["cov"]["vs"], "s", "ColorGrade photo")
            for m in G["colorgrade_photos"]["members"]]
    pts += [(T[f"lenet5/{o}"]["cov"]["vc"], T[f"lenet5/{o}"]["cov"]["vs"],
             "^" if o.endswith("mul") else "v",
             "LeNet-5 mult." if o.endswith("mul") else "LeNet-5 act.")
            for o in OPS]
    pts += [(1.0, 1.0, "X", "Uniform")]
    for ax, be in zip(axs, "BG"):
        Z = np.where(VS >= VC, _speedup_grid(be, VC, VS), np.nan)
        L = np.log2(np.clip(Z, 0.5, 8))
        im = ax.pcolormesh(VC, VS, L, cmap=cmap, vmin=-3, vmax=3,
                           shading="auto", rasterized=True)
        cs = ax.contour(VC, VS, Z, levels=[1, 2, 4], colors=INK,
                        linewidths=[1.4, 0.6, 0.6])
        for lvl, lab in ((1, "break-even"), (2, r"2$\times$"), (4, r"4$\times$")):
            # label each contour where it crosses VS = VC + 0.25 (or the top)
            d = v[np.nanargmin(np.abs(_speedup_grid(be, v, np.minimum(v + 0.25, 1)) - lvl))]
            if lvl == 1:
                ax.annotate(lab, (d - 0.02, 0.93), xytext=(0.47, 0.27),
                            fontsize=7, color=INK, ha="center",
                            arrowprops=dict(arrowstyle="-", lw=0.6, color=INK))
            else:
                ax.annotate(lab, (d, min(d + 0.25, 1)), xytext=(4, 2),
                            textcoords="offset points", fontsize=7, color=INK)
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.6)
        seen = set()
        for x, y, mk, lab in pts:
            ax.plot(x, y, mk, ms=4.5, mfc="white", mec=INK, mew=0.8,
                    label=None if lab in seen else lab)
            seen.add(lab)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Value Coverage (VC)")
        ax.set_title(f"RISE-{be} vs. pLUTo-{'BSA' if be == 'B' else 'GMC'}")
        ax.text(0.30, 0.04, "VS < VC: impossible", color=MUTED, fontsize=7,
                ha="center")
    axs[0].set_ylabel("Value Span (VS)")
    axs[0].legend(loc="lower right", frameon=False, handletextpad=0.3,
                  borderpad=0.3, bbox_to_anchor=(1.0, 0.07))
    cb = fig.colorbar(im, ax=axs, fraction=0.035, pad=0.02,
                      ticks=[-1, 0, 1, 2, 3])
    cb.ax.set_yticklabels([r"0.5$\times$", r"1$\times$", r"2$\times$",
                           r"4$\times$", r"8$\times$"])
    cb.set_label("Speedup over the pLUTo back end")
    cb.ax.set_ylim(-1, 3)
    fig.savefig(OUT / "fig_regime.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(fig)


def fig_ablation():
    src = [(l, G[g]["derived"]) for l, g in GROUP_ROWS] + \
        [("Uniform", _uni()[0])]
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    w = 0.26
    for i, (key, lab, col, hatch) in enumerate(
            (("sel-only", "Selective activation only", BLUE, ""),
             ("ee-only", "Early exit only", ORANGE, "////"),
             ("full", "Both (RISE-PIM)", VIOLET, ".."))):
        ys = [d["B"][key]["speedup"] for _, d in src]
        xs = np.arange(len(src)) + (i - 1) * w
        ax.bar(xs, ys, w * 0.9, color=col, hatch=hatch, edgecolor="white",
               linewidth=0.4, label=lab)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.04, f"{y:.2f}", ha="center", va="bottom",
                    fontsize=6, rotation=90)
    ax.axhline(1, color=INK, lw=0.6)
    ax.set_xticks(np.arange(len(src)))
    ax.set_xticklabels([l.replace(" ", "\n") for l, _ in src])
    ax.set_ylabel("Speedup over pLUTo-BSA")
    ax.set_ylim(0, max(d["B"]["full"]["speedup"] for _, d in src) * 1.25)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False,
              ncol=3, handlelength=1.2, columnspacing=0.8, fontsize=6.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "fig_ablation.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def fig_sens():
    t, dh = C["t_ns"], C["d_hit_ns"]
    tms = np.linspace(0.25, 8, 100)
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 1.9))
    series = [("LeNet-5 mult.", "lenet5_mul", BLUE, "-"),
              ("ImgBin", "imgbin_photos", ORANGE, "--"),
              ("ColorGrade", "colorgrade_photos", VIOLET, ":")]
    ax = axs[0]
    for lab, g, col, ls in series:
        vc, vs = gcov(g)
        ax.plot(tms, 2 * t / (vc * (2 * t + dh) + (vs - vc) * tms),
                color=col, ls=ls, lw=1.6, label=lab)
    ax.axhline(1, color=INK, lw=0.6)
    ax.axvline(C["t_miss_ns"], color=MUTED, lw=0.8)
    ax.text(C["t_miss_ns"] + 0.1, 0.66, "value used", fontsize=7,
            color=INK, va="bottom")
    if HW["points"]:
        a7 = HW["points"]["8"]["asap7_path_ps"] / 1e3
        ax.axvline(a7, color=MUTED, lw=0.8)
        ax.text(a7 + 0.1, 0.66, "ASAP7 path", fontsize=7, color=INK,
                va="bottom")
    ax.set_xlabel(r"Miss tick $T_{\mathrm{miss}}$ (ns)")
    ax.set_ylabel("Speedup over pLUTo-BSA")
    ax.set_ylim(0.6, 2.9)
    ax.set_xlim(0, 8)
    ax.legend(frameon=False, loc="upper right", ncol=3, columnspacing=0.8,
              handlelength=1.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax = axs[1]
    ks = np.linspace(0, 4, 100)
    eh, eq, et = C["e_hit_nj"], C["e_query_nj"], C["e_tick_nj"]
    for lab, g, col, ls in series:
        s = G[g]["sums"]
        n = s["n"]
        k, sp = s["k"] / s["nb"], s["s"] / s["nb"]
        base = n * C["e_act_nj"] + C["e_pre_nj"]
        e = k * C["e_act_nj"] + C["e_pre_nj"] + \
            ks * (k * eh + sp * et + eq)
        ax.plot(ks, 100 * (1 - e / base), color=col, ls=ls, lw=1.6, label=lab)
    ax.axhline(0, color=INK, lw=0.6)
    ax.axvline(1, color=MUTED, lw=0.8)
    ax.text(1.05, -56, "estimate used", fontsize=7, color=INK, va="bottom")
    ax.set_xlabel("Periphery-energy multiplier (1 = first-order estimate)")
    ax.set_ylabel("Energy reduction vs.\npLUTo-GMC (%)")
    ax.set_xlim(0, 4)
    ax.set_ylim(-60, 105)
    ax.legend(frameon=False, loc="upper right", ncol=3, columnspacing=0.8,
              handlelength=1.6)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(OUT / "fig_sens.pdf", metadata={"CreationDate": None})
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    macros()
    for f in (tab_char, tab_main, tab_ablation, tab_sched, tab_partner,
              tab_wide, tab_area, fig_dist, fig_regime, fig_ablation, fig_sens):
        f()
    print(f"wrote {len(MAC)} macros, tables and figures to {OUT}")


if __name__ == "__main__":
    main()
