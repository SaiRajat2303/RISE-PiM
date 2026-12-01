#!/usr/bin/env python3
"""make_constants.py -- periphery constants and area accounting.

Inputs : hw/reports/synth_sweep.json   (hw/scripts/synth_sweep.py; optional)
         hw/pdk/asap7/*.lib            (for first-order switching energies)
Outputs: constants/risepim_periphery.json   (read by rise_sim/query_model.py)
         results/hardware.json              (area + timing cross-check)

Timing. The evaluation keeps the two legacy timing constants of the paper
(hit overhead d_hit = 3.15 ns, miss tick t_miss = 3.39 ns; Genus at 90 nm,
scaled to 22 nm). This script cross-checks them against an open flow:
the counter -> compare -> mask -> OR path of the full-row controller
synthesized on ASAP7 (ABC `stime`, no wire load). The ratio between the
legacy miss tick and the ASAP7 path (kappa_t) is reported so the reader can
see how much margin the legacy constant leaves for the DRAM-process and
node penalty. If no synthesis report is available the cross-check fields
are null and the timing constants are unchanged.

Energy (first order, RISE-only logic; the comparator array is common to
pLUTo and is charged to neither design, as in pLUTo's published model):
    e_tick  : sweep counter + one path up each reduction tree, every tick
    e_hit   : the served-bit register is clocked only on hit ticks
    e_query : every element's mask logic and served bit toggle twice
              (set during the sweep, cleared for the next query)
Cell energies come from the ASAP7 liberty (internal energy + 1/2 C V^2 of
a fan-out-of-2 load) and are scaled by kappa_e = (22/7) * (1.2/0.7)^2 to a
22 nm-class, 1.2 V DRAM periphery (capacitance ~ feature size, energy ~
C V^2). The paper reports the sensitivity to this scaling.

Area. Both the comparator array (shared with pLUTo's match logic) and the
logic RISE-PIM adds are synthesized in the same flow; their ratio r is
technology independent to first order. Chip-level numbers scale pLUTo's own
published match-logic area (pLUTo Table 5) by r:
    A(RISE-B) = A(pLUTo-BSA) + r * A(match logic)
    A(RISE-G) = A(pLUTo-GMC) + r * A(match logic)
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "hw" / "reports" / "synth_sweep.json"
LIB = ROOT / "hw" / "pdk" / "asap7" / "asap7_merged_RVT_TT.lib"

LEGACY = dict(d_hit_ns=17.31 - 14.16, t_miss_ns=3.39)
KAPPA_E = (22.0 / 7.0) * (1.2 / 0.7) ** 2
VDD = 0.7
# pLUTo, MICRO 2022, Table 5 (mm^2, whole 8 GB DDR4 chip)
PLUTO_AREA = dict(base=70.23, GSA=77.44, BSA=82.00, GMC=86.47,
                  match_logic=4.61)
FULL_ROW = {8: 8192, 9: 7281}        # elements per 8 kB row buffer


def cell_block(lib, name):
    i = lib.find(f"cell ({name})")
    if i < 0:
        return ""
    depth, j = 0, lib.index("{", i)
    for k in range(j, len(lib)):
        if lib[k] == "{":
            depth += 1
        elif lib[k] == "}":
            depth -= 1
            if depth == 0:
                return lib[i:k]
    return ""


def cell_energy_fj(lib, name):
    """Mean internal energy of a rise/fall pair + 1/2 C V^2, FO2 load."""
    blk = cell_block(lib, name)
    rise = []
    for m in re.finditer(r"rise_power[^{]*\{(.*?)\}", blk, re.S):
        vals = re.search(r"values\s*\((.*?)\);", m.group(1), re.S).group(1)
        rise += [float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", vals)]
    caps = [float(x) for x in re.findall(r"\bcapacitance\s*:\s*([\d.]+)", blk)]
    e_int = sum(rise) / max(1, len(rise))
    c_in = sum(caps) / max(1, len(caps))
    return max(0.0, e_int) + 0.5 * (2 * c_in) * VDD ** 2


def main():
    sweep = json.loads(SWEEP.read_text()) if SWEEP.exists() else []
    by = {(r["top"], r["elems"], r["idx_w"]): r for r in sweep}
    hw = dict(pluto_area_mm2=PLUTO_AREA, kappa_e=KAPPA_E, points={})
    energies = dict(e_tick_nj=0.0, e_hit_nj=0.0, e_query_nj=0.0)
    cross = dict(asap7_path_ps=None, kappa_t_implied=None)
    if sweep and LIB.exists():
        lib = LIB.read_text()
        e_gate = sum(cell_energy_fj(lib, c) for c in
                     ("NAND2xp33_ASAP7_75t_R", "NOR2xp33_ASAP7_75t_R",
                      "INVx1_ASAP7_75t_R")) / 3.0
        e_ff = cell_energy_fj(lib, "DFFASRHQNx1_ASAP7_75t_R")
        hw.update(e_gate_fj=e_gate, e_ff_fj=e_ff)
        for w, elems in FULL_ROW.items():
            def best(top):
                c = [r for (t, n, ww), r in by.items() if t == top and ww == w]
                return max(c, key=lambda r: r["elems"]) if c else None
            add, cmp_, ctl = (best("rise_added_only"), best("rise_match_only"),
                              best("rise_pim_ctrl"))
            if not (add and cmp_):
                continue
            a_add = add["area_um2"] / add["elems"]
            a_cmp = cmp_["area_um2"] / cmp_["elems"]
            r = a_add / a_cmp
            path = max(x["abc_delay_ps"] for x in (add, ctl) if x)
            gates_per_elem = (add["cells"] - add["seq_cells"]) / add["elems"]
            import math
            e_tick = (w * e_ff + 2 * math.log2(elems) * e_gate) * KAPPA_E * 1e-6
            e_hit = elems * e_ff * KAPPA_E * 1e-6
            e_query = elems * (2 * gates_per_elem * e_gate + 2 * e_ff) \
                * KAPPA_E * 1e-6
            hw["points"][str(w)] = dict(
                idx_w=w, elems_full_row=elems, synth_elems_added=add["elems"],
                synth_elems_cmp=cmp_["elems"],
                area_added_um2_per_elem=a_add, area_cmp_um2_per_elem=a_cmp,
                area_added_um2_per_subarray=a_add * elems,
                area_cmp_um2_per_subarray=a_cmp * elems,
                ratio_added_over_cmp=r,
                added_mm2_chip=r * PLUTO_AREA["match_logic"],
                rise_b_mm2=PLUTO_AREA["BSA"] + r * PLUTO_AREA["match_logic"],
                rise_g_mm2=PLUTO_AREA["GMC"] + r * PLUTO_AREA["match_logic"],
                asap7_path_ps=path, path_elems=max(x["elems"] for x in
                                                    (add, ctl) if x),
                kappa_t_implied=LEGACY["t_miss_ns"] * 1e3 / path,
                e_tick_nj=e_tick, e_hit_nj=e_hit, e_query_nj=e_query)
        if "8" in hw["points"]:
            p = hw["points"]["8"]
            energies = {k: p[k] for k in energies}
            cross = dict(asap7_path_ps=p["asap7_path_ps"],
                         kappa_t_implied=p["kappa_t_implied"])
    out = dict(LEGACY, **energies,
               _provenance=dict(
                   timing="legacy paper constants (Genus 90 nm, scaled to "
                          "22 nm); cross-checked by hw/ ASAP7 flow",
                   energy="first-order estimate from ASAP7 liberty, scaled "
                          f"by kappa_e={KAPPA_E:.2f}; see flow/make_constants.py",
                   **cross))
    (ROOT / "constants").mkdir(exist_ok=True)
    (ROOT / "constants" / "risepim_periphery.json").write_text(
        json.dumps(out, indent=1))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "hardware.json").write_text(json.dumps(hw, indent=1))
    print(json.dumps(out))
    for w, p in hw["points"].items():
        print(f"idx_w={w}: added/cmp area ratio r={p['ratio_added_over_cmp']:.3f} "
              f"-> +{p['added_mm2_chip']:.2f} mm2; RISE-B {p['rise_b_mm2']:.2f}, "
              f"RISE-G {p['rise_g_mm2']:.2f} mm2; ASAP7 path "
              f"{p['asap7_path_ps']:.0f} ps (kappa_t {p['kappa_t_implied']:.1f}x)")


if __name__ == "__main__":
    main()
