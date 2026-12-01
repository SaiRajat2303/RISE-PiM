#!/usr/bin/env python3
"""synth_sweep.py -- Yosys+ABC synthesis of the RISE-PIM control periphery on
ASAP7 (RVT, TT) over a sweep of (query elements, index width) points.

For every point it synthesizes (a) the full controller rise_pim_ctrl and
(b) the comparator array alone (rise_match_only -- the block shared with
pLUTo's match logic), and records cell count, cell area, sequential cell
count and the ABC `stime` critical combinational delay (no wire-load model).
Output: hw/reports/synth_sweep.json  (consumed by flow/make_constants.py)

Usage: python3 hw/scripts/synth_sweep.py [--points 64x8,512x8,...] [--D 400]
"""
import argparse, json, re, subprocess, sys, time
from pathlib import Path

HW = Path(__file__).resolve().parents[1]
LIB = HW / "pdk/asap7/asap7_merged_RVT_TT.lib"
RPT = HW / "reports"

YS = """
read_verilog -sv {rtl}
chparam -set NUM_ELEMS {n} -set IDX_W {w} {top}
hierarchy -check -top {top}
synth -top {top} -flatten
dfflibmap -liberty {lib}
abc -liberty {lib} -D {D} -script {abc}
opt_clean -purge
tee -o {rpt} stat -liberty {lib}
"""


def run(top, rtl, n, w, D):
    tag = f"{top}_{n}x{w}"
    rpt = RPT / f"stat_{tag}.txt"
    log = RPT / f"yosys_{tag}.log"
    abc = RPT / f"abc_{tag}.script"
    abc.write_text((HW / "syn" / "abc_timing.script").read_text()
                   .replace("{D}", str(D)))
    ys = YS.format(rtl=HW / "rtl" / rtl, n=n, w=w, top=top, lib=LIB, D=D,
                   rpt=rpt, abc=abc)
    t0 = time.time()
    with open(log, "w") as f:
        subprocess.run(["yosys", "-p", ys], stdout=f, stderr=subprocess.STDOUT,
                       check=True)
    txt = rpt.read_text()
    cells = int(re.search(r"Number of cells:\s+(\d+)", txt).group(1))
    area = float(re.search(r"Chip area for module.*?:\s+([\d.]+)", txt).group(1))
    seq = sum(int(m.group(1)) for m in
              re.finditer(r"^\s+(?:DFF|DLL|DHL|SDF|ICG)\w*\s+(\d+)\s*$", txt, re.M))
    seq_area = 0.0
    m = re.search(r"of which used for sequential elements:\s+([\d.]+)", txt)
    if m:
        seq_area = float(m.group(1))
    delays = [float(x) for x in re.findall(r"Delay =\s*([\d.]+) ps", log.read_text())]
    return dict(top=top, elems=n, idx_w=w, cells=cells, area_um2=area,
                seq_cells=seq, seq_area_um2=seq_area,
                abc_delay_ps=(delays[-1] if delays else None),
                runtime_s=round(time.time() - t0, 1), abc_D_ps=D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--points", default="64x8,256x8,1024x8,64x9,256x9,1024x9")
    ap.add_argument("--D", type=int, default=400, help="ABC delay target (ps)")
    ap.add_argument("--tops", default="rise_pim_ctrl,rise_match_only,rise_added_only")
    ap.add_argument("--out", default=str(RPT / "synth_sweep.json"))
    a = ap.parse_args()
    if not LIB.exists():
        sys.exit("ASAP7 liberty missing: run hw/scripts/get_asap7.sh first")
    RPT.mkdir(exist_ok=True)
    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else []
    done = {(r["top"], r["elems"], r["idx_w"]) for r in res}
    for pt in a.points.split(","):
        n, w = (int(x) for x in pt.split("x"))
        for top, rtl in (("rise_pim_ctrl", "rise_pim_ctrl.v"),
                         ("rise_match_only", "rise_match_only.v"),
                         ("rise_added_only", "rise_added_only.v")):
            if (top, n, w) in done or top not in a.tops.split(","):
                continue
            r = run(top, rtl, n, w, a.D)
            print(json.dumps(r), flush=True)
            res.append(r)
            out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
