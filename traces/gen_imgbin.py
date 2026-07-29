#!/usr/bin/env python3
"""gen_imgbin.py -- materialize a REAL ImgBin/ColorGrade query trace.

pLUTo's artifact defines ImgBin only as byte counts (no pixel ever existed).
This generator supplies the missing values: a real photograph, flattened to
the 8-bit grayscale stream the binarization LUT actually indexes, chunked
into exactly the row-buffer batches the vendored skeleton expects.

Usage: python3 traces/gen_imgbin.py [--image traces/_inputs/camera.png]
Image sources (public, fetched by URL recorded here):
  camera.png       scikit-image v0.18.3 test data
  grace_hopper.jpg matplotlib sample_data
  baboon.jpg       OpenCV samples
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads, Operations          # noqa: E402
from memory_models import DDR4                        # noqa: E402
from rise_ext import RisePim                          # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=str(ROOT / "traces/_inputs/camera.png"))
    ap.add_argument("--workload", default="ImgBin")
    args = ap.parse_args()

    sim = RisePim(Workloads[args.workload], DDR4(), 16, 0.0)
    ix, inst = next((i, s) for i, s in enumerate(sim.InstructionQueue)
                    if s.op == Operations.pLUTo)
    n = inst.LUT.num_entries
    nb = sim._batches(inst)
    per_batch = int(sim.memory.row_size_bytes)        # 1-byte index elements
    need = nb * per_batch

    px = np.array(Image.open(args.image).convert("L"), dtype=np.uint8).ravel()
    assert px.max() < n, "pixel exceeds LUT range"
    if len(px) < need:                                # tile to fill skeleton
        px = np.tile(px, need // len(px) + 1)
    px = px[:need]

    out = ROOT / "traces" / args.workload
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{ix}.txt", "w") as f:
        for b in range(nb):
            f.write(" ".join(map(str, px[b*per_batch:(b+1)*per_batch])))
            f.write("\n")
    print(f"{args.workload}: wrote {nb} batches x {per_batch} indices "
          f"(LUT n={n}) from {Path(args.image).name} -> {out}/{ix}.txt")


if __name__ == "__main__":
    main()
