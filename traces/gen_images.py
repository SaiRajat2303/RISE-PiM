#!/usr/bin/env python3
"""gen_images.py -- real-image index streams for ImgBin and ColorGrade.

pLUTo's artifact defines these workloads only as byte counts; no pixel ever
existed. Here every image contributes its own trace:
  ImgBin      index = 8-bit luminance of each pixel (raster order)
  ColorGrade  index = each 8-bit colour sample (R,G,B interleaved)
Both use a 256-row LUT and 8192 one-byte queries per row buffer.

Image set (>= 10 photographs, see traces/_inputs/SOURCES.md):
  * files bundled in traces/_inputs/
  * photographs shipped inside the installed scikit-image package
    (resolved at run time, nothing is redistributed by this repository)
Output: traces/imgbin_photos/<name>.npz, traces/colorgrade_photos/<name>.npz
(directory names differ from the legacy traces/ImgBin text traces on purpose:
macOS file systems are case-insensitive.)
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "traces" / "_inputs"
SKIMAGE = ["astronaut.png", "camera.png", "chelsea.png", "coffee.png",
           "rocket.jpg", "hubble_deep_field.jpg", "retina.jpg", "moon.png",
           "coins.png", "grass.png", "gravel.png", "brick.png"]
N, PER_BATCH = 256, 8192


def sources():
    out = {}
    for p in sorted(INPUTS.iterdir()):
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            out[("cameraman" if p.stem == "camera" else p.stem)] = p
    try:
        import skimage
        d = Path(skimage.__file__).parent / "data"
        for f in SKIMAGE:
            if (d / f).exists():
                out[Path(f).stem] = d / f
    except ImportError:
        print("scikit-image not installed: using bundled images only",
              file=sys.stderr)
    return out


def main():
    src = sources()
    for wl in ("imgbin_photos", "colorgrade_photos"):
        (ROOT / "traces" / wl).mkdir(parents=True, exist_ok=True)
    seen = set()
    kept = []
    for name, path in src.items():
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if digest in seen:                       # same file under two names
            continue
        seen.add(digest)
        kept.append(name)
        im = Image.open(path)
        gray = np.asarray(im.convert("L"), dtype=np.uint8).reshape(-1)
        rgb = np.asarray(im.convert("RGB"), dtype=np.uint8).reshape(-1)
        np.savez_compressed(ROOT / "traces" / "imgbin_photos" / f"{name}.npz",
                            idx=gray, n=N, per_batch=PER_BATCH)
        np.savez_compressed(ROOT / "traces" / "colorgrade_photos" / f"{name}.npz",
                            idx=rgb, n=N, per_batch=PER_BATCH)
    print(f"images: {len(kept)} -> traces/imgbin_photos, "
          f"traces/colorgrade_photos ({', '.join(kept)})")


if __name__ == "__main__":
    main()
