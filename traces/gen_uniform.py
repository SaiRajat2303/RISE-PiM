#!/usr/bin/env python3
"""gen_uniform.py -- adversarial near-uniform index streams.

Stream-cipher table lookups (pLUTo's Salsa20 / VMPC workloads) index their
256-entry tables with keystream/state bytes, which are uniformly distributed
by construction; a seeded uniform byte stream is therefore a faithful trace.
With 8192 queries per row buffer every LUT row is hit (VC = VS = 1): the
regime where selective activation and early exit cannot help.
A second, 9-bit stream covers 512-row LUTs.
Output: traces/adversarial/uniform8.npz, uniform9.npz
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    out = ROOT / "traces" / "adversarial"
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260713)
    np.savez_compressed(out / "uniform8.npz",
                        idx=rng.integers(0, 256, 64 * 8192, dtype=np.uint16),
                        n=256, per_batch=8192)
    np.savez_compressed(out / "uniform9.npz",
                        idx=rng.integers(0, 512, 64 * 7281, dtype=np.uint16),
                        n=512, per_batch=7281)
    print("adversarial: uniform8 (256-row), uniform9 (512-row), 64 batches each")


if __name__ == "__main__":
    main()
