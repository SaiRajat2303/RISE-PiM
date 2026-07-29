#!/usr/bin/env python3
"""Guard: the real-image trace pipeline is runnable from the artifact alone.
Regenerates the ImgBin trace from the committed camera.png, loads it through
the strict loader, and pins the derived characterization -- so 'the workloads
are runnable' is an enforced property, not a README claim."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(ROOT / "rise_sim"))

from pluto_core import Workloads                    # noqa: E402
from memory_models import DDR4                      # noqa: E402
from rise_ext import RisePim                        # noqa: E402
from trace_loader import load_traces                # noqa: E402


def test_camera_trace_regenerates_and_loads():
    subprocess.run([sys.executable, str(ROOT / "traces/gen_imgbin.py"),
                    "--image", str(ROOT / "traces/_inputs/camera.png")],
                   check=True, capture_output=True)
    r = RisePim(Workloads.ImgBin, DDR4(), 16, 0.0)
    r.traces = load_traces(r, "ImgBin")
    tr = r.traces[0]
    assert abs(tr.vc() - 0.660) < 0.005, tr.vc()
    assert abs(tr.vs() - 0.916) < 0.005, tr.vs()
    ks = [k for k, _ in tr.ks]
    assert min(ks) < 20 and max(ks) > 245        # the tail-batch spread
    print(f"real-trace pipeline: camera.png -> VC={tr.vc():.3f} "
          f"VS={tr.vs():.3f}, K {min(ks)}-{max(ks)} (pinned)")


if __name__ == "__main__":
    test_camera_trace_regenerates_and_loads()
    print("REAL-TRACE PIPELINE GUARD PASSED")
