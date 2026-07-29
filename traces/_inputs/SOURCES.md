# Test image provenance

| file | fetched from | status |
|---|---|---|
| grace_hopper.jpg | matplotlib `lib/matplotlib/mpl-data/sample_data/` (main) | US Navy portrait; public domain (US government work) |
| camera.png | scikit-image tag v0.18.3 `skimage/data/` | classic "cameraman" test image; redistribution rights unclear (scikit-image later replaced it with a CC0 image for this reason) |
| baboon.jpg | OpenCV `samples/data/` (branch 4.x) | classic USC-SIPI test image; redistribution rights unclear; widely mirrored in OSS repos |

Before PUBLIC release of this artifact: keep grace_hopper.jpg; consider
replacing camera.png with scikit-image's current CC0 camera image and
baboon.jpg with any freely licensed photograph. The pipeline is
image-agnostic (traces/gen_imgbin.py --image <path>); the guard
tests/test_real_trace_pipeline.py pins values for the bundled camera.png
and must be re-pinned if the image is swapped.
