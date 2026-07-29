# traces/ -- Phase C landing zone

One file per workload/layer: newline-delimited batches, each batch a
space-separated list of LUT indices (one row-buffer's worth of queries).
Loaders build QueryTrace / PartitionedQueryTrace from these; VC and VS are
DERIVED by rise_sim code (single definition -- the D-d rule), never stored.
Generators (Brevitas/PyTorch hooks, image kernels) land here in Phase C.

## Phase C roster (what gets traced, and why)

Traced for paper results:
  ImgBin, ColorGrade      -- index streams from real images through the
                             vendored LUT definitions (near-break-even regime)
  LeNet4                  -- 14 traces, one per pLUTo instruction (per-layer
                             mult/act); keys = instruction-queue positions;
                             regenerates Table II and settles D1
  Salsa20, VMPC           -- cipher-table streams (adversarial E5; VC,VS -> 1)
  VGG16, LSTM (new)       -- new skeletons + Brevitas traces (plan 2.2)

Baseline-context only (stated honestly in the paper, never claimed):
  VecAdd4_KSA, VecAdd8    -- ZERO pLUTo ops (pure bitwise); nothing for
                             RISE-PIM to accelerate
  CRC8/16/32              -- serial Reduction-bound per pLUTo's own paper
  VecMul*, BitCount*      -- optional arithmetic representatives

File layout: traces/<workload>/<instruction_ix>.txt
Guards: tests/test_workload_smoke.py pins the skeleton census and the
conservative fallback (no trace => RISE cannot beat GMC).
