## RISE-PiM 

Evaluation artifact for **RISE-PIM** (Row Index Selective Activation and
Early-Exit for LUT-based Processing-In-Memory), including the
**partner-subarray** extension. Built directly on top of the pLUTo
(MICRO'22) artifact, vendored unmodified and pinned, so that every baseline
number is produced by upstream code byte-identically and every RISE-PIM
number is separated from it by an explicit, guarded boundary.

## Design principles

1. **Vendor, never edit.** `third_party/pluto/` is byte-identical to the
   pinned upstream commit (see `UPSTREAM.md`); enforced by a sha256
   manifest guard and a behavioral fidelity guard (576 reference rows).
2. **One methodology.** Baselines and RISE-PIM share the same DRAM command
   energies/timings from the vendored memory model.
3. **Conservative by construction.** A missing trace makes RISE-PIM assume
   a full sweep and therefore *lose* to the baseline -- absent data can
   never flatter a result (guarded).


## Quickstart

    pip install -r requirements.txt      # numpy, pillow, matplotlib,
                                         # scikit-image (photos), torch (LeNet)
    make guards          # 7 guard suites: vendor integrity, 576-row baseline
                         #   fidelity, RISE cross-check, partner guards,
                         #   16-skeleton smoke + conservative fallback,
                         #   barrier semantics, real-trace pipeline,
                         #   query-model guards (the model behind the paper)
    make demo            # single RISE vs pLUTo-GMC (ImgBin cross-check)
    make partner-demo    # partner mechanism: per-query latency behavior
    make imgbin-real     # three real photographs through the full pipeline
    make head-to-head    # E1-lite: GSA/BSA/GMC vs RISE vs partner variants

## Reproducing the paper

Every number, table and figure in the manuscript comes from this flow; the
manuscript contains no hand-typed result.

    make paper                             # traces -> results -> tables/figures
    make sync-paper  PAPER=/path/to/paper  # copy into <paper>/generated/
    make check-paper PAPER=/path/to/paper  # fail if the paper is stale or has
                                           #   hand-typed result numbers

`make paper` runs, in order:

| step | script | output |
|---|---|---|
| traces | `traces/gen_images.py` | 14 photographs -> ImgBin / ColorGrade index streams |
| | `traces/gen_uniform.py` | uniform (cipher-like) adversarial streams |
| | `traces/gen_lenet.py` (W4A5, W6A6, W8A8) | trains + quantizes LeNet-5 on MNIST, checks the LUT-driven model bit-for-bit against integer arithmetic, emits per-layer multiplication and activation index streams |
| constants | `flow/make_constants.py` | `constants/risepim_periphery.json`, `results/hardware.json` (area ratio, timing cross-check, first-order periphery energy) from `hw/reports/synth_sweep.json` |
| evaluation | `flow/evaluate.py` | `results/results.json`: VC / VS / VC_max and every design's time, energy and activations per trace and per workload |
| report | `flow/report.py` | `results/paper/numbers.tex` (one macro per number quoted in the text), `tab_*.tex`, `fig_*.pdf` |

The cost model is `rise_sim/query_model.py`: pLUTo's three variants (formulas
checked against the vendored simulator), RISE-PIM on a buffered back end
(RISE-B) and on a gated-cell back end (RISE-G), the two single-mechanism
ablations, partner sweeps, the ungated split-sweep baseline, large LUTs that
span several subarrays, and barrier / per-subarray-retirement scheduling.
VC and VS are defined once, per query (one row buffer), in that file.

MNIST: put the four IDX `.gz` files in `traces/_inputs/mnist/` (or let
torchvision download them). `RISE_THREADS=<n>` sets the PyTorch thread count.
Training is seeded; a full `make paper` takes about 15 minutes on two cores.

To add a workload, write `traces/<name>/<op>.npz` with arrays `idx` (the LUT
index of every query, in execution order), `n` (LUT rows) and `per_batch`
(queries per row buffer); `flow/evaluate.py` picks it up automatically.

Hardware side (needs `iverilog`, `yosys`):

    make hw-sim                          # RTL testbenches (single + partner)
    hw/scripts/get_asap7.sh              # fetch + merge ASAP7 liberty (network)
    make hw-synth ELEMS=64
    make hw-sweep                        # area/timing sweep up to a full row
                                         #   buffer -> hw/reports/synth_sweep.json
                                         #   (committed; ~30 min to regenerate)

## Layout

    third_party/pluto/   vendored pLUTo simulator + SPICE decks (MIT, pinned)
    flow/                paper flow: make_constants.py, evaluate.py, report.py,
                         check_paper.py
    rise_sim/            query_model.py (per-query cost model used by the
                         paper); legacy skeleton models: rise_ext.py (single), rise_partner.py
                         (P-way partnered sweeps, range/interleave, completion
                         ladder), partner_model.py (archetype explorer),
                         trace_loader.py (strict trace attachment)
    traces/              trace schema, generators (gen_imgbin.py), inputs
                         (_inputs/ + SOURCES.md), generated index streams
    tests/               the guards (see Quickstart)
    hw/                  control-periphery RTL (partner-parameterized),
                         testbenches, Yosys->ASAP7 synthesis, PDK fetcher
    examples/            run_custom.py (template), run_imgbin_real.py,
                         imgbin_head_to_head.py
    constants/           periphery timing/energy JSON slot (E_overhead of
                         Eq. 5), to be produced by the hw/ ASAP7+OpenSTA flow

## Workload status

Evaluated in the paper with real traces: **ImgBin, ColorGrade** (14
photographs), **LeNet-5 / MNIST** at W4A5, W6A6 and W8A8 (every
multiplication and activation lookup, per layer), and a **uniform**
cipher-like stream. Baselines: all 16 pLUTo workloads, fidelity-gated.
Not yet traced: VGG-16, LSTM, quantized-LLM operators (drop their index
streams into `traces/` as described above).
`VecAdd*` contain zero LUT operations (census-pinned) and are honestly
baseline-only.

## Licensing & provenance

Top-level code: MIT (see `LICENSE`; set the author name before release).
`third_party/pluto/`: MIT, CMU-SAFARI, pinned commit in `UPSTREAM.md`.
Test images: `traces/_inputs/SOURCES.md` (grace_hopper public domain;
camera/baboon are classic test images with unclear redistribution rights --
swap before public release or accept the customary-research-use status).

## Citing

Cite RISE-PIM (reference TBD)

## Roadmap

ASAP7/OpenSTA timing (`hw/sta/`, fills `constants/`); Phase C trace
generators; split-sweep devil's-advocate baseline; Ramulator 2.0 stretch
for inter-command timing realism.
