# rise-pim-eval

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
4. **Claims are guards.** Every property stated in the paper exists here
   as an executable assertion first.

## Quickstart

    pip install -r requirements.txt      # numpy (sims) + pillow (trace gen)
    make guards          # 6 guard suites: vendor integrity, 576-row baseline
                         #   fidelity, RISE cross-check, partner guards,
                         #   16-skeleton smoke + conservative fallback,
                         #   barrier semantics, real-trace pipeline
    make demo            # single RISE vs pLUTo-GMC (ImgBin cross-check)
    make partner-demo    # partner mechanism: per-query latency behavior
    make imgbin-real     # three real photographs through the full pipeline
    make head-to-head    # E1-lite: GSA/BSA/GMC vs RISE vs partner variants

Hardware side (needs `iverilog`, `yosys`):

    make hw-sim                          # RTL testbenches (single + partner)
    hw/scripts/get_asap7.sh              # fetch + merge ASAP7 liberty (network)
    make hw-synth ELEMS=64

## Layout

    third_party/pluto/   vendored pLUTo simulator + SPICE decks (MIT, pinned)
    rise_sim/            RISE-PIM models: rise_ext.py (single), rise_partner.py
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

Runnable with real traces today: **ImgBin, ColorGrade** (photograph-driven;
images bundled). Baselines: all 16 pLUTo workloads, fidelity-gated.
Pending trace generators (Phase C): LeNet (14 per-instruction traces),
VGG16/LSTM (new skeletons), quantized-LLM, Salsa20/VMPC adversarial.
`VecAdd*` contain zero LUT operations (census-pinned) and are honestly
baseline-only.

## Licensing & provenance

Top-level code: MIT (see `LICENSE`; set the author name before release).
`third_party/pluto/`: MIT, CMU-SAFARI, pinned commit in `UPSTREAM.md`.
Test images: `traces/_inputs/SOURCES.md` (grace_hopper public domain;
camera/baboon are classic test images with unclear redistribution rights --
swap before public release or accept the customary-research-use status).

## Citing

This artifact builds on pLUTo; if you use it, cite both RISE-PIM (reference
TBD, under submission) and:

    J. D. Ferreira et al., "pLUTo: Enabling Massively Parallel Computation
    in DRAM via Lookup Tables," MICRO 2022.

## Roadmap

ASAP7/OpenSTA timing (`hw/sta/`, fills `constants/`); Phase C trace
generators; split-sweep devil's-advocate baseline; Ramulator 2.0 stretch
for inter-command timing realism.
