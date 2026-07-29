# Vendored upstream: pLUTo (CMU-SAFARI)

- Source:  https://github.com/CMU-SAFARI/pLUTo
- Commit:  74c2e3adf327eb43f5f5e595a150be657c5de6c7
- License: MIT (see LICENSE in this directory)
- Vendored subtrees: pluto_sim/ (analytical timing+energy simulator,
  reference outputs, walkthrough notebook), spice/ (LTSpice decks +
  PTM transistor models; media/ and out/ figures excluded for size).

POLICY: files under third_party/pluto/ are NEVER edited. Baseline results
in any RISE-PIM table are produced by this code byte-identically. Two
guards enforce this:
  1. tests/test_vendor_integrity.py  -- sha256 manifest check
  2. tests/test_fidelity.py          -- behavioral diff against the
     upstream-shipped pysim_reference/*.csv
To pick up an upstream fix: re-vendor at a new commit, update this file
and MANIFEST.sha256, and re-run both guards.
