#!/usr/bin/env python3
"""trace_loader.py -- attach real traces from traces/ to a simulator.

Strict by design (conservative philosophy): a missing/misshapen trace file
raises instead of silently falling back, so a 'real' run can never quietly
degrade into the pessimal traceless default.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "pluto" / "pluto_sim"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pluto_core import Operations                     # noqa: E402
from rise_ext import QueryTrace                       # noqa: E402
from rise_partner import PartitionedQueryTrace        # noqa: E402


def _read_batches(path):
    with open(path) as f:
        return [[int(x) for x in line.split()] for line in f if line.strip()]


def _iter_pluto_ops(sim):
    for ix, inst in enumerate(sim.InstructionQueue):
        if inst.op == Operations.pLUTo:
            yield ix, inst


def load_traces(sim, workload_name, traces_root=None):
    """-> {instr_ix: QueryTrace} for every pLUTo op in sim's queue."""
    root = Path(traces_root) if traces_root else ROOT / "traces"
    out = {}
    for ix, inst in _iter_pluto_ops(sim):
        p = root / workload_name / f"{ix}.txt"
        if not p.exists():
            raise FileNotFoundError(
                f"no trace for {workload_name} instruction {ix}: {p}")
        batches = _read_batches(p)
        nb = sim._batches(inst)
        if len(batches) != nb:
            raise ValueError(f"{p}: {len(batches)} batches, skeleton "
                             f"expects {nb}")
        n = inst.LUT.num_entries
        if any(i >= n or i < 0 for b in batches for i in b):
            raise ValueError(f"{p}: index out of LUT range (n={n})")
        out[ix] = QueryTrace.from_index_stream(batches, n)
    return out


def load_partitioned(sim, workload_name, P, mode, traces_root=None):
    """-> {instr_ix: PartitionedQueryTrace} from the same files."""
    root = Path(traces_root) if traces_root else ROOT / "traces"
    out = {}
    for ix, inst in _iter_pluto_ops(sim):
        batches = _read_batches(root / workload_name / f"{ix}.txt")
        out[ix] = PartitionedQueryTrace(batches, inst.LUT.num_entries,
                                        P, mode)
    return out
