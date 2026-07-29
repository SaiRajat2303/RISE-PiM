#!/usr/bin/env python3
"""Merge multiple Liberty files into one library group (for Yosys/ABC).

Yosys's `abc -liberty` / `stat -liberty` read a single library group, but
ASAP7 splits its cells across five files (INVBUF, SIMPLE, AO, OA, SEQ).
This splices all top-level cell() groups under the first file's header --
equivalent in spirit to OpenROAD-flow-scripts' util/mergeLib.pl.
Usage: merge_lib.py OUT.lib FIRST.lib [MORE.lib ...]
"""
import sys, re

def extract(path):
    txt = open(path).read()
    lib = txt.find("library")
    body_start = txt.find("{", lib) + 1
    depth, i, n = 1, body_start, len(txt)
    cells, header_end = [], None
    pat = re.compile(r'(cell\s*\()|([{}])')
    while i < n and depth > 0:
        m = pat.search(txt, i)
        if not m:
            break
        if m.group(2) == "{":
            depth += 1; i = m.end()
        elif m.group(2) == "}":
            depth -= 1; i = m.end()
        elif depth == 1:
            if header_end is None:
                header_end = m.start()
            j = txt.find("{", m.end() - 1)
            d, k = 0, j
            while k < n:
                if txt[k] == "{": d += 1
                elif txt[k] == "}":
                    d -= 1
                    if d == 0: break
                k += 1
            cells.append(txt[m.start():k + 1])
            i = k + 1
        else:
            i = m.end()
    header = txt[:header_end] if header_end else txt[:body_start]
    return header, cells

def main():
    out_path, first, rest = sys.argv[1], sys.argv[2], sys.argv[3:]
    header, allcells = extract(first)
    for p in rest:
        _, c = extract(p)
        allcells += c
    header = re.sub(r'library\s*\(\s*"?([\w.\-]+)"?\s*\)',
                    'library (asap7_merged_rvt_tt)', header, count=1)
    with open(out_path, "w") as f:
        f.write(header)
        f.write("\n".join(allcells))
        f.write("\n}\n")
    print(f"merged {len(allcells)} cells -> {out_path}")

if __name__ == "__main__":
    main()
