#!/usr/bin/env python3
"""check_paper.py -- is the manuscript in sync with the flow?

Usage: python3 flow/check_paper.py <paper-folder> [main.tex]
Checks that
  1. <paper>/generated/ is byte-identical to results/paper/ (nothing stale,
     nothing edited by hand);
  2. every \\Macro the manuscript uses from numbers.tex is defined;
  3. every generated table and figure is actually included;
  4. the prose contains no hand-typed result-like number (x.xx\\times or
     xx.x\\%) outside comments -- results must come from macros.
"""
import filecmp
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "results" / "paper"


def main():
    paper = Path(sys.argv[1])
    tex = paper / (sys.argv[2] if len(sys.argv) > 2 else "access.tex")
    bad = []
    names = sorted(p.name for p in GEN.iterdir())
    for n in names:
        q = paper / "generated" / n
        if not q.exists() or not filecmp.cmp(GEN / n, q, shallow=False):
            bad.append(f"stale or missing: generated/{n}")
    src = "\n".join(l.split("%")[0] if not l.strip().startswith("%") else ""
                    for l in tex.read_text().replace("\\%", "\x00")
                    .splitlines()).replace("\x00", "\\%")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}",
                             (GEN / "numbers.tex").read_text()))
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)", src))
    known_tex = {"PARstart", "IEEEmembership", "COMMENT", "STATE", "WHILE",
                 "ENDWHILE", "IF", "ENDIF", "EOD", "BibTeX", "VCmax",
                 "AtBeginDocument", "DeclareMathVersion", "SetSymbolFont",
                 "SetMathAlphabet", "IEEEbiography"}
    for u in sorted(used - defined - known_tex):
        bad.append(f"macro used but not generated: \\{u}")
    for n in names:
        if n != "numbers.tex" and n.rsplit(".", 1)[0] not in src:
            bad.append(f"generated but not included: {n}")
    body = src.split("\\begin{thebibliography}")[0]
    for m in re.finditer(r"(?<![\w.{\\])(\d+\.\d+)(\$\\times\$|\\%)", body):
        bad.append(f"hand-typed result? '{m.group(0)}'")
    if bad:
        print("\n".join(bad))
        sys.exit(1)
    print(f"paper in sync: {len(names)} generated files identical, "
          f"{len(used & defined)} macros used, no hand-typed results")


if __name__ == "__main__":
    main()
