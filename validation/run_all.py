#!/usr/bin/env python3
"""Run all four Noor validation gates (paper Figs. 3, 4, 6/8, 13) and
summarize the results.

Usage:
    python run_all.py            # run all gates (takes several minutes)
    python run_all.py fig3       # run a single gate
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

GATES = [
    ("fig3_convergence.py", "Gate 1 -- Fig. 3: RF center convergence vs eccentricity"),
    ("fig4_phi.py",         "Gate 2 -- Fig. 4: phi tradeoff (compactness vs purity)"),
    ("fig6_vstf_dog.py",    "Gate 3 -- Fig. 6/8: vSTF DoG ratios vs Croner & Kaplan"),
    ("fig13_csf.py",        "Gate 4 -- Fig. 13: spatial contrast sensitivity (CSF)"),
]


def run_gate(script: str, label: str) -> bool:
    print(f"\n{'=' * 70}\n{label}\n{'=' * 70}")
    t0 = time.time()
    proc = subprocess.run([sys.executable, os.path.join(HERE, script)],
                          cwd=HERE)
    dt = time.time() - t0
    ok = proc.returncode == 0
    print(f"[{'PASS' if ok else 'FAIL'}] {script} ({dt:.0f}s)")
    return ok


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    results = {}
    for script, label in GATES:
        if only and only.lower() not in script:
            continue
        results[script] = run_gate(script, label)

    print(f"\n{'=' * 70}\nSUMMARY\n{'=' * 70}")
    all_ok = True
    for script, label in GATES:
        if script in results:
            ok = results[script]
            all_ok &= ok
            print(f"  [{'PASS' if ok else 'FAIL'}] {script}")
    print(f"\nAll gates: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
