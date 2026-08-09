"""
run_chain.py -- run several batch files back to back, cheapest phase first.

The project's hard rule is that training jobs never overlap: A3CAD and IA3C
each use 12 worker threads on a 12-core machine, and contention changes the
order gradients are applied, which changes results and not just runtime.
run_batch.py enforces that inside one file; this enforces it across files, so a
multi-day queue can be started once and left alone.

Phases are ordered so that stopping early loses the least: the ~62 h of AWID
100-epoch runs are last, behind ~21 h of everything else.

Usage:  python run_chain.py batch_k1.txt batch_k2.txt ...
"""
import os
import sys
import time
import datetime
import subprocess

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    names = sys.argv[1:]
    if not names:
        raise SystemExit("usage: python run_chain.py <batchfile> [<batchfile> ...]")
    t0 = time.time()
    for i, name in enumerate(names, 1):
        path = name if os.path.isabs(name) else os.path.join(
            BASE, "experiments", "batches", os.path.basename(name))
        stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
        print(f"\n{'='*70}\n  [{stamp}] phase {i}/{len(names)}: "
              f"{os.path.basename(path)}\n{'='*70}", flush=True)
        rc = subprocess.run([sys.executable, os.path.join(BASE, "run_batch.py"),
                             path], cwd=BASE).returncode
        print(f"  phase {i} finished rc={rc} "
              f"({(time.time()-t0)/3600:.1f} h elapsed)", flush=True)
    print(f"\n  chain complete in {(time.time()-t0)/3600:.1f} h")


if __name__ == "__main__":
    main()
