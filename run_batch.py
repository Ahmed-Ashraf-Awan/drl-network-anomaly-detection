"""
run_batch.py — run a list of training commands sequentially.

A3CAD uses 12 CPU worker threads on a 12-core machine, so runs must not
overlap. This driver executes one command at a time, prints a timestamped
progress line for each, and keeps going if one fails (recording the failure)
so a long unattended batch is not lost to a single bad run.

Usage:
    python run_batch.py <batchfile>
where <batchfile> has one shell command per line ('#' comments allowed).

Write commands starting with the token `PY`; it is replaced by the absolute
path of the interpreter running this driver. Writing `venv/Scripts/python.exe`
directly does not work — subprocess uses cmd.exe on Windows, which rejects
forward-slash paths.
"""
import os
import sys
import time
import subprocess
import datetime

BASE = os.path.dirname(os.path.abspath(__file__))


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python run_batch.py <batchfile>")
    with open(sys.argv[1], encoding="utf-8") as f:
        cmds = [l.strip() for l in f
                if l.strip() and not l.strip().startswith("#")]
    py = f'"{sys.executable}"'
    cmds = [py + c[2:] if c.startswith("PY") else c for c in cmds]

    print(f"  {len(cmds)} commands queued\n")
    results = []
    t0 = time.time()
    for i, cmd in enumerate(cmds, 1):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        print(f"  [{stamp}] ({i}/{len(cmds)}) {cmd}", flush=True)
        st = time.time()
        p = subprocess.run(cmd, shell=True, cwd=BASE,
                           capture_output=True, text=True)
        dt = time.time() - st
        ok = p.returncode == 0
        results.append((ok, cmd, dt))
        tail = [l for l in (p.stdout or "").splitlines()
                if any(k in l for k in ("Accuracy", "F1-Score", "Validation",
                                        "KDDTest+", "macro", "R2L"))]
        for l in tail[-6:]:
            print(f"        {l.strip()}", flush=True)
        if not ok:
            print(f"        !! FAILED rc={p.returncode}", flush=True)
            for l in (p.stderr or "").splitlines()[-8:]:
                print(f"        {l}", flush=True)
        print(f"        done in {dt/60:.1f} min", flush=True)

    n_ok = sum(1 for ok, _, _ in results if ok)
    print(f"\n  {n_ok}/{len(results)} succeeded in {(time.time()-t0)/60:.1f} min")
    for ok, cmd, dt in results:
        if not ok:
            print(f"    FAILED: {cmd}")


if __name__ == "__main__":
    main()
