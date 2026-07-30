"""
run_batch.py — run a list of training commands sequentially.

A3CAD and IA3C use 12 CPU worker threads on a 12-core machine, so runs must not
overlap: contention changes the order in which threads apply gradient updates,
which changes results and not merely runtime. This driver executes one command
at a time, prints a timestamped progress line, and keeps going if one fails so a
long unattended batch is not lost to a single bad run.

Full stdout/stderr for every command is written to
experiments/logs/batch_output/NN.log. Printing only filtered lines used to lose
the output of any script that reports to stdout and nowhere else —
ip_feature_test.py completed successfully in the H.2 batch and its results were
unrecoverable, because unlike the training scripts it does not write to
run_logger.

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
OUT_DIR = os.path.join(BASE, "experiments", "logs", "batch_output")

# Lines echoed to the console as each command finishes. Full output is saved
# regardless, so this is only for at-a-glance progress.
SUMMARY_KEYS = ("Accuracy", "F1-Score", "accuracy", "Validation", "KDDTest+",
                "macro", "R2L", "selected", "fitness")


def save_output(index, cmd, proc):
    """Write one command's complete output to its own log file."""
    try:
        os.makedirs(OUT_DIR, exist_ok=True)
        path = os.path.join(OUT_DIR, "%02d.log" % index)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("$ " + cmd + os.linesep + os.linesep)
            fh.write(proc.stdout or "")
            fh.write(os.linesep + "--- stderr ---" + os.linesep)
            fh.write(proc.stderr or "")
        return path
    except Exception as exc:
        print("        [warn] could not save output: %s" % exc, flush=True)
        return None


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python run_batch.py <batchfile>")
    with open(sys.argv[1], encoding="utf-8") as f:
        cmds = [l.strip() for l in f
                if l.strip() and not l.strip().startswith("#")]
    py = '"%s"' % sys.executable
    cmds = [py + c[2:] if c.startswith("PY") else c for c in cmds]

    print("  %d commands queued" % len(cmds))
    print("  full output -> %s" % OUT_DIR)
    print()
    results = []
    t0 = time.time()

    for i, cmd in enumerate(cmds, 1):
        stamp = datetime.datetime.now().strftime("%H:%M:%S")
        print("  [%s] (%d/%d) %s" % (stamp, i, len(cmds), cmd), flush=True)
        st = time.time()
        proc = subprocess.run(cmd, shell=True, cwd=BASE,
                              capture_output=True, text=True)
        dt = time.time() - st
        save_output(i, cmd, proc)

        ok = proc.returncode == 0
        results.append((ok, cmd, dt))

        tail = [l for l in (proc.stdout or "").splitlines()
                if any(k in l for k in SUMMARY_KEYS)]
        for l in tail[-8:]:
            print("        %s" % l.strip(), flush=True)
        if not ok:
            print("        !! FAILED rc=%d" % proc.returncode, flush=True)
            for l in (proc.stderr or "").splitlines()[-8:]:
                print("        %s" % l, flush=True)
        print("        done in %.1f min" % (dt / 60), flush=True)

    n_ok = sum(1 for ok, _, _ in results if ok)
    print()
    print("  %d/%d succeeded in %.1f min"
          % (n_ok, len(results), (time.time() - t0) / 60))
    for ok, cmd, _ in results:
        if not ok:
            print("    FAILED: %s" % cmd)


if __name__ == "__main__":
    main()
