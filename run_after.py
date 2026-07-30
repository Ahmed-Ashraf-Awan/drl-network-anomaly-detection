"""
run_after.py — wait for a running process to exit, then run a batch.

Exists because this project has one hard scheduling rule: never overlap two
training jobs. A3CAD and IA3C both train with 12 asynchronous worker threads,
and CPU contention changes the order in which those threads apply gradient
updates — which changes the result, not just the runtime. The H.1 IA3C run took
136 minutes instead of 90 because analysis work was running alongside it.

So instead of launching a batch immediately and hoping, this blocks until the
named PID is gone and only then starts the queue.

Usage:
    python run_after.py <pid> <batchfile>
"""
import os
import subprocess
import sys
import time
import datetime

BASE = os.path.dirname(os.path.abspath(__file__))
POLL_SECONDS = 30


def alive(pid: int) -> bool:
    """True while the process is running. Uses tasklist on Windows because
    os.kill(pid, 0) reports success for processes we cannot signal."""
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True, text=True, timeout=30).stdout
        return str(pid) in out
    except Exception:
        return False


def main():
    if len(sys.argv) < 3:
        raise SystemExit("usage: python run_after.py <pid> <batchfile>")
    pid = int(sys.argv[1])
    batch = sys.argv[2]

    stamp = lambda: datetime.datetime.now().strftime("%H:%M:%S")
    if alive(pid):
        print(f"  [{stamp()}] waiting for PID {pid} to finish before starting "
              f"{os.path.basename(batch)} (checking every {POLL_SECONDS}s)",
              flush=True)
        waited = 0
        while alive(pid):
            time.sleep(POLL_SECONDS)
            waited += POLL_SECONDS
            if waited % 600 == 0:
                print(f"  [{stamp()}] still waiting ({waited // 60} min)",
                      flush=True)
        print(f"  [{stamp()}] PID {pid} exited after {waited // 60} min of "
              f"waiting; starting the batch", flush=True)
    else:
        print(f"  [{stamp()}] PID {pid} already gone; starting immediately",
              flush=True)

    rc = subprocess.run([sys.executable, os.path.join(BASE, "run_batch.py"),
                         batch], cwd=BASE).returncode
    print(f"  [{stamp()}] batch finished with return code {rc}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
