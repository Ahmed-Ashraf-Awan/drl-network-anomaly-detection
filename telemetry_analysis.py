"""
telemetry_analysis.py -- what does the training telemetry say, across every run?

Individual runs have been read one at a time. This pools them: for each run
with an epoch_metrics.csv, take the FINAL epoch's training signals and the
run's TEST score, and ask which training signal predicts the test outcome.

The question that matters. If a training signal correlates strongly with test
accuracy, the models are limited by optimisation and the signal says how. If
the training signals are healthy and uncorrelated with test accuracy, the
models are learning their training distribution fine and losing it at test
time -- which is a data problem no training change can reach.
"""
import csv, io, os, json, glob
import numpy as np
import run_logger

TRIV = {"nslkdd": 0.4308, "unsw_official": 0.4494, "awid": 0.9221,
        "unsw_raw_ip": 0.9455, "unsw_raw_ip_noip": 0.9455}

rows = list(csv.DictReader(io.open("results_log.csv", encoding="utf-8")))
recs = []
for r in rows:
    if not r.get("run_dir") or "smoke" in (r["notes"] or "").lower():
        continue
    h = run_logger.read_history(r["run_dir"])
    if not h:
        continue
    try:
        acc = float(r["accuracy"])
    except Exception:
        continue
    last = h[-1]
    first = h[0]
    def g(k, d=float("nan")):
        v = last.get(k, d)
        return v if v is not None else d
    recs.append(dict(ds=r["dataset"], model=r["model"], acc=acc,
                     triv=TRIV.get(r["dataset"], float("nan")),
                     margin=acc - TRIV.get(r["dataset"], float("nan")),
                     reward=g("reward"), ent=g("entropy_frac"),
                     maxp=g("max_prob"), adv=g("adv_abs"),
                     vsd=g("value_sd"), vmean=g("value_mean"),
                     r0=first.get("reward"), n_ep=len(h)))

print(f"  pooled {len(recs)} runs that have per-epoch telemetry\n")

def corr(xs, ys):
    x, y = np.array(xs, float), np.array(ys, float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return float("nan"), int(m.sum())
    return float(np.corrcoef(x[m], y[m])[0, 1]), int(m.sum())

print("  Does any FINAL-EPOCH TRAINING signal predict the TEST result?")
print(f"    {'signal':<26}{'vs test accuracy':>18}{'vs margin over trivial':>26}")
for k, lbl in (("reward", "final training reward"),
               ("ent", "final policy entropy"),
               ("maxp", "final max-probability"),
               ("adv", "final |advantage|"),
               ("vsd", "final critic spread")):
    c1, n1 = corr([r[k] for r in recs], [r["acc"] for r in recs])
    c2, _ = corr([r[k] for r in recs], [r["margin"] for r in recs])
    print(f"    {lbl:<26}{c1:>+12.3f} (n={n1:<3}){c2:>+20.3f}")

print()
print("  Same question WITHIN each dataset (pooling across datasets is")
print("  confounded -- AWID sits at 0.92 accuracy by construction):")
for ds in ("nslkdd", "unsw_official", "awid"):
    sub = [r for r in recs if r["ds"] == ds]
    if len(sub) < 6:
        continue
    accs = [r["acc"] for r in sub]
    print(f"\n    {ds}  (n={len(sub)}, test accuracy {min(accs):.3f}-{max(accs):.3f})")
    for k, lbl in (("reward", "final training reward"),
                   ("ent", "final policy entropy"),
                   ("adv", "final |advantage|"),
                   ("vsd", "final critic spread")):
        c, n = corr([r[k] for r in sub], accs)
        flag = "  <-- predicts" if abs(c) > 0.6 else ""
        print(f"      {lbl:<24}r = {c:+.3f}  (n={n}){flag}")

print()
print("  The decisive comparison: TRAINING reward vs TEST accuracy.")
print("  Under a +1/0 reward, training reward IS training accuracy.")
print(f"    {'dataset':<16}{'train reward':>14}{'test acc':>11}{'gap':>9}")
for ds in ("nslkdd", "unsw_official", "awid"):
    sub = [r for r in recs if r["ds"] == ds and np.isfinite(r["reward"])]
    if not sub:
        continue
    tr = np.mean([r["reward"] for r in sub])
    te = np.mean([r["acc"] for r in sub])
    print(f"    {ds:<16}{tr:>14.4f}{te:>11.4f}{(tr-te)*100:>+8.1f}p")
