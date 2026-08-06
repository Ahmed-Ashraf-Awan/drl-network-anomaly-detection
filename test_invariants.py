"""
test_invariants.py — regression tests for the decisions this project cannot
afford to silently violate.

Motivation. Two incidents in this project were caused by a documented decision
not being enforced anywhere executable:

  * Decision 62 — `ia3c.py`'s defaults still held beta=0.01 / momentum=0.9,
    the combination Decision 38 had shown collapses the model. Three runs and
    a 328-minute rerun were wasted before anyone noticed, because the correct
    values lived only in a markdown table.
  * Decision 66 — three separate files reported three different "current"
    NSL-KDD results, because a path change left one reading a stale artifact.

A decision recorded only in prose will eventually be violated by its own
author. These tests make the important ones executable.

Run:  python test_invariants.py
Exit code 0 = all invariants hold; 1 = at least one violated.
"""
import os
import sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
NSL = os.path.join(BASE, "data", "processed", "nslkdd")

_fails = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        _fails.append(name)


# ---------------------------------------------------------------- hyperparams
def test_ia3c_defaults():
    """Decision 37/38: beta=0.1 and momentum=0 are REQUIRED. beta=0.01 with
    momentum=0.9 collapses IA3C to all-Normal (Decision 62)."""
    import ia3c
    check("IA3C beta default is 0.1 (not the collapsing 0.01)",
          abs(ia3c.BETA - 0.1) < 1e-9, f"BETA={ia3c.BETA}")
    check("IA3C momentum default is 0 (not the diverging 0.9)",
          abs(ia3c.MOMENTUM) < 1e-9, f"MOMENTUM={ia3c.MOMENTUM}")


def test_a3cad_defaults():
    """Decision 33: gamma=0. gamma=0.99 diverges (loss 272 -> 10,563)."""
    import a3cad
    check("A3CAD gamma default is 0", abs(a3cad.GAMMA) < 1e-9,
          f"GAMMA={a3cad.GAMMA}")


def test_rewards():
    """Decision 35: IA3C reward is +1/0, not the misattributed +-3."""
    from ids_env import REWARD_FNS
    r = REWARD_FNS["ia3c"]
    check("IA3C reward is +1/0", r(1, 1, 5) == 1.0 and r(1, 2, 5) == 0.0)
    a = REWARD_FNS["a3cad"]
    check("A3CAD reward is +1/0 (paper-stated)",
          a(1, 1, 5) == 1.0 and a(1, 2, 5) == 0.0)


def test_cpu_forced():
    """Decision 14: both threaded models must stay on CPU — Python threads
    share CUDA's default stream and silently corrupt tensors."""
    import a3cad, ia3c
    m = a3cad.A3CAD(input_dim=4, n_classes=3, n_epochs=1, n_workers=1)
    check("A3CAD forces CPU", m.device.type == "cpu", str(m.device))
    m2 = ia3c.IA3C(input_dim=4, n_classes=3, n_epochs=1, n_workers=1)
    check("IA3C forces CPU", m2.device.type == "cpu", str(m2.device))


# ------------------------------------------------------------------- refactor
def test_single_training_loop():
    """The 2026-07-30 refactor collapsed three duplicated fit() implementations
    into one. Subclasses must extend via hooks, never by redefining fit()."""
    import a3cad, a3cad_ext, a3cad_select
    own_ext = "fit" in vars(a3cad_ext.A3CADExt)
    own_sel = "fit" in vars(a3cad_select.A3CADSelect)
    check("A3CADExt does not redefine fit()", not own_ext)
    check("A3CADSelect does not redefine fit()", not own_sel)
    check("A3CADSelect inherits from A3CADExt",
          issubclass(a3cad_select.A3CADSelect, a3cad_ext.A3CADExt))


def test_sampling_equivalence():
    """_epoch_indices must reproduce the pre-refactor sampling exactly."""
    from a3cad import A3CAD
    from a3cad_ext import A3CADExt
    from ids_env import IDSEnvironment, a3cad_reward
    rng0 = np.random.default_rng(7)
    X = rng0.random((2000, 6)).astype(np.float32)
    y = rng0.integers(0, 5, 2000)
    env = IDSEnvironment(X, y, reward_fn=a3cad_reward, n_classes=5)

    def legacy(rng, balanced):
        if balanced:
            classes = np.unique(env.y)
            pools = [np.where(env.y == c)[0] for c in classes]
            per = env.n_samples // len(classes)
            idx = np.concatenate([rng.choice(p, per, replace=len(p) < per)
                                  for p in pools])
        else:
            idx = np.arange(env.n_samples)
        rng.shuffle(idx)
        return idx

    for bal in (False, True):
        m = A3CAD(input_dim=6, n_classes=5, balanced_sampling=bal,
                  n_epochs=1, n_workers=1)
        check(f"A3CAD sampling unchanged (balanced={bal})",
              np.array_equal(m._epoch_indices(env, np.random.default_rng(1)),
                             legacy(np.random.default_rng(1), bal)))
    e = A3CADExt(input_dim=6, n_classes=5, resample="class",
                 n_epochs=1, n_workers=1)
    check("A3CADExt resample='class' matches balanced_sampling=True",
          np.array_equal(e._epoch_indices(env, np.random.default_rng(1)),
                         legacy(np.random.default_rng(1), True)))


def test_worker_hook():
    """_worker_fn must route A3CADSelect to its modified worker and everything
    else to the faithful one."""
    import a3cad
    from a3cad_ext import A3CADExt
    from a3cad_select import A3CADSelect, _worker_select
    b = A3CADExt(input_dim=4, n_classes=3, n_epochs=1, n_workers=1)
    fn, extra = b._worker_fn()
    check("A3CADExt uses the faithful worker", fn is a3cad._worker and extra == ())
    s = A3CADSelect(input_dim=4, n_classes=3, n_epochs=1, n_workers=1,
                    action_select="sample", critic_coef=0.5)
    fn2, extra2 = s._worker_fn()
    check("A3CADSelect uses the modified worker",
          fn2 is _worker_select and extra2 == ("sample", 0.5, False, "window"))


def test_logit_adjust_runs():
    """Regression: a3cad_ext once lost `import torch` during refactoring. The
    module still imported, because the use is inside a function body — only
    calling it revealed the break. Import checks are not enough."""
    from a3cad_ext import logit_adjusted_predict, A3CADExt
    m = A3CADExt(input_dim=5, n_classes=3, n_epochs=1, n_workers=1)
    out = logit_adjusted_predict(m, np.random.rand(10, 5).astype(np.float32),
                                 [0.6, 0.3, 0.1])
    check("logit_adjusted_predict executes", out.shape == (10,))


# ----------------------------------------------------------------------- data
def test_label_conventions():
    """Decision 43: `ps` belongs to U2R. The canonical convention must also
    reproduce the literature-standard KDDTest+ counts (R2L 2754 / U2R 200)."""
    for f in ("test_y_fixed.npy", "test_y_canonical.npy"):
        if not os.path.exists(os.path.join(NSL, f)):
            check(f"{f} exists", False, "run label_maps.py")
            return
    fx = np.load(os.path.join(NSL, "test_y_fixed.npy"), allow_pickle=True)
    cn = np.load(os.path.join(NSL, "test_y_canonical.npy"), allow_pickle=True)
    check("fixed map gives R2L 2887 / U2R 67",
          int((fx == 3).sum()) == 2887 and int((fx == 4).sum()) == 67,
          f"{int((fx==3).sum())}/{int((fx==4).sum())}")
    check("canonical map reproduces the literature-standard 2754 / 200",
          int((cn == 3).sum()) == 2754 and int((cn == 4).sum()) == 200,
          f"{int((cn==3).sum())}/{int((cn==4).sum())}")


def test_preprocessing_matches_paper():
    """Decision 48: the paper states 122 NSL-KDD features as
    32 continuous + 6 binary + one-hot(3 protocol / 70 service / 11 flag)."""
    import pickle
    mp = os.path.join(NSL, "meta.pkl")
    if not os.path.exists(mp):
        check("nslkdd/meta.pkl exists", False)
        return
    m = pickle.load(open(mp, "rb"))
    fn = m.get("feature_names") or []
    check("NSL-KDD has 122 features", m.get("feature_count") == 122,
          str(m.get("feature_count")))
    check("one-hot widths are 3 / 70 / 11 as the paper states",
          sum(f.startswith("protocol_type_") for f in fn) == 3 and
          sum(f.startswith("service_") for f in fn) == 70 and
          sum(f.startswith("flag_") for f in fn) == 11)


def test_scaler_fit_on_train_only():
    """No test-set leakage through the scaler: training features must be
    exactly within [0,1]."""
    p = os.path.join(NSL, "train_X.npy")
    if not os.path.exists(p):
        check("nslkdd/train_X.npy exists", False)
        return
    X = np.load(p, mmap_mode="r")
    check("training features scaled to [0,1] (scaler fit on train only)",
          float(np.asarray(X).min()) >= 0.0 and float(np.asarray(X).max()) <= 1.0)


def test_no_inert_worker_params():
    """Audit finding B-1: `batch_size` was an accepted worker parameter, was
    recorded in every logged run config, and was never referenced in either
    worker body � so `--batch_size 32` was a no-op while the real gradient
    batch was t_max=5. Every logged config therefore carried a value that had
    no effect. Guard the whole class of defect, not just that one name: any
    parameter a worker accepts must appear in its body."""
    import ast
    for fname, target in (("a3cad.py", "_worker"),
                          ("a3cad_select.py", "_worker_select")):
        with open(os.path.join(BASE, fname), encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        fn = next(n for n in ast.walk(tree)
                  if isinstance(n, ast.FunctionDef) and n.name == target)
        params = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        used = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name)}
        used |= {n.attr for n in ast.walk(fn) if isinstance(n, ast.Attribute)}
        inert = sorted(params - used - {"self"})
        check(f"{fname}::{target} has no inert parameters",
              not inert, ", ".join(inert) or "none")


def test_run_logger_records_baselines():
    """Decisions 73, 76 and 82 were all withdrawn for the same reason: an
    accuracy compared across datasets with different class balances. On AWID a
    do-nothing classifier scores 0.9221 and on the raw UNSW files 0.9630, so
    accuracy alone is not interpretable. The fix has to be structural -- the
    failure recurred three times while being understood each time -- so
    run_logger records the trivial baseline and macro-recall itself."""
    import numpy as np
    import run_logger
    check("results_log.csv carries trivial + macro_recall columns",
          "trivial" in run_logger.MASTER_LOG_FIELDS
          and "macro_recall" in run_logger.MASTER_LOG_FIELDS)
    y = np.array([0] * 90 + [1] * 10)
    t, m = run_logger._baseline_and_macro(
        {"y_true": y, "y_pred": np.zeros_like(y)})
    check("degenerate model scores trivial 0.90 / macro-recall 0.50",
          abs(t - 0.9) < 1e-9 and abs(m - 0.5) < 1e-9, f"{t}/{m}")
    _, m2 = run_logger._baseline_and_macro({"y_true": y, "y_pred": y})
    check("a working model is distinguished from it by macro-recall",
          abs(m2 - 1.0) < 1e-9 and m2 > m)
    check("missing predictions leave the fields blank, never guessed",
          run_logger._baseline_and_macro({"accuracy": 0.9}) == ("", ""))


def test_epoch_telemetry():
    """For most of this project the only per-epoch record was avg_loss, which
    reveals neither saturation nor collapse. A3CAD's UNSW bimodality (every
    policy saturating to entropy ~0.004 of a possible 2.303) and AWID's
    majority-class capture were both found by probing saved checkpoints after
    the fact -- which cannot show WHEN the divergence began. These metrics cost
    nothing: every quantity is already computed inside the worker."""
    import numpy as np
    import train_metrics
    from ids_env import IDSEnvironment, a3cad_reward
    from a3cad import A3CAD

    acc = train_metrics.EpochMetrics()
    acc.add(n_steps=2, reward=1.0, entropy=0.5)
    acc.add(n_steps=2, reward=0.0, entropy=1.5)
    sm = acc.summary()
    check("EpochMetrics averages by step count",
          abs(sm["reward"] - 0.5) < 1e-9 and abs(sm["entropy"] - 1.0) < 1e-9
          and sm["n_steps"] == 4)
    acc.reset()
    check("EpochMetrics resets between epochs", acc.summary()["n_steps"] == 0)

    rng = np.random.default_rng(0)
    X = rng.random((400, 6)).astype(np.float32)
    y = rng.integers(0, 4, 400)
    env = IDSEnvironment(X, y, reward_fn=a3cad_reward, n_classes=4)
    m = A3CAD(input_dim=6, n_classes=4, n_epochs=2, n_workers=2, seed=1)
    m.fit(env)
    check("A3CAD records one history row per epoch", len(m.history) == 2,
          f"{len(m.history)} rows")
    h = m.history[0]
    missing = [f for f in train_metrics.FIELDS if f not in h]
    check("every declared metric is recorded", not missing,
          ", ".join(missing) or "none")
    check("entropy is reported as a fraction of its maximum too",
          0.0 <= h["entropy_frac"] <= 1.0 + 1e-9, f"{h['entropy_frac']:.3f}")


def test_every_rl_runner_persists_history():
    """Telemetry that is printed but not stored is worth very little, and the
    gap is easy to reintroduce: when this was first wired only a3cad.py and
    ia3c.py passed `history` to run_logger, so d_experiment.py,
    select_experiment.py and holdout_train.py -- including the runner the
    planned entropy sweep uses -- would have printed the entropy and thrown it
    away. Checked by AST rather than by grep so a reformat cannot fool it."""
    import ast
    runners = ["a3cad.py", "ia3c.py", "d_experiment.py",
               "select_experiment.py", "holdout_train.py"]
    missing = []
    for fname in runners:
        path = os.path.join(BASE, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        ok = False
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name == "log_run" and any(k.arg == "history" for k in node.keywords):
                ok = True
        if not ok:
            missing.append(fname)
    check("every model runner persists its per-epoch history",
          not missing, ", ".join(missing) or "none")

    import run_logger
    check("run_logger exposes a reader for stored trajectories",
          hasattr(run_logger, "read_history"))
    check("reading a run with no telemetry returns [] rather than raising",
          run_logger.read_history(os.path.join(BASE, "does_not_exist")) == [])


def test_checkpoint_round_trip():
    """A3CAD.save() writes the run's CONFIG as a record, which carries keys
    that are not constructor arguments. `effective_batch` was added by the
    audit B-1 fix and made every checkpoint written afterwards unloadable --
    undetected for days because nothing loaded one. load() now filters to the
    constructor signature, and this test would have caught it immediately."""
    import tempfile
    from a3cad import A3CAD
    m = A3CAD(input_dim=5, n_classes=3, n_epochs=1, n_workers=1, seed=1)
    m.history = [{"epoch": 1, "entropy": 1.0}]
    path = os.path.join(tempfile.gettempdir(), "invariant_ckpt.pt")
    m.save(path)
    back = A3CAD.load(path)
    check("a freshly saved checkpoint can be loaded back",
          back.input_dim == 5 and back.n_classes == 3)
    check("the per-epoch history survives the round trip",
          len(back.history) == 1)


def main():
    print("Invariant regression tests\n")
    groups = [
        ("Hyperparameter defaults (Decisions 33, 37, 38, 62)",
         [test_a3cad_defaults, test_ia3c_defaults]),
        ("Rewards and device (Decisions 14, 35)", [test_rewards, test_cpu_forced]),
        ("Single training loop (2026-07-30 refactor)",
         [test_single_training_loop, test_sampling_equivalence,
          test_worker_hook, test_logit_adjust_runs,
          test_no_inert_worker_params]),
        ("Reporting discipline (Decisions 73, 76, 82)",
         [test_run_logger_records_baselines, test_epoch_telemetry,
          test_every_rl_runner_persists_history,
          test_checkpoint_round_trip]),
        ("Data pipeline (Decisions 43, 48)",
         [test_label_conventions, test_preprocessing_matches_paper,
          test_scaler_fit_on_train_only]),
    ]
    for title, fns in groups:
        print(f"{title}")
        for fn in fns:
            try:
                fn()
            except Exception as e:
                check(fn.__name__, False, f"{type(e).__name__}: {e}")
        print()

    if _fails:
        print(f"{len(_fails)} invariant(s) VIOLATED:")
        for f in _fails:
            print(f"  - {f}")
        return 1
    print("All invariants hold.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
