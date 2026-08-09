"""
train_metrics.py -- per-epoch training telemetry for the A3C-style models.

Why this exists. For most of this project the only thing recorded per epoch was
`avg_loss`, and that is the one number that tells you least. Two failures went
undiagnosed for weeks as a direct result:

  * A3CAD's UNSW runs are bimodal, and the cause turned out to be that every
    policy saturates to an entropy of ~0.004 out of a possible 2.303 well
    before training ends (Decision 79). The loss curve looks fine throughout.
  * On AWID the faithful configurations degenerate to a single class. The
    reward signal shows this immediately -- a class-blind +1/0 reward pays 0.92
    for predicting Normal forever -- but the reward was never logged.

Both were eventually found by probing saved checkpoints *after* the fact, which
only works when a checkpoint happens to survive and cannot show WHEN the
divergence began. Recording the metrics during training is strictly better and
costs nothing: every quantity here is already computed inside the worker's
existing forward and backward pass.

What is recorded, per epoch, averaged over all workers and steps:

    reward          mean reward per step -- collapse shows up here first, as
                    reward pinned at the majority-class frequency
    entropy         mean policy entropy in nats; compare against ln(n_classes)
    entropy_frac    entropy as a fraction of that maximum, so it is comparable
                    across datasets with different class counts
    max_prob        mean of max softmax probability -- saturation, directly
    actor_loss      the two loss terms separately; the total hides which one
    critic_loss       is dominating
    adv_abs         mean |advantage| -- vanishing advantage means no learning
                    signal regardless of what the loss does
    value_mean      mean critic output V(s)
    value_sd        spread of V(s) across states; near-zero means the critic
                    has become state-independent and the advantage is noise
    grad_norm       pre-clip gradient norm, to see clipping saturate
    n_steps         steps contributing, so averages can be weighted correctly

Thread safety: workers are Python threads sharing one accumulator, so every
update takes a lock. Accumulation is sums-and-counts, not per-step arrays, so
the memory cost is constant and the lock is held for a few float adds.
"""
import threading

FIELDS = ("reward", "entropy", "entropy_frac", "max_prob", "actor_loss",
          "critic_loss", "adv_abs", "value_mean", "value_sd", "grad_norm")


class EpochMetrics:
    """Thread-safe sum/count accumulator, reset once per epoch."""

    def __init__(self):
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self._sums = {k: 0.0 for k in FIELDS}
            self._n = 0

    def add(self, n_steps=1, **values):
        """Add one update's worth of metrics. Unknown keys are ignored rather
        than raising, so a worker variant can log a subset."""
        with self._lock:
            for k, v in values.items():
                if k in self._sums and v is not None:
                    self._sums[k] += float(v) * n_steps
            self._n += n_steps

    def summary(self):
        with self._lock:
            if self._n == 0:
                return {k: float("nan") for k in FIELDS} | {"n_steps": 0}
            out = {k: self._sums[k] / self._n for k in FIELDS}
            out["n_steps"] = self._n
            return out


def worker_metrics(policy, adv, value, reward_t, actor_loss, critic_loss,
                   n_classes, grad_norm=None):
    """Extract the per-update telemetry from tensors the worker already has.

    Detached and converted to floats here, so nothing in the training graph is
    kept alive by the metrics.
    """
    import torch
    with torch.no_grad():
        p = policy.detach()
        ent = float((-(p * torch.log(p + 1e-12)).sum(dim=1)).mean())
        max_ent = float(torch.log(torch.tensor(float(n_classes))))
        v = value.detach().squeeze(-1)
        return dict(
            reward=float(reward_t.detach().mean()),
            entropy=ent,
            entropy_frac=ent / max_ent if max_ent > 0 else 0.0,
            max_prob=float(p.max(dim=1).values.mean()),
            actor_loss=float(actor_loss.detach()),
            critic_loss=float(critic_loss.detach()),
            adv_abs=float(adv.detach().abs().mean()),
            value_mean=float(v.mean()),
            value_sd=float(v.std()) if v.numel() > 1 else 0.0,
            grad_norm=float(grad_norm) if grad_norm is not None else None,
        )


def format_line(epoch, n_epochs, avg_loss, m):
    """One compact console line. Entropy is shown as a fraction of its maximum
    because that is the number that reveals saturation at a glance."""
    return (f"  Epoch {epoch:2d}/{n_epochs} | loss={avg_loss:.4f} "
            f"| R={m['reward']:.3f} "
            f"| H={m['entropy']:.3f} ({m['entropy_frac']*100:4.1f}% of max) "
            f"| maxp={m['max_prob']:.3f} "
            f"| |adv|={m['adv_abs']:.3f} "
            f"| V={m['value_mean']:.2f}+/-{m['value_sd']:.2f}")


def write_history(path, history):
    """Persist the per-epoch history next to the run snapshot."""
    import csv
    if not history:
        return None
    # `lr` is set by the training loop, not by the worker accumulator, so it
    # is not in FIELDS -- but it must still be written, or the learning-rate
    # schedule becomes the one thing the telemetry cannot show.
    cols = ["epoch"] + list(FIELDS) + ["lr", "n_steps", "avg_loss"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in history:
            w.writerow(row)
    return path
