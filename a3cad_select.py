"""
a3cad_select.py — two implementation choices inside A3CAD that the deep-dive
re-verification (2026-07-28) found are (a) unstated by the paper and
(b) inconsistent with how this project implemented IA3C.

ISSUE 1 — action selection: argmax vs sampling.
    `a3cad.py` selects the action with `policy.argmax()`. `ia3c.py` samples with
    `torch.multinomial()`, and Decision 17 gives the reason: "A3C is a policy
    gradient method. Epsilon-greedy/argmax produces biased gradients and
    collapses the policy to deterministic single-class output."

    That reasoning applies to A3CAD just as much as to IA3C, yet the two models
    do opposite things. A3CAD uses argmax because Decision 34 reads the paper's
    a*_t as "the best label value" — the action the agent selects — which
    implies greedy selection. So the paper's own formulation may be imposing a
    biased-gradient estimator.

    This is testable rather than arguable: `--action_select sample` runs the
    identical model with multinomial sampling.

ISSUE 2 — the critic loss coefficient.
    `a3cad.py` uses `total_loss = actor_loss + critic_loss`, i.e. an implicit
    weight of 1.0. Mnih 2016 (the A3C reference the paper cites) uses 0.5 for
    the value loss. The paper states no coefficient, so 1.0 is an undocumented
    choice of ours — it belongs in the OURS column of the provenance audit and
    was missing from it. `--critic_coef` makes it explicit and sweepable.

Neither option changes the default behaviour: action_select="greedy" and
critic_coef=1.0 reproduce `a3cad.py` exactly.
"""
import threading
import numpy as np
import torch

from a3cad import DMNN
from a3cad_ext import A3CADExt
from ids_env import IDSEnvironment


def _worker_select(worker_id, global_model, optimizer, lock,
                   X_chunk, y_chunk, reward_fn, n_classes, epoch,
                   gamma, beta, t_max, worker_losses, metrics=None,
                   grad_clip=5.0,
                   action_select="greedy", critic_coef=1.0,
                   rollout_eval=False, step_weight="window"):
    """Identical to a3cad._worker except for the options above.

    rollout_eval (audit finding A-1): a3cad.py holds the network in train()
    mode for the whole worker loop, and DMNN carries two Dropout(0.2) layers.
    The action is therefore chosen under one dropout mask (forward pass 1) but
    its log-probability and V(s_t) are computed under a second (pass 2), and
    V(s_t+1) under a third. The policy gradient is scored against a policy that
    did not select the action, and the TD error mixes two value functions.
    Measured at init: two train()-mode passes disagree on 1 of 8 argmaxes and
    differ by 0.029 nats on the chosen action's log-probability.

    step_weight (audit finding B-2): Eq. 2 weights the squared advantage by
    log(n_t + 1), with n_t described only as "the number of steps per
    iteration". "window" is our original reading -- n_t is the index INSIDE the
    current t_max window, so the 5th transition is weighted log6/log2 = 2.6x
    more than the 1st and the pattern RESETS every 5 steps. Weighting by
    position in an arbitrary window has no obvious justification, and the
    equally plausible alternative is that n_t is the global update counter,
    which makes the weight near-constant within a window and slowly increasing
    over training -- a completely different schedule. "global" implements that
    alternative. The equation is genuinely ambiguous; this makes the choice
    measurable instead of assumed.

    With rollout_eval=True the selection pass runs in eval() mode, matching
    dql.py — the one model in this project that reproduces its paper exactly.
    Default False preserves the faithful behaviour."""
    device = next(global_model.parameters()).device

    env = IDSEnvironment(X_chunk, y_chunk, reward_fn=reward_fn,
                         n_classes=n_classes, shuffle=False,
                         seed=epoch * 100 + worker_id)
    obs, info = env.reset()

    local_model = DMNN(global_model.fc1.in_features,
                       global_model.actor.out_features).to(device)

    total_loss_val, n_updates = 0.0, 0

    while True:
        with lock:
            local_model.load_state_dict(global_model.state_dict())
        local_model.train()

        states, next_states, rewards, actions_taken = [], [], [], []
        terminated = False

        for _ in range(t_max):
            s_t = torch.tensor(obs, dtype=torch.float32,
                               device=device).unsqueeze(0)
            with torch.no_grad():
                if rollout_eval:
                    local_model.eval()
                    policy_t, _ = local_model(s_t)
                    local_model.train()
                else:
                    policy_t, _ = local_model(s_t)

            if action_select == "sample":
                # Standard policy-gradient action selection (as in ia3c.py).
                action = torch.multinomial(policy_t, num_samples=1).item()
            else:
                action = policy_t.argmax(dim=1).item()

            obs_next, reward, terminated, _, info = env.step(action)
            states.append(obs.copy())
            next_states.append(obs_next.copy())
            rewards.append(reward)
            actions_taken.append(action)
            if terminated:
                break
            obs = obs_next

        if len(states) == 0:
            break

        T = len(states)
        s_t = torch.tensor(np.array(states), dtype=torch.float32, device=device)
        s_t1 = torch.tensor(np.array(next_states), dtype=torch.float32,
                            device=device)
        actions = torch.tensor(actions_taken, dtype=torch.long, device=device)
        reward_t = torch.tensor(rewards, dtype=torch.float32, device=device)

        policy, value = local_model(s_t)
        _, value_next = local_model(s_t1)

        R_t = reward_t + gamma * value_next.detach().squeeze(1)
        if terminated:
            R_t[-1] = reward_t[-1]
        td = R_t - value.squeeze(1)
        adv = td.detach()

        log_probs = torch.log(policy[range(T), actions] + 1e-8)
        neg_entropy = (policy * torch.log(policy + 1e-8)).sum(dim=1)
        actor_loss = (-(log_probs * adv) + beta * neg_entropy).mean()

        if step_weight == "global":
            # n_t is the global update counter: one weight for the whole
            # window, growing across training.
            w = torch.log(torch.tensor(float(n_updates + 1),
                                       device=device) + 1)
            critic_loss = (td.pow(2) * w).mean()
        else:
            step_nums = torch.arange(1, T + 1, dtype=torch.float32,
                                     device=device)
            critic_loss = (td.pow(2) * torch.log(step_nums + 1)).mean()

        total_loss = actor_loss + critic_coef * critic_loss

        if metrics is not None:
            import train_metrics
            metrics.add(n_steps=T, **train_metrics.worker_metrics(
                policy, adv, value, reward_t, actor_loss, critic_loss,
                n_classes))

        local_model.zero_grad(set_to_none=True)
        total_loss.backward()

        with lock:
            for gp, lp in zip(global_model.parameters(),
                              local_model.parameters()):
                if lp.grad is not None:
                    if gp.grad is None:
                        gp.grad = lp.grad.clone()
                    else:
                        gp.grad += lp.grad
            torch.nn.utils.clip_grad_norm_(global_model.parameters(),
                                           max_norm=grad_clip)
            optimizer.step()
            optimizer.zero_grad()

        total_loss_val += float(total_loss.item())
        n_updates += 1

        if terminated:
            break

    worker_losses[worker_id] = total_loss_val / max(1, n_updates)


class A3CADSelect(A3CADExt):
    """A3CAD with configurable action selection and critic weight.

    Inherits sampling (including subtype-aware resampling) from A3CADExt and
    overrides only the worker, via the _worker_fn hook.
    """

    def __init__(self, *args, action_select="greedy", critic_coef=1.0,
                 step_weight="window",
                 rollout_eval=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_select = action_select
        self.critic_coef = critic_coef
        self.step_weight = step_weight
        self.rollout_eval = rollout_eval

    def _worker_fn(self):
        return _worker_select, (self.action_select, self.critic_coef,
                                self.rollout_eval, self.step_weight)
