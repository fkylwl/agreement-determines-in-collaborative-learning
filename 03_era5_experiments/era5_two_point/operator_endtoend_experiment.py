#!/usr/bin/env python3
"""
End-to-end operator sweep: does the preconditioner's sign-reversal channel
affect the trajectory it drives, not just the counterfactual single step?

Unlike operator_channel_experiment.py (one trajectory, 15 preconditioners
observing the same mean stream), here EACH configuration drives its own
independent 60-round federated trajectory:

    w <- w + ||m|| * (P (*) m) / ||P (*) m||        (direction-only arm)

The norm match is deliberate. p = 1/(sqrt(v)+tau) changes scale by orders of
magnitude across the tau grid, so an unnormalized comparison of final error
would conflate the sign channel with the effective step size. Matching the
applied norm to the plain-mean norm isolates DIRECTION, which is what the
sign-reversal channel is about. A plain-mean (FedAvg) baseline arm runs under
the identical schedule as reference.

Recorded per round: reversal indicator (sign<d, applied> != sign<d, m>),
kappa, r, and the validation metrics of the trajectory being driven. Recorded
per trajectory: final and best validation RMSE plus final test RMSE.

DEV seeds only. Writes only under results/operator_endtoend/.
"""
from __future__ import annotations

import csv
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from two_point_experiment import (
    FROZEN_ROOT,
    load_data_from_config,
    load_frozen_observer_config,
)

sys.path.insert(0, str(FROZEN_ROOT))
from era5e7.metrics import weighted_mean  # noqa: E402
from era5e7.model import (  # noqa: E402
    configure_determinism, flatten_parameters, make_model,
    probe_loss_and_gradient, raw_metrics, seed_everything, train_local,
)

OBSERVER_CONFIG = FROZEN_ROOT / "configs" / "era5_regional_gru_observer.yaml"
BETA2_GRID = [0.9, 0.99, 0.999]
TAU_GRID = [1e-8, 1e-4, 1e-3, 1e-2, 1e-1]
DEV_SEEDS = [91001, 91002]
SCENARIOS = [
    {"name": "natural_sync", "client_fraction": 1.0, "max_delay": 0},
    {"name": "strong_delayed", "client_fraction": 0.33, "max_delay": 2},
]
ROUNDS = 60
WARMUP = 5
OUT = Path("results/operator_endtoend")


def log(m: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


def run_trajectory(seed, scen, arm, config, data, rounds_rows):
    """arm = ('plain', None) or ('fedadam', (beta2, tau))."""
    training = config["training"]
    observer = config["observer"]
    evaluation = config["evaluation"]
    device = torch.device(str(training["device"]))
    configure_determinism(True)
    seed_everything(seed)
    template = make_model(input_dim=data.input_dim, output_dim=data.output_dim,
                          config=training, seed=seed, device=device)
    w = flatten_parameters(template)
    history = [w.clone()]
    rng = np.random.default_rng(seed + 900_001)
    n_clients = len(data.clients)
    m_sel = max(1, int(round(scen["client_fraction"] * n_clients)))
    control_sets = [c.control for c in data.clients]
    validation_sets = [c.validation for c in data.clients]
    test_sets = [c.test for c in data.clients]
    pc = {"batch_size": int(observer["probe_batch_size"]),
          "max_batches_per_client": int(observer["probe_batches_per_client"]),
          "device": device}
    ec = {"batch_size": int(evaluation["batch_size"]),
          "max_batches_per_client": int(evaluation["max_batches_per_client"]),
          "device": device}
    base_lr = float(training["learning_rate"])
    floor = base_lr * float(training.get("lr_min_factor", 0.1))
    kind, params = arm
    v = torch.zeros_like(w) if kind == "fedadam" else None
    eps = 1e-12
    reversals = 0
    measured = 0
    best_val = float("inf")
    val = None

    for t in range(ROUNDS):
        sel = rng.choice(n_clients, size=m_sel, replace=False)
        delays = (np.zeros(m_sel, dtype=np.int64) if scen["max_delay"] <= 0
                  else rng.integers(0, scen["max_delay"] + 1, size=m_sel))
        lr = floor + 0.5 * (base_lr - floor) * (1 + np.cos(np.pi * t / (ROUNDS - 1)))
        ups, sizes = [], []
        last = len(history) - 1
        for pos, ci in enumerate(sel):
            start = history[max(0, last - int(delays[pos]))]
            trained, _, _ = train_local(
                template, start, data.clients[int(ci)].train,
                epochs=int(training["local_epochs"]), learning_rate=lr,
                batch_size=int(training["batch_size"]),
                max_batches_per_epoch=int(training["max_batches_per_client"]),
                momentum=float(training.get("momentum", 0.9)),
                weight_decay=float(training.get("weight_decay", 1e-4)),
                device=device, seed=seed * 10_000_019 + t * 1009 + int(ci) * 37)
            ups.append(trained - w)
            sizes.append(float(len(data.clients[int(ci)].train)))
        wts = torch.tensor(np.array(sizes) / np.sum(sizes),
                           dtype=ups[0].dtype, device=ups[0].device)
        mbar = weighted_mean(torch.stack(ups), wts)
        mnorm = float(torch.linalg.norm(mbar).item())

        _, grad = probe_loss_and_gradient(template, w, control_sets, **pc)
        d = (-grad).to(mbar.device)
        a = d * mbar
        proj_mean = float(a.sum().item())
        l1 = float(a.abs().sum().item())
        r = proj_mean / l1 if l1 > 0 else float("nan")

        if kind == "plain":
            applied = mbar
            kappa = 1.0
        else:
            b2, tau = params
            v.mul_(b2).add_((1.0 - b2) * mbar * mbar)
            p = 1.0 / (v.sqrt() + tau)
            kappa = float((p.max() / p.min()).item())
            pm = p * mbar
            applied = pm * (mnorm / (float(torch.linalg.norm(pm).item()) + eps))
        proj_applied = float(torch.dot(d, applied).item())
        rev = int(np.sign(proj_mean) != np.sign(proj_applied))
        if t >= WARMUP:
            reversals += rev
            measured += 1

        w = (w + applied).detach().cpu().clone()
        history.append(w.clone())
        val = raw_metrics(template, w, validation_sets, target_mean=data.target_mean,
                          target_std=data.target_std, **ec)
        best_val = min(best_val, float(val["rmse"]))
        rounds_rows.append({
            "seed": seed, "scenario": scen["name"],
            "arm": kind, "beta2": params[0] if params else None,
            "tau": params[1] if params else None,
            "round": t, "kappa": kappa, "r": r,
            "proj_mean": proj_mean, "proj_applied": proj_applied,
            "reversal": rev, "measured": int(t >= WARMUP),
            "val_rmse": float(val["rmse"]),
        })

    test = raw_metrics(template, w, test_sets, target_mean=data.target_mean,
                       target_std=data.target_std, **ec)
    return {
        "seed": seed, "scenario": scen["name"], "arm": kind,
        "beta2": params[0] if params else None,
        "tau": params[1] if params else None,
        "reversal_rate": reversals / max(1, measured),
        "reversals": reversals, "measured_rounds": measured,
        "final_val_rmse": float(val["rmse"]), "best_val_rmse": best_val,
        "final_test_rmse": float(test["rmse"]),
    }


def main() -> int:
    config = load_frozen_observer_config(OBSERVER_CONFIG)
    data = load_data_from_config(config)
    OUT.mkdir(parents=True, exist_ok=True)
    arms = [("plain", None)] + [("fedadam", (b2, tau))
                                for b2 in BETA2_GRID for tau in TAU_GRID]
    rounds_rows: list = []
    traj_rows: list = []
    total = len(DEV_SEEDS) * len(SCENARIOS) * len(arms)
    i = 0
    for seed in DEV_SEEDS:
        for scen in SCENARIOS:
            for arm in arms:
                i += 1
                tag = arm[0] if arm[1] is None else f"fedadam_b{arm[1][0]}_t{arm[1][1]:g}"
                summary = run_trajectory(seed, scen, arm, config, data, rounds_rows)
                traj_rows.append(summary)
                log(f"[{i}/{total}] seed={seed} {scen['name']} {tag}: "
                    f"rev={summary['reversal_rate']:.3f} "
                    f"final_val={summary['final_val_rmse']:.4f} "
                    f"test={summary['final_test_rmse']:.4f}")
                with (OUT / "trajectories.csv").open("w", newline="") as fh:
                    wtr = csv.DictWriter(fh, fieldnames=list(traj_rows[0].keys()))
                    wtr.writeheader()
                    wtr.writerows(traj_rows)
                with (OUT / "per_round.csv").open("w", newline="") as fh:
                    wtr = csv.DictWriter(fh, fieldnames=list(rounds_rows[0].keys()))
                    wtr.writeheader()
                    wtr.writerows(rounds_rows)
    log(f"DONE {len(traj_rows)} trajectories -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
