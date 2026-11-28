#!/usr/bin/env python3
"""
Operator-path reversal channel: when can a diagonal server preconditioner flip
the applied step's first-order task sign relative to the message mean it is
given? Tests the sufficient condition

    kappa < (1 + |r|) / (1 - |r|)   ==>   sign preserved,

with kappa = max(p)/min(p) the preconditioner anisotropy and
r = <d, mbar> / ||d (*) mbar||_1 the normalized signed alignment mass.

Design: one ERA5 federated trajectory per (seed, scenario) advances on the
plain weighted mean; at every round a bank of FedAdam-style preconditioners
(beta2 x tau grid, beta1 = 0 to isolate the preconditioner from momentum)
consumes the SAME message-mean stream, each maintaining its own second-moment
state. All configurations therefore see identical inputs, so differences are
attributable to the operator alone. Server learning rate is excluded by
construction: a positive scalar cannot change the sign.

DEV seeds only. Writes only under results/operator_channel/.
"""
from __future__ import annotations

import csv
import json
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
    probe_loss_and_gradient, seed_everything, train_local,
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
WARMUP = 5           # rounds of second-moment accumulation before measuring
OUT = Path("results/operator_channel")


def log(m: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {m}", flush=True)


def run(seed: int, scen: dict, config: dict, data, rows: list) -> None:
    training, observer = config["training"], config["observer"]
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
    pc = {"batch_size": int(observer["probe_batch_size"]),
          "max_batches_per_client": int(observer["probe_batches_per_client"]),
          "device": device}
    base_lr = float(training["learning_rate"])
    floor = base_lr * float(training.get("lr_min_factor", 0.1))

    configs = [(b2, tau) for b2 in BETA2_GRID for tau in TAU_GRID]
    state = {c: torch.zeros_like(w) for c in configs}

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

        # first-order task reference at the pre-step point: d = -grad L(w)
        _, grad = probe_loss_and_gradient(template, w, control_sets, **pc)
        d = (-grad).to(mbar.device)
        a = d * mbar
        proj_mean = float(a.sum().item())
        l1 = float(a.abs().sum().item())
        r = proj_mean / l1 if l1 > 0 else float("nan")
        rho = (1.0 + abs(r)) / (1.0 - abs(r)) if abs(r) < 1.0 else float("inf")

        for (b2, tau) in configs:
            v = state[(b2, tau)]
            v.mul_(b2).add_((1.0 - b2) * mbar * mbar)
            p = 1.0 / (v.sqrt() + tau)
            kappa = float((p.max() / p.min()).item())
            proj_applied = float(torch.dot(d, p * mbar).item())
            if t < WARMUP:
                continue
            rows.append({
                "seed": seed, "scenario": scen["name"], "round": t,
                "beta2": b2, "tau": tau,
                "kappa": kappa, "r": r, "rho": rho,
                "proj_mean": proj_mean, "proj_applied": proj_applied,
                "reversal": int(np.sign(proj_mean) != np.sign(proj_applied)),
                "mean_task_positive": int(proj_mean > 0),
                "condition_predicts_safe": int(kappa < rho),
            })

        w = (w + mbar).detach().cpu().clone()
        history.append(w.clone())


def main() -> int:
    config = load_frozen_observer_config(OBSERVER_CONFIG)
    data = load_data_from_config(config)
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list = []
    for seed in DEV_SEEDS:
        for scen in SCENARIOS:
            log(f"seed={seed} scenario={scen['name']}")
            run(seed, scen, config, data, rows)

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_round.csv", index=False)

    grid = (df.groupby(["beta2", "tau"])
              .agg(reversal_rate=("reversal", "mean"),
                   median_kappa=("kappa", "median"),
                   rounds=("reversal", "size"))
              .reset_index()
              .sort_values(["beta2", "tau"]))
    grid.to_csv(OUT / "grid.csv", index=False)

    violations = df[(df["condition_predicts_safe"] == 1) & (df["reversal"] == 1)]
    summary = {
        "trajectories": int(df.groupby(["seed", "scenario"]).ngroups),
        "measured_rounds_per_config": int(df.groupby(["beta2", "tau"]).size().iloc[0]),
        "grid": grid.to_dict(orient="records"),
        "r_distribution": {
            "median": float(df.groupby(["seed", "scenario", "round"])["r"].first().median()),
            "q10": float(df.groupby(["seed", "scenario", "round"])["r"].first().quantile(0.1)),
            "q90": float(df.groupby(["seed", "scenario", "round"])["r"].first().quantile(0.9)),
        },
        "sufficient_condition_check": {
            "rounds_predicted_safe": int((df["condition_predicts_safe"] == 1).sum()),
            "violations": int(len(violations)),
            "note": "a violation would falsify kappa < (1+|r|)/(1-|r|) => sign preserved",
        },
        "reversals_from_task_positive_mean": int(
            ((df["reversal"] == 1) & (df["mean_task_positive"] == 1)).sum()),
        "total_reversals": int(df["reversal"].sum()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
