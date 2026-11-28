#!/usr/bin/env python3
"""
FORMAL holdout runner for the ERA5 two-point construction.

Frozen per PROTOCOL_TWO_POINT_FROZEN_20260805.md:
  seeds 92001..92010, three frozen observer scenarios, 60 rounds,
  events at 15..55 step 5, relative dose 0.05, direction_mode post_step.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path

from two_point_experiment import (
    FROZEN_ROOT,
    TwoPointSpec,
    load_data_from_config,
    load_frozen_observer_config,
    run_two_point_experiment,
)

OBSERVER_CONFIG = FROZEN_ROOT.parent / "configs" / "era5_regional_gru_observer_portable.yaml"
FORMAL_SEEDS = list(range(92001, 92011))
SCENARIOS = [
    {"name": "natural_sync", "client_fraction": 1.0, "max_delay": 0},
    {"name": "sampled_noniid", "client_fraction": 0.44, "max_delay": 0},
    {"name": "strong_delayed", "client_fraction": 0.33, "max_delay": 2},
]
ROUNDS = 60
EVENT_ROUNDS = tuple(range(15, 60, 5))
RELATIVE_DOSE = 0.05
DIRECTION_MODE = "post_step"
OUT = Path("results/formal_holdout")


def log(msg: str) -> None:
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def main() -> int:
    config = load_frozen_observer_config(OBSERVER_CONFIG)
    data = load_data_from_config(config)
    OUT.mkdir(parents=True, exist_ok=True)

    all_events: list[dict] = []
    summaries: list[dict] = []
    total = len(FORMAL_SEEDS) * len(SCENARIOS)
    unit = 0
    for seed in FORMAL_SEEDS:
        for scen in SCENARIOS:
            unit += 1
            spec = TwoPointSpec(
                seed=int(seed),
                scenario=str(scen["name"]),
                client_fraction=float(scen["client_fraction"]),
                max_delay=int(scen["max_delay"]),
                rounds=ROUNDS,
                event_rounds=EVENT_ROUNDS,
                relative_dose=RELATIVE_DOSE,
                direction_mode=DIRECTION_MODE,
            )
            summary, events = run_two_point_experiment(
                data=data, spec=spec, config=config
            )
            summaries.append(summary)
            all_events.extend(events)
            log(
                f"[{unit}/{total}] seed={seed} {scen['name']}: "
                f"centered_err={summary['max_centered_pair_error']:.2e} "
                f"audit ordered {summary['audit_ordered_events']}/{summary['events']} "
                f"mean(+)-(-)={summary['mean_audit_plus_minus']:+.5f}"
            )
            # incremental persistence
            with (OUT / "events.csv").open("w", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=list(all_events[0].keys()))
                writer.writeheader()
                writer.writerows(all_events)
            with (OUT / "summaries.json").open("w") as fh:
                json.dump({
                    "protocol": "PROTOCOL_TWO_POINT_FROZEN_20260805.md",
                    "direction_mode": DIRECTION_MODE,
                    "relative_dose": RELATIVE_DOSE,
                    "event_rounds": list(EVENT_ROUNDS),
                    "summaries": summaries,
                }, fh, indent=2)

    log(f"FORMAL COMPLETE: {len(all_events)} events -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
