#!/usr/bin/env python3
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.information_increment import build_jobs, job_name
from controlcore.information_io import code_hashes, read_csv, sha256, software_versions, training_contract, write_json
from controlcore.information_selectors import fit_decoders, fit_selectors
from controlcore.natural_information import FEATURE_VERSION


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit seed-held-out information selectors using calibration labels only")
    parser.add_argument("--development-result", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    source, output = Path(args.development_result).resolve(), Path(args.out).resolve()
    metadata = json.loads((source / "metadata.json").read_text())
    config = metadata["config"]
    if config["protocol"]["stage"] not in {"development", "smoke"} or metadata["models_sha256"] is not None:
        parser.error("Fit only from original development collection, never formal or fitted-policy outcomes")
    if config["information_increment"].get("measurement_mode", "attribution") != "attribution":
        parser.error("Deployment timing records do not contain calibration data")
    if code_hashes() != metadata["code_hashes"] or software_versions() != metadata["software_versions"]:
        parser.error("Development code changed; regenerate compatible development records")
    if output.exists() and any(output.iterdir()):
        parser.error("Use a fresh model output directory")
    decisions, pairs, hashes = [], [], {str(source / "metadata.json"): sha256(source / "metadata.json")}
    for job in build_jobs(config):
        directory = source / "jobs" / job_name(job)
        summary = json.loads((directory / "summary.json").read_text())
        if summary["status"] != "complete" or summary["completed_rounds"] != job["rounds"] or summary["signature"] != metadata["signature"]:
            parser.error("Every declared development job must be complete and compatible")
        rows = read_csv(directory / "candidate_decisions.csv")
        natural = read_csv(directory / "natural_pairs.csv")
        if [r["round"] for r in rows] != list(range(1, job["rounds"] + 1)):
            parser.error("Incomplete or duplicated development rounds")
        if any(any(r[k] != job[k] for k in ("seed", "operator", "scenario", "arm")) for r in rows + natural):
            parser.error("Development records have mixed job identities")
        if job["arm"] == "natural" and len(natural) != job["rounds"]:
            parser.error("Natural trajectories require a complete decoder diagnostic record")
        decisions.extend(rows)
        pairs.extend(natural)
        for name in ("summary.json", "candidate_decisions.csv", "natural_pairs.csv"):
            path = directory / name
            hashes[str(path)] = sha256(path)
    bundle = {
        "schema": 1, "feature_version": FEATURE_VERSION, "created_at": datetime.now(timezone.utc).isoformat(),
        "development_stage": config["protocol"]["stage"], "development_seeds": config["experiment"]["seeds"],
        "contract": training_contract(config), "code_hashes": metadata["code_hashes"],
        "software_versions": metadata["software_versions"],
        "dataset_hashes": metadata["dataset_hashes"], "source_hashes": hashes, "operators": {},
    }
    cross_validation = {}
    for operator in config["experiment"]["operators"]:
        print(f"Fitting {operator}: grouped CV for G, GM, GMR and constrained decoder", flush=True)
        selected, cv = fit_selectors([r for r in decisions if r["operator"] == operator], config["selector_fit"])
        decoders = fit_decoders([r for r in pairs if r["operator"] == operator], config["selector_fit"]["decoder_caps"])
        bundle["operators"][operator] = {"selectors": selected, "decoders": decoders}
        cross_validation[operator] = cv
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "models.json", bundle)
    write_json(output / "cross_validation.json", cross_validation)
    print(f"Saved {output / 'models.json'}; calibration-only fit, not formal confirmation", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
