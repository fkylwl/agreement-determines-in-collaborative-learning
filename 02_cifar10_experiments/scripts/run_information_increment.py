#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
from datetime import datetime, timezone
import fcntl
import json
import multiprocessing as mp
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controlcore.information_increment import build_jobs, job_name, run_job
from controlcore.information_io import code_hashes, dataset_hashes, load_config, object_hash, sha256, software_versions, training_contract, write_csv, write_json
from controlcore.natural_information import FEATURE_VERSION


def main(*, collection: bool = False) -> int:
    parser = argparse.ArgumentParser(description="Natural information diagnostics and matched policy propagation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--models")
    parser.add_argument("--frozen-manifest")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after-round", type=int, help="Stop with a resumable, explicitly partial result")
    args = parser.parse_args()
    if args.workers < 1 or (args.stop_after_round is not None and args.stop_after_round < 1):
        parser.error("Workers and stopping round must be positive")
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    jobs = build_jobs(config)
    if not jobs:
        parser.error("The template has no jobs; freeze a formal config or select a development config")
    stage = config["protocol"]["stage"]
    if collection and (stage == "formal_holdout" or any(j["arm"] not in {"natural", "static", "random"} for j in jobs)):
        parser.error("Collection accepts only development/smoke natural, static, and random trajectories")
    sources = code_hashes()
    versions = software_versions()
    dataset_root = Path(config["dataset"]["root"])
    if not dataset_root.is_absolute():
        for candidate in (Path.cwd() / dataset_root, ROOT / dataset_root, ROOT.parent / dataset_root):
            if candidate.exists():
                dataset_root = candidate.resolve()
                break
        else:
            dataset_root = (ROOT / dataset_root).resolve()
    data_identity = dataset_hashes({**config, "dataset": {**config["dataset"], "root": str(dataset_root)}})
    manifest = None
    models_path = None if args.models is None else Path(args.models).resolve()
    if stage == "formal_holdout" and not bool(config["protocol"].get("portable", False)):
        if not args.frozen_manifest or not config["protocol"].get("frozen"):
            parser.error("Formal runs require a frozen config and --frozen-manifest")
        manifest = json.loads(Path(args.frozen_manifest).read_text())
        if sha256(config_path) != manifest["config_sha256"] or sources != manifest["code_hashes"] or data_identity != manifest["dataset_hashes"] or versions != manifest["software_versions"]:
            parser.error("Frozen configuration, execution code, or raw dataset changed")
        frozen_models = Path(manifest["models_path"])
        if models_path is None:
            models_path = frozen_models
        if sha256(models_path) != manifest["models_sha256"]:
            parser.error("Selector bundle does not match the formal manifest")
    bundle = None if models_path is None else json.loads(models_path.read_text())
    if bundle is not None:
        if bundle["feature_version"] != FEATURE_VERSION or bundle["contract"] != training_contract(config):
            parser.error("Frozen feature or training contract does not match this run")
        if bundle["code_hashes"] != sources or bundle["dataset_hashes"] != data_identity or bundle["software_versions"] != versions:
            parser.error("Model bundle was fitted with different code or data")
        if not set(config["experiment"]["operators"]) <= set(bundle["operators"]):
            parser.error("An operator has no separately calibrated selector bundle")
    if any(j["arm"] in {"g", "gm", "gmr"} for j in jobs) and bundle is None:
        parser.error("The learned policies require --models")
    effective = copy.deepcopy(config)
    effective["dataset"]["root"] = str(dataset_root)
    if args.device:
        effective["training"]["device"] = args.device
    model_hash = None if models_path is None else sha256(models_path)
    signature = object_hash({"config": config, "code": sources, "dataset": data_identity, "models": model_hash, "versions": versions, "device": effective["training"]["device"]})
    output = Path(args.out).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another runner owns this output directory; use --workers within one runner")
        metadata_path = output / "metadata.json"
        if metadata_path.exists():
            if not args.resume:
                parser.error("Existing output requires --resume; no files were overwritten")
            if json.loads(metadata_path.read_text())["signature"] != signature:
                parser.error("Resume refused: config, code, data, model bundle, or device changed")
        else:
            if any(p.name != ".run.lock" for p in output.iterdir()):
                parser.error("Refusing to use a nonempty output directory without matching metadata")
            write_json(metadata_path, {
                "schema": 1, "created_at": datetime.now(timezone.utc).isoformat(), "config": config,
                "signature": signature, "code_hashes": sources, "dataset_hashes": data_identity,
                "software_versions": versions,
                "models_path": None if models_path is None else str(models_path), "models_sha256": model_hash,
                "frozen_manifest_sha256": None if args.frozen_manifest is None else sha256(Path(args.frozen_manifest)),
                "runtime_device": effective["training"]["device"], "jobs": jobs,
            })
        summaries, pending = [], []
        for job in jobs:
            directory = output / "jobs" / job_name(job)
            summary_path = directory / "summary.json"
            if args.resume and summary_path.exists():
                summary = json.loads(summary_path.read_text())
                if summary["signature"] != signature:
                    parser.error("A job summary has a different execution signature")
                if summary["status"] == "complete":
                    summaries.append(summary)
                    print(f"SKIP {job_name(job)}", flush=True)
                    continue
            pending.append((job, directory))
        print(f"{len(pending)} pending / {len(jobs)} jobs; workers={args.workers}; stage={stage}", flush=True)

        def consume(summary):
            summaries.append(summary)
            write_csv(output / "endpoint_summary.csv", sorted(summaries, key=job_name))
            print(f"{summary['status'].upper()} {job_name(summary)} {summary['completed_rounds']}/{summary['rounds']}", flush=True)

        if args.workers == 1:
            for job, directory in pending:
                consume(run_job(effective, job, directory, signature, bundle, resume=args.resume, stop_after_round=args.stop_after_round))
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as executor:
                futures = {executor.submit(run_job, effective, job, directory, signature, bundle, resume=args.resume, stop_after_round=args.stop_after_round): job for job, directory in pending}
                for future in as_completed(futures):
                    consume(future.result())
        write_csv(output / "endpoint_summary.csv", sorted(summaries, key=job_name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
