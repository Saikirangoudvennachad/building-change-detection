"""MLflow experiment tracking: one MLflow run per training run directory.

Store: a local SQLite database at mlruns/mlflow.db, artifacts in mlruns/artifacts
(both gitignored). MLflow 3.x puts the plain-folder backend in maintenance mode and
refuses it by default, so a local SQLite file is used instead; no server is needed.
Override with --tracking-uri or the MLFLOW_TRACKING_URI environment variable.

What gets logged: training config as params, per-epoch train loss / val metrics,
the val-selected threshold, final val and test metrics, and small JSON result files.
Model weights are NEVER logged: log_json_artifact refuses weight-like files and
nothing here calls mlflow.<flavor>.log_model.

The MLflow run id is stored in <run dir>/mlflow_run_id, so bcd.train --resume,
bcd.select_threshold and bcd.evaluate all log into the same MLflow run.

Compare runs:  uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
Import a run trained before tracking existed:
    uv run python -m bcd.tracking import runs/siamese_unet
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.tracking import MlflowClient

EXPERIMENT = "levir-cd-change-detection"
DEFAULT_URI = "sqlite:///mlruns/mlflow.db"
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt", ".onnx", ".bin", ".safetensors", ".h5", ".pkl"}
RUN_ID_FILE = "mlflow_run_id"


def tracking_uri(explicit: str | None = None) -> str:
    return explicit or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI


def _setup(uri: str) -> str:
    if uri.startswith("sqlite:///"):
        Path(uri.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        db_dir = Path(uri.removeprefix("sqlite:///")).parent if uri.startswith("sqlite:///") else Path("mlruns")
        return client.create_experiment(EXPERIMENT, artifact_location=(db_dir / "artifacts").resolve().as_uri())
    return exp.experiment_id


def start_run(run_dir: Path, config: dict, uri: str | None = None, resume: bool = False,
              tags: dict[str, str] | None = None) -> str:
    """Create the MLflow run for run_dir (or reopen it when resuming) and log params; returns the run id."""
    exp_id = _setup(tracking_uri(uri))
    id_file = run_dir / RUN_ID_FILE
    client = MlflowClient()
    if resume and id_file.exists():
        run_id = id_file.read_text().strip()
        client.update_run(run_id, status="RUNNING")
        return run_id
    run = client.create_run(exp_id, run_name=run_dir.name, tags={
        "model": str(config.get("model")), "run_dir": str(run_dir), "git_commit": str(config.get("git_commit")),
        **(tags or {}),
    })
    params = {k: v for k, v in config.items() if k != "command"}
    client.log_batch(run.info.run_id, params=[mlflow.entities.Param(k, str(v)[:6000]) for k, v in params.items()])
    client.set_tag(run.info.run_id, "command", str(config.get("command", "")))
    id_file.write_text(run.info.run_id)
    return run.info.run_id


def run_id_for(run_dir: Path) -> str | None:
    f = run_dir / RUN_ID_FILE
    return f.read_text().strip() if f.exists() else None


def log_metrics(run_id: str, metrics: dict[str, float], step: int | None = None, uri: str | None = None) -> None:
    _setup(tracking_uri(uri))
    MlflowClient().log_batch(run_id, metrics=[
        mlflow.entities.Metric(k, float(v), timestamp=_now_ms(), step=step or 0)
        for k, v in metrics.items() if isinstance(v, int | float)
    ])


def set_tags(run_id: str, tags: dict[str, str], uri: str | None = None) -> None:
    _setup(tracking_uri(uri))
    client = MlflowClient()
    for k, v in tags.items():
        client.set_tag(run_id, k, str(v))


def end_run(run_id: str, status: str = "FINISHED", uri: str | None = None) -> None:
    _setup(tracking_uri(uri))
    MlflowClient().set_terminated(run_id, status=status)


def log_json_artifact(run_id: str, path: Path, uri: str | None = None) -> None:
    """Log a small result file. Refuses anything that looks like model weights."""
    path = Path(path)
    if path.suffix.lower() in WEIGHT_SUFFIXES or path.suffix.lower() != ".json":
        raise ValueError(f"refusing to log {path}: only JSON result files are logged, never weights")
    if path.stat().st_size > 1_000_000:
        raise ValueError(f"refusing to log {path}: larger than 1 MB")
    _setup(tracking_uri(uri))
    MlflowClient().log_artifact(run_id, str(path))


def _now_ms() -> int:
    return int(time.time() * 1000)


def epoch_metrics(record: dict) -> dict[str, float]:
    return {k: v for k, v in record.items() if k != "epoch"}


def threshold_metrics(thr: dict) -> dict[str, float]:
    sel = thr["val_at_selected"]
    if "f1" not in sel:  # several val sets: {root: metrics}; log each set's F1 and the mean
        f1s = {Path(root).name: m["f1"] for root, m in sel.items()}
        return {"threshold": thr["threshold"], "final_val_mean_f1": sum(f1s.values()) / len(f1s),
                **{f"final_val_{name}_f1": f for name, f in f1s.items()}}
    return {"threshold": thr["threshold"],
            **{f"final_val_{k}": sel[k] for k in ("f1", "iou", "precision", "recall")}}


def test_metrics(result: dict) -> dict[str, float]:
    return {f"test_{k}": result[k] for k in ("f1", "iou", "precision", "recall", "overall_accuracy")}


def import_run(run_dir: Path, uri: str | None = None) -> str:
    """Build an MLflow run from the files of a run trained before tracking was added."""
    if run_id_for(run_dir):
        raise SystemExit(f"{run_dir} already has an MLflow run ({run_id_for(run_dir)})")
    config = json.loads((run_dir / "config.json").read_text())
    run_id = start_run(run_dir, config, uri)
    set_tags(run_id, {"imported": "true",
                      "imported_note": "logged after training from config.json, metrics.jsonl, threshold.json, "
                                       "eval_test.json of the original run"}, uri)
    total = 0.0
    for line in (run_dir / "metrics.jsonl").read_text().splitlines():
        rec = json.loads(line)
        total += rec["train_seconds"]
        log_metrics(run_id, epoch_metrics(rec), step=rec["epoch"], uri=uri)
    log_metrics(run_id, {"train_seconds_total": total}, uri=uri)
    for name, fn in (("threshold.json", threshold_metrics), ("eval_test.json", test_metrics)):
        p = run_dir / name
        if p.exists():
            log_metrics(run_id, fn(json.loads(p.read_text())), uri=uri)
            log_json_artifact(run_id, p, uri)
    log_json_artifact(run_id, run_dir / "config.json", uri)
    end_run(run_id, uri=uri)
    return run_id


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MLflow helpers")
    sub = ap.add_subparsers(dest="cmd", required=True)
    imp = sub.add_parser("import", help="log an existing run directory to MLflow")
    imp.add_argument("run_dir", type=Path)
    imp.add_argument("--tracking-uri", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "import":
        print(f"imported {args.run_dir} as MLflow run {import_run(args.run_dir, args.tracking_uri)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
