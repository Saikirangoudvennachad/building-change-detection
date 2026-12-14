"""MLflow tracking: one run per training run, params + per-epoch + final metrics, never weights."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from mlflow.tracking import MlflowClient

from bcd import evaluate as evaluate_cli
from bcd import select_threshold as select_cli
from bcd import tracking
from bcd import train as train_cli

WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".onnx", ".safetensors", ".bin")


def all_artifacts(client: MlflowClient, run_id: str, path: str = "") -> list[str]:
    out = []
    for f in client.list_artifacts(run_id, path):
        out += all_artifacts(client, run_id, f.path) if f.is_dir else [f.path]
    return out


def test_full_pipeline_logs_one_run(fake_levir: Path, tmp_path: Path):
    out = tmp_path / "run"
    common = ["--data", str(fake_levir), "--workers", "0", "--device", "cpu"]
    assert train_cli.main([*common, "--epochs", "2", "--batch-size", "4", "--out", str(out)]) == 0
    assert select_cli.main([*common, "--checkpoint", str(out / "best.pt")]) == 0
    # the fake data has no test split; evaluating val still exercises the logging path
    assert evaluate_cli.main([*common, "--checkpoint", str(out / "best.pt"), "--split", "val"]) == 0

    run_id = (out / "mlflow_run_id").read_text()
    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["model"] == "siamese_unet" and run.data.params["seed"] == "42"
    assert run.data.tags["command"].startswith("python")
    history = client.get_metric_history(run_id, "val_f1")
    assert sorted(m.step for m in history) == [1, 2]
    for key in ("train_loss", "threshold", "final_val_f1", "eval_val_f1", "train_seconds_total"):
        assert key in run.data.metrics, key
    threshold = json.loads((out / "threshold.json").read_text())
    assert run.data.metrics["final_val_f1"] == pytest.approx(threshold["val_at_selected"]["f1"])

    artifacts = all_artifacts(client, run_id)
    assert set(artifacts) == {"config.json", "threshold.json", "eval_val.json"}
    assert not [a for a in artifacts if a.endswith(WEIGHT_SUFFIXES)]


@pytest.mark.parametrize("name", ["best.pt", "model.onnx", "w.safetensors", "notes.txt"])
def test_refuses_to_log_weights_or_non_json(tmp_path: Path, name: str):
    f = tmp_path / name
    f.write_bytes(b"x")
    with pytest.raises(ValueError, match="refusing"):
        tracking.log_json_artifact("unused", f)


def test_import_existing_run(fake_levir: Path, tmp_path: Path):
    out = tmp_path / "old_run"
    assert train_cli.main(["--data", str(fake_levir), "--epochs", "2", "--batch-size", "4", "--workers", "0",
                           "--device", "cpu", "--out", str(out), "--no-mlflow"]) == 0
    assert not (out / "mlflow_run_id").exists()
    run_id = tracking.import_run(out)
    run = MlflowClient().get_run(run_id)
    assert run.data.tags["imported"] == "true"
    assert len(MlflowClient().get_metric_history(run_id, "val_f1")) == 2
    with pytest.raises(SystemExit):
        tracking.import_run(out)  # a second import would duplicate the run
