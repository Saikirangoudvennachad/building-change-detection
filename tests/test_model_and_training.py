from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from mlflow.tracking import MlflowClient

from bcd import evaluate as evaluate_cli
from bcd import select_threshold as select_cli
from bcd import train as train_cli
from bcd.engine import BCEDiceLoss, binarize, metrics_from_histograms, prob_bins
from bcd.metrics import ChangeMetrics


def test_loss_lower_for_correct_prediction():
    target = torch.zeros(1, 8, 8)
    target[:, 2:5, 2:5] = 1
    loss = BCEDiceLoss()
    good = loss(torch.where(target > 0, 8.0, -8.0), target)
    bad = loss(torch.where(target > 0, -8.0, 8.0), target)
    assert good < 0.05 < bad


def test_train_and_evaluate_smoke(fake_levir: Path, tmp_path: Path):
    out = tmp_path / "run"
    rc = train_cli.main(["--data", str(fake_levir), "--epochs", "1", "--batch-size", "4",
                         "--workers", "0", "--device", "cpu", "--out", str(out)])
    assert rc == 0
    assert (out / "best.pt").exists() and (out / "last.pt").exists()
    record = json.loads((out / "metrics.jsonl").read_text().splitlines()[0])
    assert {"val_f1", "val_iou", "val_precision", "val_recall"} <= record.keys()

    rc = select_cli.main(["--checkpoint", str(out / "best.pt"), "--data", str(fake_levir),
                          "--workers", "0", "--device", "cpu"])
    assert rc == 0
    chosen = json.loads((out / "threshold.json").read_text())
    assert chosen["split"] == "val" and 0.05 <= chosen["threshold"] <= 0.95

    rc = evaluate_cli.main(["--checkpoint", str(out / "best.pt"), "--data", str(fake_levir),
                            "--split", "val", "--workers", "0", "--device", "cpu"])
    assert rc == 0
    result = json.loads((out / "eval_val.json").read_text())
    assert result["tiles"] == 4
    assert result["threshold"] == chosen["threshold"]
    # evaluating on val at the chosen threshold reproduces the sweep's numbers exactly
    assert result["f1"] == chosen["val_at_selected"]["f1"]
    assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == 512 * 512


def test_histogram_metrics_match_direct_thresholding():
    torch.manual_seed(0)
    prob = torch.rand(3, 32, 32)
    prob[0, 0, :4] = torch.tensor([0.0, 0.3, 0.5, 1.0])  # edge values
    target = torch.rand(3, 32, 32) > 0.6
    bins = prob_bins(prob)
    pos = torch.bincount(bins[target], minlength=1000)
    neg = torch.bincount(bins[~target], minlength=1000)
    for t in (0.05, 0.3, 0.5, 0.73, 0.95):
        direct = ChangeMetrics()
        direct.update(binarize(prob, t), target)
        assert metrics_from_histograms(pos, neg, t).as_dict() == direct.as_dict()


@pytest.mark.parametrize("model", ["siamese_unet", "segformer_b0"])
def test_resume_continues_from_last_epoch(fake_levir: Path, tmp_path: Path, model: str):
    common = ["--data", str(fake_levir), "--model", model, "--batch-size", "4", "--workers", "0", "--device", "cpu"]
    full_dir, cut_dir = tmp_path / "full", tmp_path / "cut"
    assert train_cli.main([*common, "--epochs", "2", "--out", str(full_dir)]) == 0
    full = [json.loads(x) for x in (full_dir / "metrics.jsonl").read_text().splitlines()]

    # simulate a stop after epoch 1, then resume to epoch 2
    assert train_cli.main([*common, "--epochs", "2", "--out", str(cut_dir), "--stop-after", "1"]) == 0
    assert len((cut_dir / "metrics.jsonl").read_text().splitlines()) == 1
    assert train_cli.main([*common, "--epochs", "2", "--out", str(cut_dir), "--resume"]) == 0
    resumed = [json.loads(x) for x in (cut_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in resumed] == [1, 2]
    # on CPU with fixed seeds, the resumed run matches the uninterrupted one
    assert resumed[1]["train_loss"] == pytest.approx(full[1]["train_loss"], rel=1e-4)
    assert resumed[1]["val_f1"] == pytest.approx(full[1]["val_f1"], abs=1e-6)
    # the resumed run keeps logging into the same MLflow run: one val_f1 point per epoch, run finished
    client = MlflowClient()
    run_id = (cut_dir / "mlflow_run_id").read_text()
    assert sorted(m.step for m in client.get_metric_history(run_id, "val_f1")) == [1, 2]
    assert client.get_run(run_id).info.status == "FINISHED"
