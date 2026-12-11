from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bcd import evaluate as evaluate_cli
from bcd import select_threshold as select_cli
from bcd import train as train_cli
from bcd.engine import BCEDiceLoss, binarize, metrics_from_histograms, prob_bins
from bcd.metrics import ChangeMetrics
from bcd.models import build_model


def test_siamese_unet_output_shape():
    model = build_model("siamese_unet")
    a = torch.randn(2, 3, 256, 256)
    out = model(a, a.clone())
    assert out.shape == (2, 256, 256)


def test_identical_inputs_give_identical_outputs_regardless_of_order():
    model = build_model("siamese_unet").eval()
    a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        # |fa - fb| is symmetric, so swapping before/after must not change the output
        assert torch.allclose(model(a, b), model(b, a), atol=1e-5)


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


def test_resume_continues_from_last_epoch(fake_levir: Path, tmp_path: Path):
    out = tmp_path / "run"
    common = ["--data", str(fake_levir), "--batch-size", "4", "--workers", "0", "--device", "cpu", "--out", str(out)]
    assert train_cli.main([*common, "--epochs", "2"]) == 0
    full = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]

    # simulate a stop after epoch 1, then resume to epoch 2
    out3 = tmp_path / "run3"
    common3 = [*common[:-1], str(out3)]
    assert train_cli.main([*common3, "--epochs", "2", "--stop-after", "1"]) == 0
    assert len((out3 / "metrics.jsonl").read_text().splitlines()) == 1
    assert train_cli.main([*common3, "--epochs", "2", "--resume"]) == 0
    resumed = [json.loads(x) for x in (out3 / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in resumed] == [1, 2]
    # on CPU with fixed seeds, the resumed run matches the uninterrupted one
    assert resumed[1]["train_loss"] == pytest.approx(full[1]["train_loss"], rel=1e-4)
