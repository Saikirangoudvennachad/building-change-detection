import pytest
import torch

from bcd.metrics import ChangeMetrics


def test_known_counts():
    pred = torch.tensor([1, 1, 1, 0, 0, 0, 0, 1])
    target = torch.tensor([1, 1, 0, 1, 0, 0, 0, 0])
    m = ChangeMetrics()
    m.update(pred, target)
    assert (m.tp, m.fp, m.fn, m.tn) == (2, 2, 1, 3)
    assert m.precision == pytest.approx(2 / 4)
    assert m.recall == pytest.approx(2 / 3)
    assert m.f1 == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    assert m.iou == pytest.approx(2 / 5)
    assert m.overall_accuracy == pytest.approx(5 / 8)


def test_f1_equals_harmonic_mean_and_iou_relation():
    torch.manual_seed(0)
    pred = torch.rand(4, 32, 32) > 0.6
    target = torch.rand(4, 32, 32) > 0.7
    m = ChangeMetrics()
    m.update(pred, target)
    hm = 2 * m.precision * m.recall / (m.precision + m.recall)
    assert m.f1 == pytest.approx(hm)
    assert m.iou == pytest.approx(m.f1 / (2 - m.f1))


def test_accumulates_over_batches_like_one_big_batch():
    torch.manual_seed(1)
    pred = torch.rand(6, 16, 16) > 0.5
    target = torch.rand(6, 16, 16) > 0.5
    whole, parts = ChangeMetrics(), ChangeMetrics()
    whole.update(pred, target)
    for i in range(0, 6, 2):
        parts.update(pred[i:i + 2], target[i:i + 2])
    assert whole.as_dict() == parts.as_dict()


def test_perfect_and_empty():
    t = torch.tensor([0, 1, 1, 0])
    m = ChangeMetrics()
    m.update(t, t)
    assert m.f1 == m.iou == m.precision == m.recall == 1.0
    empty = ChangeMetrics()
    empty.update(torch.zeros(5), torch.zeros(5))
    assert empty.f1 == 0.0 and empty.iou == 0.0  # no change pixels anywhere: defined as 0, no div-by-zero
