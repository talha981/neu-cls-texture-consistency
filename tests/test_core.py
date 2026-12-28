import copy

import numpy as np
import torch

from neu import config
from neu.losses import compute_loss, forward_kl, js_consistency
from neu.metrics import confusion, scores
from neu.prepare import make_split
from neu.select import pick


def test_forward_kl_matches_eq6():
    a, b = torch.randn(4, 6), torch.randn(4, 6)
    p, q = a.softmax(1), b.softmax(1)
    assert torch.isclose(forward_kl(a, b), (p * (p / q).log()).sum(1).mean())


def test_gradients_c_both_branches_c2_filtered_only():
    a, b = (torch.randn(4, 6, requires_grad=True) for _ in range(2))
    forward_kl(a, b).backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    a.grad = b.grad = None
    forward_kl(a, b, stop_gradient=True).backward()
    assert a.grad is None and b.grad.abs().sum() > 0


def test_losses():
    z, y = [torch.randn(4, 6) for _ in range(3)], torch.tensor([0, 1, 2, 3])
    b, _ = compute_loss("B", z[:2], y)
    c, parts = compute_loss("C", z[:2], y, lam=0.5)
    assert torch.isclose(c, b + 0.5 * parts["kl"])
    assert js_consistency([z[0]] * 3).abs() < 1e-6


def test_split_keeps_duplicates_together():
    images = [{"file": f"{k}_{i}", "label": str(k)} for k in range(6) for i in range(20)]
    pairs = [{"file_a": "0_0", "file_b": "0_1", "confirmed": "yes"}]
    rows = make_split(images, pairs, 1)
    where = {r["file"]: r["split"] for r in rows}
    assert where["0_0"] == where["0_1"] and len(rows) == 120
    assert sum(r["split"] == "test" for r in rows) == 18


def test_run_identity(monkeypatch):
    monkeypatch.setattr(config, "file_hash", lambda p: "fixed")
    cfg = config.load_config()
    cfg["filter"] = {"d": 5, "sigma_color": 50, "sigma_space": 2}
    base = config.run_id(config.run_spec(cfg, "C", 42, 0.5))
    later = copy.deepcopy(cfg)
    later["eval"]["gaussian_sigma"] = [0.5]
    later["runtime"]["threads"] = 2
    assert config.run_id(config.run_spec(later, "C", 42, 0.5)) == base      # no retraining
    later["train"]["lr"] = 0.01
    assert config.run_id(config.run_spec(later, "C", 42, 0.5)) != base      # new version


def test_metrics_and_tie_rule():
    y = np.array([0, 1, 2, 3, 4, 5])
    assert scores(confusion(y, y))["macro_f1"] == 1.0
    assert pick({0.1: 1.0, 0.5: 1.0, 1.0: 0.9}, [0.5, 0.1, 1.0]) == 0.5
