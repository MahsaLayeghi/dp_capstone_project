"""Grading tests for Capstone Module 1."""
import json
import os
import subprocess
import sys

import torch

from model import SmallCNN


def test_train_script_runs():
    result = subprocess.run(
        [sys.executable, "train.py"],
        capture_output=True, text=True, timeout=280,
    )
    assert result.returncode == 0, f"train.py failed:\n{result.stderr[-1500:]}"


def test_artifacts_exist():
    assert os.path.exists("artifacts/model.pt"),   "artifacts/model.pt missing"
    assert os.path.exists("artifacts/history.json"), "artifacts/history.json missing"
    assert os.path.exists("results.json"),         "results.json missing"


def test_history_shape():
    with open("artifacts/history.json") as f:
        h = json.load(f)
    for k in ("train_loss", "train_acc", "val_loss", "val_acc"):
        assert k in h and isinstance(h[k], list) and len(h[k]) >= 5, f"history[{k!r}] too short"


def test_train_loss_decreases():
    with open("artifacts/history.json") as f:
        h = json.load(f)
    tl = h["train_loss"]
    assert tl[0] > tl[-1], f"train loss did not decrease: {tl[0]:.3f} -> {tl[-1]:.3f}"


def test_best_val_accuracy_bar():
    with open("results.json") as f:
        r = json.load(f)
    assert r["best_val_acc"] >= 0.85, (
        f"best val accuracy = {r['best_val_acc']:.3f} — target is 0.85 (a correct loop reaches about 0.88). "
        "Something is wrong with training. Confirm your zero_grad/backward/step order."
    )


def test_checkpoint_loads_and_predicts_shape():
    model = SmallCNN()
    model.load_state_dict(torch.load("artifacts/model.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(4, 1, 28, 28))
    assert out.shape == (4, 10), f"expected (4, 10), got {out.shape}"
