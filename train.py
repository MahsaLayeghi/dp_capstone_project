"""Train SmallCNN on the FashionMNIST subset.

Fill in train_one_epoch() and evaluate(). main() will do the rest and save
artifacts/model.pt, artifacts/history.json, and results.json.

Run:  ./run.sh
"""
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from data import make_loaders
from model import SmallCNN


def train_one_epoch(model, loader, criterion, optimizer, device):
    """One epoch of training. Return (mean_loss, accuracy).

    For each (images, labels) batch:
      1. images, labels = images.to(device), labels.to(device)
      2. optimizer.zero_grad()
      3. logits = model(images)
      4. loss = criterion(logits, labels)
      5. loss.backward()
      6. optimizer.step()
      7. accumulate loss (weighted by batch size) and count correct predictions.

    Return (running_loss/total, running_correct/total).
    """
    # TODO: implement
    raise NotImplementedError("implement train_one_epoch()")


def evaluate(model, loader, criterion, device):
    """Evaluate on a dataloader. Return (mean_loss, accuracy).

    Wrap the loop in torch.no_grad(). No backward, no step.
    """
    # TODO: implement
    raise NotImplementedError("implement evaluate()")


def main(num_epochs: int = 10, lr: float = 1e-3, batch_size: int = 64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    torch.manual_seed(0)
    # Make GPU training repeatable: the same code and seed give the same numbers on every run,
    # so the per-epoch table you write about matches what the grader reproduces.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train_loader, val_loader = make_loaders(batch_size=batch_size)
    model = SmallCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    print(f"\n{'epoch':>6} {'tr_loss':>9} {'tr_acc':>8} {'va_loss':>9} {'va_acc':>8}")
    print("-" * 48)
    for epoch in range(1, num_epochs + 1):
        model.train()
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        model.eval()
        va_loss, va_acc = evaluate(model, val_loader, criterion, device)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        print(f"{epoch:>6} {tr_loss:>9.4f} {tr_acc:>7.1%} {va_loss:>9.4f} {va_acc:>7.1%}")

    Path("artifacts").mkdir(exist_ok=True)
    torch.save(model.state_dict(), "artifacts/model.pt")
    with open("artifacts/history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open("results.json", "w") as f:
        json.dump({
            "best_val_acc": max(history["val_acc"]),
            "final_train_loss": history["train_loss"][-1],
            "final_val_loss":   history["val_loss"][-1],
            "num_epochs": len(history["train_loss"]),
        }, f, indent=2)

    best = max(history["val_acc"])
    print(f"\nBest val accuracy: {best:.1%}  (target: >= 0.85)")


if __name__ == "__main__":
    main()
