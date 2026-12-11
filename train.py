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

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()             # Clear gradients from the previous batch
        logits = model(images)            # Get 10 class scores per image
        loss = criterion(logits, labels)  # Compare scores with the correct labels
        loss.backward()                   # Compute gradients for the model's parameters
        optimizer.step()                  # Update the parameters using those gradients

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        predictions = logits.argmax(dim=1)
        running_correct += (predictions == labels).sum().item()
        total += batch_size

    return running_loss / total, running_correct / total


def evaluate(model, loader, criterion, device):
    running_loss = 0.0
    running_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = labels.size(0)
            running_loss += loss.item() * batch_size
            predictions = logits.argmax(dim=1)
            running_correct += (predictions == labels).sum().item()
            total += batch_size

    return running_loss / total, running_correct / total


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
