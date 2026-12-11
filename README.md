# Capstone Module 1 — Train Your Classifier

Train a small CNN on FashionMNIST from a real terminal, save a checkpoint, and produce a per-epoch training log.

## Layout

```
model.py       given — SmallCNN, do NOT modify
data.py        given — FashionMNIST subset loader, do NOT modify
train.py       YOU fill in train_one_epoch() and evaluate()
artifacts/     created at runtime — model.pt + history.json
tests/         given
```

## Quickstart

```bash
./run.sh              # trains for 10 epochs on the T4, saves artifacts
./test.sh             # pytest
nvidia-smi            # confirm T4 attached
cat results.json      # see best val accuracy
```

## What the graders look for

- `artifacts/model.pt` — the trained state_dict (used by Module 2)
- `artifacts/history.json` — per-epoch train/val loss + accuracy
- `results.json` — summary with `best_val_acc >= 0.85`

## Reflection (150–200 words)

> Replace this section with your reflection on the training curve. Consider:
> - Did training loss decrease smoothly? Any jumps?
> - Did val accuracy track train accuracy, or lag / diverge (overfitting signal)?
> - What one thing would you try next to push val accuracy higher?
