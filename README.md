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


My training loss decreased every epoch, from 0.7580 in epoch 1 to 0.1669 in epoch 10. The biggest drop came between epochs 1 and 2, when it fell to 0.4429. After that, the decreases were smaller, with no upward jumps.

Training and validation accuracy improved together at first. By epoch 2, validation accuracy had reached 86.1%, already above the 85% target. Later, training accuracy continued to improve overall while validation accuracy fluctuated. The clearest example was from epoch 9 to epoch 10. Training accuracy rose from 92.9% to 94.0%, while validation accuracy slipped from its peak of 88.3% to 87.9%. The final gap of 6.1 percentage points suggests some overfitting.

For my next experiment, I would randomly shift the training images by one or two pixels. This would let the model see the same clothing item in slightly different positions and could help it recognize patterns across more images. I would keep the validation images and training settings the same, then compare the best validation accuracy with this run’s 88.3%.
