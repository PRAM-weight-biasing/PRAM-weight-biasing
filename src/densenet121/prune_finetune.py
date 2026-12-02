# -*- coding: utf-8 -*-
"""Stage 1 (DRR): layer-wise L1 pruning + fine-tuning of DenseNet-121 on CIFAR-10.

Port of the procedure that produced the ResNet-18 DRR models:
  - pruning     : tests/network.py  PruneModel.apply_local_pruning
  - fine-tuning : tests/network.py  TrainModel.cifar_resnet
  - driver      : tests/retrain_model_resnet.py
No existing file is modified; only `module.myModule` is imported.

Run from src/ (dataset/ and the `module` package are resolved from there):

    python -m densenet121.prune_finetune                      # full sweep: 4 pruning ratios x 3 lrs
    python -m densenet121.prune_finetune --p 0.6 --lr 1e-4    # one run

A finished run is skipped when the script is started again (done.json marks it).
"""

import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

HERE = os.path.dirname(os.path.abspath(__file__))
SRC_DIR = os.path.dirname(HERE)
REPO_DIR = os.path.dirname(SRC_DIR)
for path in (SRC_DIR, REPO_DIR):
    if path not in sys.path:
        sys.path.append(path)

import module.myModule as myModule  # noqa: E402
from model.PyTorch_CIFAR10.cifar10_models.densenet import densenet121  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_TAG = "Densenet121"


# ----------------------------------------------------------------------------
# pruning  (tests/network.py : PruneModel.apply_local_pruning)
# ----------------------------------------------------------------------------
def local_prune(model: nn.Module, amount: float) -> nn.Module:
    """L1 unstructured pruning of every Conv2d / Linear layer, each by `amount`."""
    for _, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            prune.l1_unstructured(module, "weight", amount=amount)
            prune.remove(module, "weight")  # make the zeros permanent (no mask is kept)
    return model


def zero_fraction(state_dict: dict) -> float:
    """Fraction of exactly-zero entries over all Conv2d / Linear weights."""
    weights = [v for k, v in state_dict.items() if k.endswith("weight") and v.dim() in (2, 4)]
    zeros = sum((w == 0).sum().item() for w in weights)
    return zeros / sum(w.numel() for w in weights)


# ----------------------------------------------------------------------------
# fine-tuning  (tests/network.py : TrainModel.cifar_resnet)
# ----------------------------------------------------------------------------
def freeze_batchnorm(module: nn.Module) -> None:
    if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
        module.eval()  # prevent BN stat updates
        module.weight.requires_grad = False
        module.bias.requires_grad = False


def eval_cifar10(model: nn.Module, test_loader):
    model.eval()
    total, correct, test_loss = 0, 0, 0
    with torch.no_grad():
        for data in test_loader:
            images, targets = data[0].to(DEVICE), data[1].to(DEVICE)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()
            test_loss += nn.CrossEntropyLoss()(outputs, targets)
        test_accuracy = 100 * (correct / total)
        test_loss /= len(test_loader)
    return test_loss, test_accuracy


def plot_history(history: list, folder: str) -> None:
    epochs = np.arange(len(history))
    plt.figure(figsize=(12, 4))
    for i, (key, label) in enumerate(
        [("train_loss", "Train Loss"), ("test_loss", "Test Loss"), ("test_acc", "Accuracy")]
    ):
        plt.subplot(1, 3, i + 1)
        plt.plot(epochs, [row[key] for row in history])
        plt.xlabel("Epoch")
        plt.ylabel(label)
    plt.tight_layout()
    plt.savefig(os.path.join(folder, "ChartPerEpoch.png"))
    plt.close()


def fine_tune(pruned_state: dict, learning_rate: float, num_epochs: int, folder: str) -> dict:
    os.makedirs(folder, exist_ok=True)
    start = time.time()

    # accuracy right after pruning (not part of the original procedure; recorded for reference).
    # Done before fix_seed() with its own loaders so the training RNG stream is untouched.
    model = densenet121(pretrained=False)
    model.load_state_dict(pruned_state)
    model.to(DEVICE)
    _, ref_testloader = myModule.set_dataloader(data_type="cifar10")
    _, pruned_acc = eval_cifar10(model, ref_testloader)
    del ref_testloader

    # ---- from here on: same order of operations as retrain_model_resnet.py + cifar_resnet ----
    myModule.fix_seed()
    model = densenet121(pretrained=False)
    model.load_state_dict(pruned_state)
    model.to(DEVICE)

    for _, param in model.named_parameters():
        param.requires_grad = True  # train all Conv & FC layers

    loss_fn = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5)

    trainloader, testloader = myModule.set_dataloader(data_type="cifar10")

    best_loss, best_acc, best_epoch, best_lr = float("inf"), 0, 0, 0
    history = []

    model.train()
    model.apply(freeze_batchnorm)  # fix batchnorm layers (gamma/beta and running stats)

    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(num_epochs):
        epoch_start = time.time()
        total_train_loss = 0

        for inputs, targets in trainloader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            loss = loss_fn(outputs, targets)
            total_train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        total_train_loss /= len(trainloader)

        # As in the original, the model is left in eval mode after the first test pass.
        # BN is frozen and DenseNet-121 has drop_rate=0, so this does not change training.
        test_loss, test_acc = eval_cifar10(model, testloader)
        test_loss = test_loss.item()

        # If accuracy is too low, don't update scheduler
        if test_acc > 10:
            scheduler.step(test_loss)

        if test_acc > best_acc:
            best_acc, best_loss = test_acc, test_loss
            best_epoch, best_lr = epoch + 1, optimizer.param_groups[0]["lr"]
            torch.save(model.state_dict(), os.path.join(folder, "best_model_param.pth"))

        history.append({
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": total_train_loss,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "epoch_sec": time.time() - epoch_start,
        })
        with open(os.path.join(folder, "history.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)

        print(
            f"  Epoch {epoch + 1}/{num_epochs}  lr {optimizer.param_groups[0]['lr']:.1e}  "
            f"train {total_train_loss:.4f}  test {test_loss:.4f}  acc {test_acc:.2f}%  "
            f"({history[-1]['epoch_sec']:.0f}s)",
            flush=True,
        )

    plot_history(history, folder)

    best_state = torch.load(os.path.join(folder, "best_model_param.pth"), map_location="cpu")
    summary = {
        "model": MODEL_TAG,
        "FT_lr": learning_rate,
        "FT_epoch": num_epochs,
        "acc_after_pruning": pruned_acc,
        "best_acc": best_acc,
        "best_test_loss": best_loss,
        "best_epoch": best_epoch,
        "lr_at_best": best_lr,
        "zero_fraction_after_FT": zero_fraction(best_state),
        "peak_gpu_mem_MiB": torch.cuda.max_memory_allocated() / 2**20 if DEVICE.type == "cuda" else None,
        "elapsed_sec": time.time() - start,
    }
    print(
        f"  -> best acc {best_acc:.2f}% (epoch {best_epoch}), after pruning {pruned_acc:.2f}%, "
        f"elapsed {summary['elapsed_sec'] / 60:.1f} min\n",
        flush=True,
    )
    return summary


# ----------------------------------------------------------------------------
# driver  (tests/prune_weights_resnet.py + tests/retrain_model_resnet.py)
# ----------------------------------------------------------------------------
def get_pruned_state(amount: float, out_dir: str) -> dict:
    folder = os.path.join(out_dir, f"{MODEL_TAG}_p{amount}")
    path = os.path.join(folder, "local_pruned_model_param.pth")
    if os.path.exists(path):
        return torch.load(path, map_location="cpu")

    os.makedirs(folder, exist_ok=True)
    model = local_prune(densenet121(pretrained=True), amount)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    torch.save(state, path)
    print(f"[prune] p={amount}: zero fraction {100 * zero_fraction(state):.2f}%  -> {path}", flush=True)
    return state


def write_summary(out_dir: str) -> None:
    rows = []
    for p_folder in sorted(os.listdir(out_dir)):
        p_path = os.path.join(out_dir, p_folder)
        if not os.path.isdir(p_path):
            continue
        for ft_folder in sorted(os.listdir(p_path)):
            done = os.path.join(p_path, ft_folder, "done.json")
            if os.path.exists(done):
                with open(done) as f:
                    rows.append(json.load(f))
    if rows:
        with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--p", type=float, nargs="+", default=[0.2, 0.4, 0.6, 0.8], help="pruning ratios")
    parser.add_argument("--lr", type=float, nargs="+", default=[1e-4, 5e-5, 1e-5], help="fine-tuning learning rates")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--out", type=str, default=os.path.join(HERE, "checkpoints"))
    args = parser.parse_args()

    myModule.start_timer()
    myModule.fix_seed()
    print(f"device: {DEVICE} | pruning: {args.p} | lr: {args.lr} | epochs: {args.epochs} | out: {args.out}", flush=True)

    # lr-major order: the ResNet-18 optimum (1e-4) finishes first for every pruning ratio
    for lr in args.lr:
        for amount in args.p:
            folder = os.path.join(args.out, f"{MODEL_TAG}_p{amount}", f"FT_{lr}_{args.epochs}")
            done_path = os.path.join(folder, "done.json")
            if os.path.exists(done_path):
                print(f"[skip] {folder} (already done)", flush=True)
                continue

            print(f"[run ] {folder}", flush=True)
            pruned_state = get_pruned_state(amount, args.out)
            summary = fine_tune(pruned_state, lr, args.epochs, folder)
            summary = {"pruning": amount, **summary}
            with open(done_path, "w") as f:
                json.dump(summary, f, indent=2)
            write_summary(args.out)
            myModule.clear_memory()

    myModule.end_timer()


if __name__ == "__main__":
    main()
