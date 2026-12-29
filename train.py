"""Training script for Phase 3.

    python train.py --config configs/cnn_base.json                 # one full run
    python train.py --config configs/cnn_base.json --seed 1        # same run with another seed
    python train.py --config configs/resnet18_ft.json --smoke      # quick test + time estimate 

Every run creates its own folder in runs/ with the config, the best checkpoint, the per-epoch history,
the validation metrics and predictions, and adds one row to runs/experiment_log.csv.
The test set is never used here.
"""
import argparse
import csv
import hashlib
import json
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from data import make_loaders
from models import build_model, count_params, set_train_mode

DEFAULTS = {
    "name": "run", "group": "", "experiment": "",
    "seed": 42, "split_seed": 42, "train_size": 50_000, "val_size": 10_000,
    "epochs": 20, "batch_size": 128,
    "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 0.0,
    "input": "train_stats", "train_subset": None, "val_subset": None, "patience": None,
}

LOG_COLUMNS = ["timestamp", "name", "group", "experiment", "model_type", "seed", "epochs_run", "batch_size",
               "optimizer", "lr", "config_hash", "total_params", "trainable_params", "train_seconds",
               "sec_per_epoch", "best_epoch", "best_val_loss", "val_accuracy", "macro_precision",
               "macro_recall", "macro_f1", "infer_seconds_val", "device", "torch_version", "run_dir"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path, args):
    cfg = {**DEFAULTS, **json.load(open(path))}
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
    if args.smoke:
        cfg.update(epochs=1, train_subset=2000, val_subset=1000)
        cfg["name"] += "_smoke"
    return cfg


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    training = optimizer is not None
    set_train_mode(model, training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()      
                loss.backward()            
                optimizer.step()           
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    set_train_mode(model, False)
    ys, preds = [], []
    for X, y in loader:
        preds.append(model(X.to(device)).argmax(1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(preds)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config, args)
    runs_dir = Path("runs_smoke" if args.smoke else "runs")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(cfg["seed"])

    cfg_hash = hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]
    run_id = f"{cfg['name']}__{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    json.dump({**cfg, "config_hash": cfg_hash}, open(run_dir / "config.json", "w"), indent=2)

    train_loader, val_loader, val_idx, info = make_loaders(cfg)
    model = build_model(cfg["model"]).to(device)
    total_params, trainable_params = count_params(model)
    print(f"Run: {run_id} | device: {device} | train/val images: {info['n_train']}/{info['n_val']}")
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

    loss_fn = nn.CrossEntropyLoss()
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg["optimizer"] == "sgd":
        optimizer = torch.optim.SGD(params, lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    elif cfg["optimizer"] == "adam":
        optimizer = torch.optim.Adam(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    else:
        raise ValueError("optimizer must be 'sgd' or 'adam'")

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "epoch_seconds": []}
    best_val_loss, best_epoch = float("inf"), 0
    t_train = t_val = 0.0
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        sync(device); t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, loss_fn, device, optimizer)
        sync(device); t1 = time.time()
        va_loss, va_acc = run_epoch(model, val_loader, loss_fn, device)
        sync(device); t2 = time.time()
        t_train, t_val = t1 - t0, t2 - t1
        for key, value in zip(history, [tr_loss, va_loss, tr_acc, va_acc, t2 - t0]):
            history[key].append(value)
        print(f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | val loss {va_loss:.3f} acc {va_acc:.3f} | {t2 - t0:.1f}s")

        if va_loss < best_val_loss:                          
            best_val_loss, best_epoch = va_loss, epoch
            torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": va_loss,
                        "val_acc": va_acc, "config": cfg}, run_dir / "best.pt")
        if cfg["patience"] and epoch - best_epoch >= cfg["patience"]:
            print("Early stopping.")
            break
    train_seconds = sum(history["epoch_seconds"])
    epochs_run = len(history["val_loss"])

    
    ckpt = torch.load(run_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model_state"])
    sync(device); t0 = time.time()
    y_true, y_pred = predict(model, val_loader, device)
    sync(device); infer_seconds = time.time() - t0
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    metrics = {"val_accuracy": float(accuracy_score(y_true, y_pred)), "macro_precision": float(p),
               "macro_recall": float(r), "macro_f1": float(f1), "best_epoch": best_epoch,
               "best_val_loss": float(best_val_loss), "infer_seconds_val": infer_seconds}
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    history["train_seconds_total"] = train_seconds
    json.dump(history, open(run_dir / "history.json", "w"), indent=2)
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=2)
    np.savez(run_dir / "val_predictions.npz", y_true=y_true, y_pred=y_pred, val_idx=val_idx, confusion=cm)

    row = {"timestamp": datetime.now().isoformat(timespec="seconds"), "name": cfg["name"], "group": cfg["group"],
           "experiment": cfg["experiment"], "model_type": cfg["model"]["type"], "seed": cfg["seed"],
           "epochs_run": epochs_run, "batch_size": cfg["batch_size"], "optimizer": cfg["optimizer"], "lr": cfg["lr"],
           "config_hash": cfg_hash, "total_params": total_params, "trainable_params": trainable_params,
           "train_seconds": round(train_seconds, 1), "sec_per_epoch": round(train_seconds / epochs_run, 1),
           "best_epoch": best_epoch, "best_val_loss": round(best_val_loss, 4),
           "val_accuracy": round(metrics["val_accuracy"], 4), "macro_precision": round(metrics["macro_precision"], 4),
           "macro_recall": round(metrics["macro_recall"], 4), "macro_f1": round(metrics["macro_f1"], 4),
           "infer_seconds_val": round(infer_seconds, 2), "device": str(device), "torch_version": torch.__version__,
           "run_dir": str(run_dir)}
    if not args.smoke:                                        
        log_path = runs_dir / "experiment_log.csv"
        new_file = not log_path.exists()
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
            if new_file:
                writer.writeheader()
            writer.writerow(row)

    print(f"\nDone. Best epoch {best_epoch} | val accuracy {metrics['val_accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}")
    print(f"Training time {train_seconds:.0f}s ({train_seconds / epochs_run:.1f}s per epoch) | saved in {run_dir}")
    if args.smoke:
        full_epoch = t_train * (50_000 / info["n_train"]) + t_val * (10_000 / info["n_val"])
        full_cfg = json.load(open(args.config))
        n_epochs = full_cfg.get("epochs", DEFAULTS["epochs"])
        print(f"\nTIME ESTIMATE for this config: about {full_epoch:.0f}s per full epoch, "
              f"about {full_epoch * n_epochs / 60:.0f} minutes for {n_epochs} epochs.")


if __name__ == "__main__":
    main()
