"""Data loading for Phase 3.

 We use exactly the same split as Phase 1 and Phase 2 (50,000 train / 10,000 validation, seed 42).
 and the official test set is never loaded here, so that it cannot leak into training or model selection.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


def load_split(split_seed=42, train_size=50_000, val_size=10_000, root="data"):
    raw = datasets.FashionMNIST(root=root, train=True, download=True, transform=transforms.ToTensor())
    gen = torch.Generator().manual_seed(split_seed)
    train_part, val_part = random_split(raw, [train_size, val_size], generator=gen)
    train_idx, val_idx = list(train_part.indices), list(val_part.indices)

    
    assert set(train_idx).isdisjoint(set(val_idx)), "train and validation overlap!"

    
    saved = Path("outputs/split_indices.npz")
    if saved.exists():
        s = np.load(saved)
        assert np.array_equal(s["train"], np.array(train_idx)) and np.array_equal(s["val"], np.array(val_idx)), \
            "The split differs from the one saved in Phase 2"
    return raw.data, raw.targets, train_idx, val_idx


def make_loaders(cfg):
    """Return the data loaders and some information about the preprocessing.

    cfg["input"]:
      "train_stats" -> pixels scaled to 0-1, then normalized with the mean/std of the TRAINING images only
      "unit_range"  -> pixels scaled to 0-1 only (used by the pretrained model, which normalizes inside itself)
    """
    data, targets, train_idx, val_idx = load_split(cfg["split_seed"], cfg["train_size"], cfg["val_size"])
    x_all = data.float().div(255.0).unsqueeze(1)          

    info = {"input": cfg["input"]}
    if cfg["input"] == "train_stats":
        mean = x_all[train_idx].mean().item()              
        std = x_all[train_idx].std().item()
        x_all = (x_all - mean) / std
        info.update(mean=mean, std=std)

    
    if cfg.get("train_subset"):
        train_idx = train_idx[: cfg["train_subset"]]
    if cfg.get("val_subset"):
        val_idx = val_idx[: cfg["val_subset"]]

    train_ds = TensorDataset(x_all[train_idx], targets[train_idx])
    val_ds = TensorDataset(x_all[val_idx], targets[val_idx])

    g = torch.Generator().manual_seed(cfg["seed"])        
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"])
    info.update(n_train=len(train_ds), n_val=len(val_ds))
    return train_loader, val_loader, np.array(val_idx), info
