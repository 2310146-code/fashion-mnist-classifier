"""Creates the experiment configuration files in configs.

Controlled experiments ( we only  change ONE thing in each comparison):
  A) depth of the CNN:      cnn_depth1  vs  cnn_base (2 conv blocks)  vs  cnn_depth3
  B) regularization:        cnn_base  vs  cnn_bn (batch normalization)  vs  cnn_dropout (dropout 0.3)
Main comparison: mlp_base  vs  cnn_base  vs  resnet18_ft (pretrained ResNet18, transfer learning)
"""
import json
from pathlib import Path

COMMON = {"seed": 42, "split_seed": 42, "epochs": 15, "batch_size": 128,
          "optimizer": "sgd", "lr": 0.01, "momentum": 0.9, "weight_decay": 0.0}

def cnn(name, experiment, **model):
    return {"name": name, "group": "custom_cnn", "experiment": experiment, **COMMON,
            "input": "train_stats", "model": {"type": "cnn", "conv_channels": [32, 64], "batchnorm": False,
                                              "dropout": 0.0, "dense_units": 128, **model}}

configs = [
    {"name": "mlp_base", "group": "baseline", "experiment": "", **COMMON, "input": "train_stats",
     "model": {"type": "mlp", "hidden_sizes": [256, 128]}},
    cnn("cnn_base", "A_depth;B_regularization"),
    cnn("cnn_depth1", "A_depth", conv_channels=[32]),
    cnn("cnn_depth3", "A_depth", conv_channels=[32, 64, 128]),
    cnn("cnn_bn", "B_regularization", batchnorm=True),
    cnn("cnn_dropout", "B_regularization", dropout=0.3),
    {"name": "resnet18_ft", "group": "modern_cnn", "experiment": "", **COMMON, "epochs": 3,
     "input": "unit_range",
     "model": {"type": "resnet18", "pretrained": True, "input_size": 64, "trainable": ["layer4", "fc"]}},
]

Path("configs").mkdir(exist_ok=True)
for c in configs:
    json.dump(c, open(f"configs/{c['name']}.json", "w"), indent=2)
    print("wrote", f"configs/{c['name']}.json")
