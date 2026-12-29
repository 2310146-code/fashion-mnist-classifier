"""The three kinds of models compared in Phase 3: MLP, custom CNN and a pretrained ResNet18."""
import torch
from torch import nn
from torchvision import models


def build_mlp(hidden_sizes=(256, 128)):
    """Same MLP as in Phase 2: 784 -> 256 -> 128 -> 10 with ReLU."""
    layers, in_features = [nn.Flatten()], 784
    for h in hidden_sizes:
        layers += [nn.Linear(in_features, h), nn.ReLU()]
        in_features = h
    layers.append(nn.Linear(in_features, 10))
    return nn.Sequential(*layers)


def build_cnn(conv_channels=(32, 64), batchnorm=False, dropout=0.0, dense_units=128):
    """Custom CNN: [Conv 3x3 -> (BatchNorm) -> ReLU -> MaxPool 2x2] x N, then dense layers."""
    assert 1 <= len(conv_channels) <= 3, "28x28 images support at most 3 pooling steps"
    layers, in_ch = [], 1
    for out_ch in conv_channels:
        layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1))
        if batchnorm:
            layers.append(nn.BatchNorm2d(out_ch))
        layers += [nn.ReLU(), nn.MaxPool2d(2)]
        in_ch = out_ch
    features = nn.Sequential(*layers)

    features.eval()
    with torch.no_grad():                                   
        n_flat = features(torch.zeros(1, 1, 28, 28)).numel()

    head = [nn.Flatten()]
    if dropout > 0:
        head.append(nn.Dropout(dropout))
    head += [nn.Linear(n_flat, dense_units), nn.ReLU()]
    if dropout > 0:
        head.append(nn.Dropout(dropout))
    head.append(nn.Linear(dense_units, 10))
    return nn.Sequential(features, *head)


class InputAdapter(nn.Module):
    """Prepares 28x28 grayscale images (values 0-1) for a network pretrained on ImageNet:
    resize, copy the single channel to 3 channels, then apply the fixed ImageNet normalization."""

    def __init__(self, size):
        super().__init__()
        self.size = size
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = nn.functional.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        x = x.repeat(1, 3, 1, 1)
        return (x - self.mean) / self.std


def build_resnet18(pretrained=True, input_size=64, trainable=("layer4", "fc")):
    """ResNet18 with a new 10-class output layer. Only the parts named in `trainable` are trained
    (the rest stay frozen), which is the transfer-learning setup. Use trainable="all" to train everything."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.resnet18(weights=weights)
    net.fc = nn.Linear(net.fc.in_features, 10)
    if trainable != "all":
        for name, p in net.named_parameters():
            p.requires_grad = any(name.startswith(t) for t in trainable)
    return nn.Sequential(InputAdapter(input_size), net)


def build_model(m):
    kind = m["type"]
    if kind == "mlp":
        return build_mlp(m.get("hidden_sizes", [256, 128]))
    if kind == "cnn":
        return build_cnn(m.get("conv_channels", [32, 64]), m.get("batchnorm", False),
                         m.get("dropout", 0.0), m.get("dense_units", 128))
    if kind == "resnet18":
        return build_resnet18(m.get("pretrained", True), m.get("input_size", 64), m.get("trainable", ["layer4", "fc"]))
    raise ValueError(f"Unknown model type: {kind}")


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def set_train_mode(model, training):
    """Like model.train(), but BatchNorm layers of frozen (non-trainable) parts stay in eval mode,
    so their stored statistics from ImageNet are not changed."""
    model.train(training)
    if training:
        for m in model.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                if any(not p.requires_grad for p in m.parameters(recurse=False)):
                    m.eval()
