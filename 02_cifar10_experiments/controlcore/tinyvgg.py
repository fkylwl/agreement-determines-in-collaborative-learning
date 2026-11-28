from __future__ import annotations

import torch
from torch import nn


def _group_norm(channels: int, requested_groups: int) -> nn.GroupNorm:
    groups = min(int(channels), int(requested_groups))
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class CifarTinyVGGGN(nn.Module):
    """Compact VGG-style CIFAR model with batch-composition-independent norms."""

    def __init__(
        self,
        *,
        num_classes: int,
        width: int = 32,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if int(width) < 8:
            raise ValueError("TinyVGG width must be at least eight")
        channels = [int(width), int(width) * 2, int(width) * 4]
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                _group_norm(out_channels, norm_groups),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                _group_norm(out_channels, norm_groups),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[-1], int(num_classes))
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.features(inputs)
        outputs = self.pool(outputs)
        return self.classifier(torch.flatten(outputs, 1))


def make_tiny_vgg(
    *,
    num_classes: int,
    width: int = 32,
    norm_groups: int = 8,
    normalization: str = "group",
) -> nn.Module:
    name = str(normalization).lower()
    if name in {"group", "groupnorm", "gn"}:
        return CifarTinyVGGGN(
            num_classes=num_classes,
            width=width,
            norm_groups=norm_groups,
        )
    if name in {"batch", "batchnorm", "bn"}:
        return CifarTinyVGGBN(
            num_classes=num_classes,
            width=width,
        )
    raise ValueError(f"Unsupported TinyVGG normalization: {normalization!r}")


class CifarTinyVGGBN(nn.Module):
    """TinyVGG with stateless BatchNorm for parameter-vector FL simulation."""

    def __init__(
        self,
        *,
        num_classes: int,
        width: int = 32,
    ) -> None:
        super().__init__()
        if int(width) < 8:
            raise ValueError("TinyVGG width must be at least eight")
        channels = [int(width), int(width) * 2, int(width) * 4]
        layers: list[nn.Module] = []
        in_channels = 3
        for out_channels in channels:
            layers.extend([
                nn.Conv2d(
                    in_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(
                    out_channels, affine=True, track_running_stats=False
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_channels, out_channels, kernel_size=3, padding=1, bias=False
                ),
                nn.BatchNorm2d(
                    out_channels, affine=True, track_running_stats=False
                ),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
            ])
            in_channels = out_channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(channels[-1], int(num_classes))
        self._initialize()

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.features(inputs)
        outputs = self.pool(outputs)
        return self.classifier(torch.flatten(outputs, 1))
