from __future__ import annotations

import torch
from torch import nn


def _group_norm(channels: int, requested_groups: int) -> nn.GroupNorm:
    groups = min(channels, requested_groups)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, channels)


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        stride: int,
        norm_groups: int,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm1 = _group_norm(out_channels, norm_groups)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            bias=False,
        )
        self.norm2 = _group_norm(out_channels, norm_groups)
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                _group_norm(out_channels, norm_groups),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.relu(self.norm1(self.conv1(inputs)))
        outputs = self.norm2(self.conv2(outputs))
        return self.relu(outputs + self.shortcut(inputs))


class CifarResNetGN(nn.Module):
    """CIFAR ResNet with a configurable number of blocks per stage."""

    def __init__(
        self,
        *,
        num_classes: int,
        blocks_per_stage: int,
        width: int = 16,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        if int(blocks_per_stage) < 1:
            raise ValueError("blocks_per_stage must be positive")
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, kernel_size=3, padding=1, bias=False),
            _group_norm(width, norm_groups),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(
            width, width, blocks=blocks_per_stage, stride=1, norm_groups=norm_groups
        )
        self.stage2 = self._make_stage(
            width, width * 2, blocks=blocks_per_stage, stride=2, norm_groups=norm_groups
        )
        self.stage3 = self._make_stage(
            width * 2,
            width * 4,
            blocks=blocks_per_stage,
            stride=2,
            norm_groups=norm_groups,
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(width * 4, num_classes)
        self._initialize()

    @staticmethod
    def _make_stage(
        in_channels: int,
        out_channels: int,
        *,
        blocks: int,
        stride: int,
        norm_groups: int,
    ) -> nn.Sequential:
        layers = [
            BasicBlock(
                in_channels,
                out_channels,
                stride=stride,
                norm_groups=norm_groups,
            )
        ]
        for _ in range(1, blocks):
            layers.append(
                BasicBlock(
                    out_channels,
                    out_channels,
                    stride=1,
                    norm_groups=norm_groups,
                )
            )
        return nn.Sequential(*layers)

    def _initialize(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs = self.stem(inputs)
        outputs = self.stage1(outputs)
        outputs = self.stage2(outputs)
        outputs = self.stage3(outputs)
        outputs = self.pool(outputs)
        return self.classifier(torch.flatten(outputs, 1))


class CifarResNet8GN(CifarResNetGN):
    """Standard-width CIFAR ResNet-8 with GroupNorm."""

    def __init__(
        self,
        *,
        num_classes: int,
        width: int = 16,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            blocks_per_stage=1,
            width=width,
            norm_groups=norm_groups,
        )


class CifarResNet20GN(CifarResNetGN):
    """Standard-width CIFAR ResNet-20 with GroupNorm."""

    def __init__(
        self,
        *,
        num_classes: int,
        width: int = 16,
        norm_groups: int = 8,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            blocks_per_stage=3,
            width=width,
            norm_groups=norm_groups,
        )


def make_cifar_model(
    *,
    model: str,
    num_classes: int,
    width: int = 16,
    norm_groups: int = 8,
) -> nn.Module:
    name = str(model).lower()
    if name in {"resnet8", "resnet8_gn", "cifar_resnet8"}:
        return CifarResNet8GN(
            num_classes=num_classes,
            width=width,
            norm_groups=norm_groups,
        )
    if name in {"resnet20", "resnet20_gn", "cifar_resnet20"}:
        return CifarResNet20GN(
            num_classes=num_classes,
            width=width,
            norm_groups=norm_groups,
        )
    raise ValueError(f"Unsupported CIFAR model: {model!r}")
