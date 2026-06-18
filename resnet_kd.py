"""3D ResNet backbone used by the heterogeneous FedSKD clients.

The forward pass returns both logits and intermediate feature maps. The feature
maps are consumed by the KD losses in ``train_kd.py``.
"""

from __future__ import annotations

from functools import partial
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_inplanes(channel: int = 64) -> list[int]:
    return [channel, channel * 2, channel * 4, channel * 8]


def conv3x3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv3d:
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def conv1x1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv3d:
    return nn.Conv3d(
        in_planes,
        out_planes,
        kernel_size=1,
        stride=stride,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, downsample=None) -> None:
        super().__init__()
        self.conv1 = conv3x3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm3d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3x3(planes, planes)
        self.bn2 = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        return self.relu(out)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes: int, planes: int, stride: int = 1, downsample=None) -> None:
        super().__init__()
        self.conv1 = conv1x1x1(in_planes, planes)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = conv3x3x3(planes, planes, stride)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = conv1x1x1(planes, planes * self.expansion)
        self.bn3 = nn.BatchNorm3d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        return self.relu(out)


class ResNet(nn.Module):
    def __init__(
        self,
        block: type[nn.Module],
        layers: Sequence[int],
        block_inplanes: Sequence[int],
        n_input_channels: int = 3,
        conv1_t_size: int = 3,
        conv1_t_stride: int = 1,
        no_max_pool: bool = False,
        shortcut_type: str = "B",
        widen_factor: float = 1.0,
        n_classes: int = 400,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()

        block_inplanes = [int(x * widen_factor) for x in block_inplanes]
        self.in_planes = block_inplanes[0]
        self.no_max_pool = no_max_pool

        self.conv1 = nn.Conv3d(
            n_input_channels,
            self.in_planes,
            kernel_size=(conv1_t_size, conv1_t_size, conv1_t_size),
            stride=(conv1_t_stride, conv1_t_stride, conv1_t_stride),
            padding=(conv1_t_size // 2, conv1_t_size // 2, conv1_t_size // 2),
            bias=False,
        )
        self.bn1 = nn.BatchNorm3d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, block_inplanes[0], layers[0], shortcut_type)
        self.layer2 = self._make_layer(block, block_inplanes[1], layers[1], shortcut_type, stride=2)
        self.layer3 = self._make_layer(block, block_inplanes[2], layers[2], shortcut_type, stride=2)
        self.layer4 = self._make_layer(block, block_inplanes[3], layers[3], shortcut_type, stride=2)

        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(block_inplanes[3] * block.expansion, n_classes)

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm3d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _downsample_basic_block(self, x: torch.Tensor, planes: int, stride: int) -> torch.Tensor:
        out = F.avg_pool3d(x, kernel_size=1, stride=stride)
        zero_pads = out.new_zeros(
            out.size(0),
            planes - out.size(1),
            out.size(2),
            out.size(3),
            out.size(4),
        )
        return torch.cat([out, zero_pads], dim=1)

    def _make_layer(
        self,
        block: type[nn.Module],
        planes: int,
        blocks: int,
        shortcut_type: str,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            if shortcut_type == "A":
                downsample = partial(
                    self._downsample_basic_block,
                    planes=planes * block.expansion,
                    stride=stride,
                )
            else:
                downsample = nn.Sequential(
                    conv1x1x1(self.in_planes, planes * block.expansion, stride),
                    nn.BatchNorm3d(planes * block.expansion),
                )

        layers = [block(self.in_planes, planes, stride=stride, downsample=downsample)]
        self.in_planes = planes * block.expansion
        layers.extend(block(self.in_planes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return logits and feature maps from ResNet stages 1-4 plus pooled vector."""
        feature_maps: list[torch.Tensor] = []

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        if not self.no_max_pool:
            x = self.maxpool(x)

        x = self.layer1(x)
        feature_maps.append(x)
        x = self.layer2(x)
        feature_maps.append(x)
        x = self.layer3(x)
        feature_maps.append(x)
        x = self.layer4(x)
        feature_maps.append(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        feature_maps.append(x)

        logits = self.fc(self.dropout(x))
        return logits, feature_maps


def generate_model(model_depth: int, channel: int = 64, **kwargs) -> ResNet:
    """Create a 3D ResNet with a configurable base channel width."""
    layer_cfg = {
        10: (BasicBlock, [1, 1, 1, 1]),
        18: (BasicBlock, [2, 2, 2, 2]),
        34: (BasicBlock, [3, 4, 6, 3]),
        50: (Bottleneck, [3, 4, 6, 3]),
        101: (Bottleneck, [3, 4, 23, 3]),
        152: (Bottleneck, [3, 8, 36, 3]),
        200: (Bottleneck, [3, 24, 36, 3]),
    }
    if model_depth not in layer_cfg:
        raise ValueError(f"Unsupported model_depth={model_depth}. Choose from {sorted(layer_cfg)}.")

    block, layers = layer_cfg[model_depth]
    return ResNet(block, layers, get_inplanes(channel), **kwargs)


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = generate_model(
        model_depth=10,
        channel=64,
        n_input_channels=4,
        n_classes=1,
        conv1_t_size=5,
        no_max_pool=True,
    ).to(device)
    dummy_input = torch.rand(1, 4, 48, 48, 48, device=device)
    logits, feature_maps = model(dummy_input)
    print("logits:", tuple(logits.shape))
    print("feature maps:", [tuple(fm.shape) for fm in feature_maps])
