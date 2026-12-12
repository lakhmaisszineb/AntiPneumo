"""Validated, data-only CNN architecture definitions."""
from __future__ import annotations

from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator
from torch import nn


class ConvBlockConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filters: int = Field(ge=1, le=512)
    kernel_size: int = Field(default=3, ge=1, le=11)
    stride: int = Field(default=1, ge=1, le=4)
    padding: int = Field(default=1, ge=0, le=5)
    activation: Literal["relu", "gelu", "leaky_relu", "elu", "silu"] = "relu"
    pooling: Literal["none", "max", "average"] = "max"
    batch_norm: bool = True
    dropout: float = Field(default=0.0, ge=0, le=0.8)


class ArchitectureConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(default="default", min_length=1, max_length=80)
    image_size: int = Field(default=128, ge=32, le=512)
    input_channels: Literal[1] = 1
    classes: list[str] = Field(default_factory=lambda: ["NORMAL", "PNEUMONIA"], min_length=2, max_length=2)
    conv_blocks: list[ConvBlockConfig] = Field(min_length=1, max_length=12)
    dense_layers: list[int] = Field(default_factory=lambda: [128], max_length=8)
    dense_dropout: float = Field(default=0.35, ge=0, le=0.8)

    @model_validator(mode="after")
    def validate_shapes(self):
        size = self.image_size
        channels = self.input_channels
        parameters = 0
        for index, block in enumerate(self.conv_blocks, 1):
            size = (size + 2 * block.padding - block.kernel_size) // block.stride + 1
            if size < 1:
                raise ValueError(f"Convolution block {index} produces an invalid spatial size")
            parameters += block.filters * (channels * block.kernel_size * block.kernel_size + 1)
            if block.batch_norm:
                parameters += 2 * block.filters
            if block.pooling != "none":
                size //= 2
                if size < 1:
                    raise ValueError(f"Pooling in block {index} produces an invalid spatial size")
            channels = block.filters
        if any(units < 1 or units > 4096 for units in self.dense_layers):
            raise ValueError("Dense layer sizes must be between 1 and 4096")
        dense_in = channels * size * size
        for units in self.dense_layers:
            parameters += dense_in * units + units
            dense_in = units
        parameters += dense_in * len(self.classes) + len(self.classes)
        if parameters > 20_000_000:
            raise ValueError("Architecture exceeds the 20-million-parameter safety limit")
        if self.classes != ["NORMAL", "PNEUMONIA"]:
            raise ValueError("This dataset and current inference API support NORMAL and PNEUMONIA in that order")
        return self


DEFAULT_ARCHITECTURE = ArchitectureConfig(
    name="AntiPneumo CNN (default)", image_size=128,
    conv_blocks=[
        ConvBlockConfig(filters=16, kernel_size=3, padding=1, pooling="max", batch_norm=True),
        ConvBlockConfig(filters=32, kernel_size=3, padding=1, pooling="max", batch_norm=True),
        ConvBlockConfig(filters=64, kernel_size=3, padding=1, pooling="max", batch_norm=True),
    ], dense_layers=[128], dense_dropout=0.35,
)


def _activation(name: str) -> nn.Module:
    return {"relu": nn.ReLU, "gelu": nn.GELU, "leaky_relu": nn.LeakyReLU,
            "elu": nn.ELU, "silu": nn.SiLU}[name]()


class ConfiguredCNN(nn.Module):
    def __init__(self, config: ArchitectureConfig):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels, size = config.input_channels, config.image_size
        for block in config.conv_blocks:
            layers.append(nn.Conv2d(in_channels, block.filters, block.kernel_size,
                                    stride=block.stride, padding=block.padding))
            size = (size + 2 * block.padding - block.kernel_size) // block.stride + 1
            if block.batch_norm:
                layers.append(nn.BatchNorm2d(block.filters))
            layers.append(_activation(block.activation))
            if block.dropout:
                layers.append(nn.Dropout2d(block.dropout))
            if block.pooling == "max":
                layers.append(nn.MaxPool2d(2))
                size //= 2
            elif block.pooling == "average":
                layers.append(nn.AvgPool2d(2))
                size //= 2
            in_channels = block.filters
        layers.append(nn.Flatten())
        dense_in = in_channels * size * size
        for units in config.dense_layers:
            layers.extend([nn.Linear(dense_in, units), nn.ReLU()])
            if config.dense_dropout:
                layers.append(nn.Dropout(config.dense_dropout))
            dense_in = units
        layers.append(nn.Linear(dense_in, len(config.classes)))
        self.network = nn.Sequential(*layers)
        self.config = config

    def forward(self, x):
        return self.network(x)


def build_model(config: ArchitectureConfig | dict | None = None) -> nn.Module:
    from .model import PneumoniaCNN
    config = config if isinstance(config, ArchitectureConfig) else ArchitectureConfig.model_validate(config or DEFAULT_ARCHITECTURE.model_dump())
    if config.model_dump() == DEFAULT_ARCHITECTURE.model_dump():
        return PneumoniaCNN(num_classes=len(config.classes))
    return ConfiguredCNN(config)


def architecture_summary(config: ArchitectureConfig) -> dict:
    model = build_model(config)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    layers = []
    size, channels = config.image_size, config.input_channels
    for block in config.conv_blocks:
        size = (size + 2 * block.padding - block.kernel_size) // block.stride + 1
        if block.pooling != "none":
            size //= 2
        layers.append({"type": "conv", **block.model_dump(), "output_shape": [block.filters, size, size]})
        channels = block.filters
    layers.extend({"type": "dense", "units": units} for units in config.dense_layers)
    layers.append({"type": "output", "classes": config.classes})
    return {"architecture": config.model_dump(), "layers": layers, "parameters": parameters,
            "trainable_parameters": trainable, "estimated_size_bytes": parameters * 4}
