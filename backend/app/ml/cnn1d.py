"""PyTorch 1D-CNN architecture and helpers for raw IQ window classification."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class AMC1DCNN(nn.Module):
    """Compact 1D Convolutional Network for 128-sample complex baseband IQ windows."""

    def __init__(self, num_classes: int = 11) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(2, 64, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(4),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(128 * 4, 128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def iq_windows_to_tensor_array(iq_windows: np.ndarray) -> np.ndarray:
    """Convert complex IQ windows (N, 128) into DC-centered, unit-power (N, 2, 128) float32."""
    arr = np.asarray(iq_windows, dtype=np.complex64)
    if arr.ndim == 1:
        arr = arr[None, :]
    arr = arr - np.mean(arr, axis=1, keepdims=True)
    rms = np.sqrt(np.mean(np.abs(arr) ** 2, axis=1, keepdims=True) + 1e-12)
    arr = arr / rms
    out = np.stack([arr.real, arr.imag], axis=1).astype(np.float32)
    return out
