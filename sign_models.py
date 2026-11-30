"""SignBridge's fixed-window PyTorch classifiers and portable checkpoint loading."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn


FRAMES = 30
FEATURES = 197
CLASSES = 40


@dataclass(frozen=True)
class ModelConfig:
    cell: str
    hidden_size: int
    layers: int
    frames: int = FRAMES
    input_size: int = FEATURES
    classes: int = CLASSES
    recurrent_dropout: float = 0.15
    head_dropout: float = 0.25
    pooling: str = "mean_max"


ARCHITECTURES = {
    "lstm64": ModelConfig("lstm", hidden_size=64, layers=1, recurrent_dropout=0.0),
    "lstm128": ModelConfig("lstm", hidden_size=128, layers=2),
    "gru128": ModelConfig("gru", hidden_size=128, layers=2),
}


class SignClassifier(nn.Module):
    """Pool recurrent features across the signing window before classifying."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.cell not in ("lstm", "gru") or config.pooling != "mean_max":
            raise ValueError("Unsupported recurrent cell or pooling.")
        self.config = config
        recurrent = nn.LSTM if config.cell == "lstm" else nn.GRU
        self.recurrent = recurrent(
            config.input_size,
            config.hidden_size,
            num_layers=config.layers,
            batch_first=True,
            dropout=config.recurrent_dropout,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(config.hidden_size * 2),
            nn.Dropout(config.head_dropout),
            nn.Linear(config.hidden_size * 2, config.classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        expected = (self.config.frames, self.config.input_size)
        if features.ndim != 3 or features.shape[1:] != expected:
            raise ValueError(f"Expected (batch, {expected[0]}, {expected[1]}) features.")
        sequence, _ = self.recurrent(features)
        pooled = torch.cat((sequence.mean(dim=1), sequence.amax(dim=1)), dim=-1)
        return self.head(pooled)


def make_checkpoint(model: SignClassifier, **metadata) -> dict:
    return {
        "format_version": 1,
        "architecture": asdict(model.config),
        "model_state": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        **metadata,
    }


def load_checkpoint(
    path: Path, device: str | torch.device = "cpu"
) -> tuple[SignClassifier, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported SignBridge checkpoint format.")
    model = SignClassifier(ModelConfig(**checkpoint["architecture"]))
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint
