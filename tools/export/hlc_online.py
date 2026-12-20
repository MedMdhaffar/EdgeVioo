"""Standalone causal HLC network with explicit projected history."""

import torch
from torch import nn
from torch.nn import functional as F


class HLCOnline(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1d1 = nn.Conv1d(1152, 512, 1)
        self.conv1d2 = nn.Conv1d(512, 128, 1)
        self.approximator = nn.Sequential(
            nn.Conv1d(128, 64, 1),
            nn.ReLU(),
            nn.Conv1d(64, 32, 1),
            nn.ReLU(),
        )
        self.conv1d_approximator = nn.Conv1d(32, 1, 5)

    def project(self, features):
        x = F.relu(self.conv1d1(features))
        return self.approximator(F.relu(self.conv1d2(x)))

    def forward(self, features, history):
        """Accept [crops,1152] and [crops,32,4]; return logits and history."""
        projected = self.project(features.unsqueeze(-1))
        window = torch.cat((history, projected), dim=-1)
        logits = self.conv1d_approximator(window).reshape(-1)
        return logits, window[:, :, 1:]

    def full_sequence(self, features):
        """Evaluate [crops,snippets,1152] with left causal padding."""
        projected = self.project(features.transpose(1, 2))
        return self.conv1d_approximator(F.pad(projected, (4, 0))).squeeze(1)

    @classmethod
    def from_state_dict(cls, state):
        model = cls()
        expected = model.state_dict()
        selected = {name: state[name] for name in expected}
        for name, tensor in selected.items():
            if tensor.dtype != torch.float32 or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid FP32 checkpoint tensor: {name}")
        model.load_state_dict(selected, strict=True)
        return model.eval()


def load_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {name.removeprefix("module."): value for name, value in state.items()}
