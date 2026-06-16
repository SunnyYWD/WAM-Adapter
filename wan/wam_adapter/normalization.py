from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class ActionNormalizer:
    q01: torch.Tensor
    q99: torch.Tensor
    eps: float = 1e-6

    @classmethod
    def from_statistics_file(cls, path: str | Path, device: torch.device | None = None) -> "ActionNormalizer":
        data = json.loads(Path(path).read_text())
        stats = data["action"]
        q01 = torch.tensor(stats["q01"], dtype=torch.float32, device=device)
        q99 = torch.tensor(stats["q99"], dtype=torch.float32, device=device)
        return cls(q01=q01, q99=q99)

    @classmethod
    def from_statistics_files(cls, paths: list[str | Path], device: torch.device | None = None) -> "ActionNormalizer":
        if not paths:
            raise ValueError("At least one statistics file is required.")
        normalizers = [cls.from_statistics_file(path) for path in paths]
        q01 = torch.stack([item.q01 for item in normalizers], dim=0).amin(dim=0).to(device=device)
        q99 = torch.stack([item.q99 for item in normalizers], dim=0).amax(dim=0).to(device=device)
        return cls(q01=q01, q99=q99)

    @classmethod
    def identity(cls, action_dim: int, device: torch.device | None = None) -> "ActionNormalizer":
        q01 = torch.full((action_dim,), -1.0, dtype=torch.float32, device=device)
        q99 = torch.full((action_dim,), 1.0, dtype=torch.float32, device=device)
        return cls(q01=q01, q99=q99)

    def to(self, device: torch.device, dtype: torch.dtype | None = None) -> "ActionNormalizer":
        dtype = self.q01.dtype if dtype is None else dtype
        return ActionNormalizer(self.q01.to(device=device, dtype=dtype), self.q99.to(device=device, dtype=dtype), self.eps)

    def normalize(self, action: torch.Tensor) -> torch.Tensor:
        q01 = self.q01.to(action.device, dtype=action.dtype)
        q99 = self.q99.to(action.device, dtype=action.dtype)
        return ((action - q01) / (q99 - q01 + self.eps) * 2.0 - 1.0).clamp(-1.5, 1.5)

    def unnormalize(self, action: torch.Tensor) -> torch.Tensor:
        q01 = self.q01.to(action.device, dtype=action.dtype)
        q99 = self.q99.to(action.device, dtype=action.dtype)
        return (action + 1.0) * 0.5 * (q99 - q01 + self.eps) + q01

    def state_dict(self) -> dict[str, torch.Tensor | float]:
        return {"q01": self.q01.detach().cpu(), "q99": self.q99.detach().cpu(), "eps": float(self.eps)}

    @classmethod
    def load_state_dict(cls, state: dict) -> "ActionNormalizer":
        return cls(q01=state["q01"].float(), q99=state["q99"].float(), eps=float(state.get("eps", 1e-6)))
