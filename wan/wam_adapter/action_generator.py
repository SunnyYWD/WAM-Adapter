from __future__ import annotations

import torch
import torch.nn as nn

from .bridge_adapter import BridgeAdapterStack


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    if dim % 2 != 0:
        raise ValueError(f"dim must be even, got {dim}")
    half = dim // 2
    position = position.to(dtype=torch.float64)
    sinusoid = torch.outer(
        position.flatten(),
        torch.pow(10000, -torch.arange(half, device=position.device, dtype=torch.float64).div(half)),
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1).to(position.device)


class ActionGenerator(nn.Module):
    def __init__(
        self,
        action_dim: int = 7,
        horizon: int = 8,
        dim: int = 1024,
        num_layers: int = 16,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        raw_gate_init: float = 0.0,
        dropout: float = 0.0,
        freq_dim: int = 256,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.dim = int(dim)
        self.freq_dim = int(freq_dim)
        self.action_encoder = nn.Linear(action_dim, dim)
        self.horizon_embedding = nn.Embedding(horizon, dim)
        nn.init.zeros_(self.horizon_embedding.weight)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_to_scale_shift = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 2))
        self.bridge = BridgeAdapterStack(
            dim=dim,
            num_layers=num_layers,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            raw_gate_init=raw_gate_init,
            dropout=dropout,
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, action_dim)
        if action_dim < 2:
            raise ValueError(f"action_dim must include continuous dims plus gripper, got {action_dim}")
        self.bc_continuous_head = nn.Linear(dim, action_dim - 1)
        self.bc_gripper_head = nn.Linear(dim, 1)

    def _hidden(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        world_memory: torch.Tensor,
        action_query_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if action_tokens.ndim != 3:
            raise ValueError(f"action_tokens must be [B,H,D], got {tuple(action_tokens.shape)}")
        if action_tokens.shape[1] > self.horizon:
            raise ValueError(f"action horizon {action_tokens.shape[1]} exceeds configured horizon {self.horizon}")
        x = self.action_encoder(action_tokens)
        pos = torch.arange(action_tokens.shape[1], device=action_tokens.device)
        x = x + self.horizon_embedding(pos).to(dtype=x.dtype).unsqueeze(0)
        if timestep.ndim == 0:
            timestep = timestep.view(1).expand(action_tokens.shape[0])
        elif timestep.shape[0] == 1 and action_tokens.shape[0] > 1:
            timestep = timestep.expand(action_tokens.shape[0])
        t = sinusoidal_embedding_1d(self.freq_dim, timestep).to(device=x.device, dtype=x.dtype)
        t = self.time_embedding(t)
        shift, scale = self.time_to_scale_shift(t).chunk(2, dim=-1)
        x = x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        x = self.bridge(
            x,
            world_memory=world_memory,
            action_query_memory=action_query_memory,
            text_context=text_context,
            text_mask=text_mask,
        )
        return self.norm(x)

    def forward(
        self,
        noisy_action: torch.Tensor,
        timestep: torch.Tensor,
        world_memory: torch.Tensor,
        action_query_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self._hidden(
            noisy_action,
            timestep,
            world_memory=world_memory,
            action_query_memory=action_query_memory,
            text_context=text_context,
            text_mask=text_mask,
        )
        return self.head(x)

    def predict_bc(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        world_memory: torch.Tensor,
        action_query_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        action_tokens = torch.zeros(
            (batch_size, self.horizon, self.action_dim),
            device=device,
            dtype=dtype,
        )
        timestep = torch.zeros((batch_size,), device=device, dtype=dtype)
        x = self._hidden(
            action_tokens,
            timestep,
            world_memory=world_memory,
            action_query_memory=action_query_memory,
            text_context=text_context,
            text_mask=text_mask,
        )
        continuous = torch.tanh(self.bc_continuous_head(x))
        gripper_logits = self.bc_gripper_head(x).squeeze(-1)
        gripper_normalized = torch.sigmoid(gripper_logits).mul(2.0).sub(1.0)
        action = torch.cat([continuous, gripper_normalized.unsqueeze(-1)], dim=-1)
        return action, gripper_logits
