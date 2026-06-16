from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class BridgeDiagnostics:
    raw_gates: list[torch.Tensor]


class BridgeAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, raw_gate_init: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.raw_gate = nn.Parameter(torch.tensor(float(raw_gate_init)))
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_mem = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, world_memory: torch.Tensor, action_query_memory: torch.Tensor) -> torch.Tensor:
        gated_world = world_memory * torch.tanh(self.raw_gate)
        memory = torch.cat([action_query_memory, gated_world], dim=1)
        out, _ = self.attn(self.norm_q(x), self.norm_mem(memory), self.norm_mem(memory), need_weights=False)
        return out


class BridgeAdapterBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, raw_gate_init: float = 0.0, dropout: float = 0.0):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.bridge_attn = BridgeAttention(dim, num_heads, raw_gate_init=raw_gate_init, dropout=dropout)
        self.text_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

    def forward(
        self,
        x: torch.Tensor,
        world_memory: torch.Tensor,
        action_query_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + y
        x = x + self.bridge_attn(self.norm2(x), world_memory, action_query_memory)
        if text_context is not None:
            y, _ = self.text_attn(
                self.norm3(x),
                text_context,
                text_context,
                key_padding_mask=text_key_padding_mask,
                need_weights=False,
            )
            x = x + y
        x = x + self.ffn(self.norm4(x))
        return x


class BridgeAdapterStack(nn.Module):
    def __init__(
        self,
        dim: int = 1024,
        num_layers: int = 16,
        num_heads: int = 16,
        ffn_dim: int = 4096,
        raw_gate_init: float = 0.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([
            BridgeAdapterBlock(dim, num_heads, ffn_dim, raw_gate_init=raw_gate_init, dropout=dropout)
            for _ in range(num_layers)
        ])

    def forward(
        self,
        action_tokens: torch.Tensor,
        world_memory: torch.Tensor,
        action_query_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, BridgeDiagnostics]:
        text_key_padding_mask = None
        if text_mask is not None:
            text_key_padding_mask = ~text_mask.to(dtype=torch.bool, device=action_tokens.device)
        x = action_tokens
        raw_gates = []
        for block in self.blocks:
            x = block(
                x,
                world_memory=world_memory,
                action_query_memory=action_query_memory,
                text_context=text_context,
                text_key_padding_mask=text_key_padding_mask,
            )
            raw_gates.append(torch.tanh(block.bridge_attn.raw_gate.detach()))
        if return_diagnostics:
            return x, BridgeDiagnostics(raw_gates=raw_gates)
        return x

