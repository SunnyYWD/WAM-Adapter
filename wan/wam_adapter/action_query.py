from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class ActionQueryMemory:
    memory: torch.Tensor


class ActionQueryBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.world_attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.text_attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, ffn_dim), nn.GELU(approximate="tanh"), nn.Linear(ffn_dim, dim))

    def forward(
        self,
        x: torch.Tensor,
        world_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y, _ = self.self_attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + y
        y, _ = self.world_attn(self.norm2(x), world_memory, world_memory, need_weights=False)
        x = x + y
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


class ActionQueryEncoder(nn.Module):
    def __init__(self, num_queries: int = 64, dim: int = 1024, num_layers: int = 4, num_heads: int = 16, ffn_dim: int = 4096):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.blocks = nn.ModuleList([ActionQueryBlock(dim, num_heads, ffn_dim) for _ in range(num_layers)])

    def forward(
        self,
        world_memory: torch.Tensor,
        text_context: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
    ) -> ActionQueryMemory:
        x = self.queries.unsqueeze(0).expand(world_memory.shape[0], -1, -1)
        text_key_padding_mask = None
        if text_mask is not None:
            text_key_padding_mask = ~text_mask.to(dtype=torch.bool, device=world_memory.device)
        for block in self.blocks:
            x = block(x, world_memory, text_context=text_context, text_key_padding_mask=text_key_padding_mask)
        return ActionQueryMemory(memory=x)

