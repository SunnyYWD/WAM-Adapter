from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class WorldMemory:
    memory: torch.Tensor
    by_layer: dict[int, torch.Tensor]
    layer_ids: list[int]


class QueryPool(nn.Module):
    def __init__(self, dim: int, num_queries: int, num_heads: int = 8):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(num_queries, dim) * 0.02)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        queries = self.queries.unsqueeze(0).expand(x.shape[0], -1, -1)
        out, _ = self.attn(
            self.norm_q(queries),
            self.norm_kv(x),
            self.norm_kv(x),
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return out


class WorldFeatureBank(nn.Module):
    def __init__(
        self,
        layer_ids: tuple[int, ...],
        world_dim: int = 3072,
        memory_dim: int = 1024,
        tokens_per_layer: int = 64,
        num_heads: int = 8,
        use_layer_embedding: bool = True,
    ):
        super().__init__()
        self.layer_ids = [int(v) for v in layer_ids]
        self.world_dim = int(world_dim)
        self.memory_dim = int(memory_dim)
        self.tokens_per_layer = int(tokens_per_layer)
        self.projectors = nn.ModuleDict({
            str(layer_id): nn.Sequential(
                nn.LayerNorm(world_dim),
                nn.Linear(world_dim, memory_dim),
            )
            for layer_id in self.layer_ids
        })
        self.pools = nn.ModuleDict({
            str(layer_id): QueryPool(memory_dim, tokens_per_layer, num_heads=num_heads)
            for layer_id in self.layer_ids
        })
        self.layer_embedding = (
            nn.Embedding(len(self.layer_ids), memory_dim) if use_layer_embedding else None
        )

    def _padding_mask(self, x: torch.Tensor, seq_lens: torch.Tensor | None) -> torch.Tensor | None:
        if seq_lens is None:
            return None
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        return positions >= seq_lens.to(device=x.device).unsqueeze(1)

    def forward(
        self,
        hidden_states: dict[int, torch.Tensor],
        seq_lens: torch.Tensor | None = None,
    ) -> WorldMemory:
        by_layer: dict[int, torch.Tensor] = {}
        chunks = []
        for emb_idx, layer_id in enumerate(self.layer_ids):
            if layer_id not in hidden_states:
                raise KeyError(f"Missing world hidden state for layer {layer_id}")
            projected = self.projectors[str(layer_id)](hidden_states[layer_id])
            mask = self._padding_mask(projected, seq_lens)
            pooled = self.pools[str(layer_id)](projected, key_padding_mask=mask)
            if self.layer_embedding is not None:
                pooled = pooled + self.layer_embedding.weight[emb_idx].view(1, 1, -1)
            by_layer[layer_id] = pooled
            chunks.append(pooled)
        return WorldMemory(memory=torch.cat(chunks, dim=1), by_layer=by_layer, layer_ids=list(self.layer_ids))

