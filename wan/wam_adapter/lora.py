from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0, dropout: float = 0.0):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_a = nn.Linear(base.in_features, self.rank, bias=False)
        self.lora_b = nn.Linear(self.rank, base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)
        self.base.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_b(self.lora_a(self.dropout(x))) * self.scaling


@dataclass
class LoRAInjectionReport:
    replaced: int
    module_names: list[str]


def _replace_child(module: nn.Module, child_name: str, new_child: nn.Module) -> None:
    parts = child_name.split(".")
    parent = module
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_child)


def inject_lora_into_wan(
    model: nn.Module,
    layer_ids: tuple[int, ...],
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
) -> LoRAInjectionReport:
    targets = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o", "ffn.0", "ffn.2"}
    names: list[str] = []
    for layer_id in layer_ids:
        block = model.blocks[int(layer_id)]
        for target in targets:
            child = block
            for part in target.split("."):
                child = getattr(child, part)
            if isinstance(child, LoRALinear):
                continue
            if not isinstance(child, nn.Linear):
                raise TypeError(f"Expected nn.Linear at block {layer_id}.{target}, got {type(child)}")
            _replace_child(block, target, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            names.append(f"blocks.{layer_id}.{target}")
    return LoRAInjectionReport(replaced=len(names), module_names=names)

