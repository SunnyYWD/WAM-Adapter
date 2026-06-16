from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import (
    ActionConfig,
    ActionQueryConfig,
    BridgeAdapterConfig,
    DataConfig,
    WAMAdapterConfig,
    WorldConfig,
    WorldMemoryConfig,
)


def load_config(path: str | Path) -> WAMAdapterConfig:
    path = Path(path)
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to load yaml configs.") from exc
        data = yaml.safe_load(text)
    else:
        import json
        data = json.loads(text)
    data = data or {}
    return WAMAdapterConfig(
        dtype=data.get("dtype", "bfloat16"),
        text_len=int(data.get("text_len", 512)),
        world=WorldConfig(**data.get("world", {})),
        world_memory=WorldMemoryConfig(**data.get("world_memory", {})),
        action_query=ActionQueryConfig(**data.get("action_query", {})),
        bridge_adapter=BridgeAdapterConfig(**data.get("bridge_adapter", {})),
        action=ActionConfig(**data.get("action", {})),
        data=DataConfig(**data.get("data", {})),
    )
