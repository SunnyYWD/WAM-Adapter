from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class WorldConfig:
    checkpoint_dir: str = "Wan2.2-TI2V-5B"
    selected_layers: tuple[int, ...] = (6, 12, 18, 24, 29)
    hidden_dim: int = 3072
    feature_mode: str = "post_block"
    train_mode: str = "lora_world"
    lora_layers: tuple[int, ...] = (12, 18, 24, 29)
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lambda_world: float = 0.2


@dataclass
class WorldMemoryConfig:
    project_dim: int = 1024
    tokens_per_layer: int = 64
    compression: str = "query_pool"
    use_layer_embedding: bool = True


@dataclass
class ActionQueryConfig:
    num_queries: int = 64
    dim: int = 1024
    num_layers: int = 4
    num_heads: int = 16
    ffn_dim: int = 4096


@dataclass
class BridgeAdapterConfig:
    dim: int = 1024
    num_layers: int = 16
    num_heads: int = 16
    ffn_dim: int = 4096
    raw_gate_init: float = 0.0
    dropout: float = 0.0


@dataclass
class ActionConfig:
    head_type: str = "diffusion"
    dim: int = 7
    horizon: int = 8
    scheduler_shift: float = 5.0
    num_train_timesteps: int = 1000
    inference_steps: int = 20
    lambda_action: float = 1.0
    continuous_loss: str = "mse"
    gripper_loss_weight: float = 1.0
    dim_weights: tuple[float, ...] = ()
    close_token_weight: float = 1.0
    transition_token_weight: float = 1.0
    gripper_clean_weight: float = 0.0
    temporal_smoothness_weight: float = 0.0
    gripper_close_threshold: float = 0.5
    gripper_transition_threshold: float = 0.25


@dataclass
class DataConfig:
    image_size: tuple[int, int] = (256, 512)
    video_frames: int = 9
    camera_mode: str = "main_wrist_concat"
    action_norm: str = "q01_q99"
    window_mode: str = "history"
    random_window: bool = True
    use_latent_cache: bool = False
    latent_temporal_stride: int = 4
    contact_sample_prob: float = 0.0
    contact_radius: int = 16
    close_sample_weight: float = 1.0
    transition_sample_weight: float = 4.0
    gripper_close_threshold: float = 0.5
    gripper_transition_threshold: float = 0.25


@dataclass
class WAMAdapterConfig:
    dtype: str = "bfloat16"
    text_len: int = 512
    world: WorldConfig = field(default_factory=WorldConfig)
    world_memory: WorldMemoryConfig = field(default_factory=WorldMemoryConfig)
    action_query: ActionQueryConfig = field(default_factory=ActionQueryConfig)
    bridge_adapter: BridgeAdapterConfig = field(default_factory=BridgeAdapterConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    data: DataConfig = field(default_factory=DataConfig)
