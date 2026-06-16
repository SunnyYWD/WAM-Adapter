from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F

from wan.configs import ti2v_5B
from wan.modules.model import WanModel
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae2_2 import Wan2_2_VAE

from .action_generator import ActionGenerator
from .action_query import ActionQueryEncoder
from .config import (
    ActionConfig,
    ActionQueryConfig,
    BridgeAdapterConfig,
    DataConfig,
    WAMAdapterConfig,
    WorldConfig,
    WorldMemoryConfig,
)
from .lora import inject_lora_into_wan
from .normalization import ActionNormalizer
from .schedulers import ContinuousFlowScheduler
from .world_feature_bank import WorldFeatureBank, WorldMemory


@dataclass
class WorldEncoding:
    world_memory: WorldMemory
    action_query_memory: torch.Tensor
    text_context_adapter: torch.Tensor
    text_mask: torch.Tensor
    pred_video_velocity: torch.Tensor | None
    target_video_velocity: torch.Tensor | None
    video_timestep: torch.Tensor | None


def _parse_dtype(name: str) -> torch.dtype:
    value = str(name).lower()
    if value in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16"}:
        return torch.float16
    if value in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {name}")


class WAMAdapter(nn.Module):
    def __init__(
        self,
        config: WAMAdapterConfig,
        wan_model: WanModel,
        vae: Wan2_2_VAE | None = None,
        text_encoder: T5EncoderModel | None = None,
        normalizer: ActionNormalizer | None = None,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.config_obj = config
        self.device = torch.device(device)
        self.torch_dtype = _parse_dtype(config.dtype)
        self.wan_model = wan_model
        self.vae = vae
        self.text_encoder = text_encoder
        self._text_context_cache: dict[str, torch.Tensor] = {}
        self.normalizer = normalizer or ActionNormalizer.identity(config.action.dim)
        self.world_scheduler = ContinuousFlowScheduler(
            num_train_timesteps=config.action.num_train_timesteps,
            shift=config.action.scheduler_shift,
        )
        self.action_scheduler = ContinuousFlowScheduler(
            num_train_timesteps=config.action.num_train_timesteps,
            shift=config.action.scheduler_shift,
        )
        self.world_feature_bank = WorldFeatureBank(
            layer_ids=config.world.selected_layers,
            world_dim=config.world.hidden_dim,
            memory_dim=config.world_memory.project_dim,
            tokens_per_layer=config.world_memory.tokens_per_layer,
            use_layer_embedding=config.world_memory.use_layer_embedding,
        )
        self.text_projector = nn.Sequential(
            nn.LayerNorm(4096),
            nn.Linear(4096, config.world_memory.project_dim),
        )
        self.proprio_projector = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, config.world_memory.project_dim),
        )
        self.action_query = ActionQueryEncoder(
            num_queries=config.action_query.num_queries,
            dim=config.action_query.dim,
            num_layers=config.action_query.num_layers,
            num_heads=config.action_query.num_heads,
            ffn_dim=config.action_query.ffn_dim,
        )
        self.action_generator = ActionGenerator(
            action_dim=config.action.dim,
            horizon=config.action.horizon,
            dim=config.bridge_adapter.dim,
            num_layers=config.bridge_adapter.num_layers,
            num_heads=config.bridge_adapter.num_heads,
            ffn_dim=config.bridge_adapter.ffn_dim,
            raw_gate_init=config.bridge_adapter.raw_gate_init,
            dropout=config.bridge_adapter.dropout,
        )
        self._configure_train_mode()
        self.to(self.device, dtype=self.torch_dtype)

    def forward(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        return self.training_loss(batch)

    @classmethod
    def from_pretrained(
        cls,
        config: WAMAdapterConfig,
        checkpoint_dir: str | None = None,
        device: str | torch.device = "cuda",
        text_device: str | torch.device | None = None,
        load_text_encoder: bool = True,
        load_vae: bool = True,
    ) -> "WAMAdapter":
        checkpoint_dir = checkpoint_dir or config.world.checkpoint_dir
        device = torch.device(device)
        wan_model = WanModel.from_pretrained(checkpoint_dir).to(device=device, dtype=_parse_dtype(config.dtype))
        text_encoder = None
        if load_text_encoder:
            text_encoder = T5EncoderModel(
                text_len=config.text_len,
                dtype=ti2v_5B.t5_dtype,
                device=text_device or device,
                checkpoint_path=os.path.join(checkpoint_dir, ti2v_5B.t5_checkpoint),
                tokenizer_path=os.path.join(checkpoint_dir, ti2v_5B.t5_tokenizer),
            )
        vae = None
        if load_vae:
            vae = Wan2_2_VAE(
                vae_pth=os.path.join(checkpoint_dir, ti2v_5B.vae_checkpoint),
                device=device,
                dtype=_parse_dtype(config.dtype),
            )
        return cls(config=config, wan_model=wan_model, vae=vae, text_encoder=text_encoder, device=device)

    def _configure_train_mode(self) -> None:
        self.wan_model.requires_grad_(False)
        if self.config_obj.world.train_mode == "lora_world":
            inject_lora_into_wan(
                self.wan_model,
                layer_ids=self.config_obj.world.lora_layers,
                rank=self.config_obj.world.lora_rank,
                alpha=self.config_obj.world.lora_alpha,
                dropout=self.config_obj.world.lora_dropout,
            )
        elif self.config_obj.world.train_mode == "full_world":
                self.wan_model.requires_grad_(True)
        elif self.config_obj.world.train_mode != "frozen_world":
            raise ValueError(f"Unsupported train_mode: {self.config_obj.world.train_mode}")

        head_type = str(self.config_obj.action.head_type).lower()
        if head_type in {"bc", "bc_deterministic", "deterministic"}:
            self.action_generator.head.requires_grad_(False)
        elif head_type == "diffusion":
            self.action_generator.bc_continuous_head.requires_grad_(False)
            self.action_generator.bc_gripper_head.requires_grad_(False)
        else:
            raise ValueError(f"Unsupported action.head_type={self.config_obj.action.head_type!r}")

    def encode_text(self, prompts: list[str] | None = None, context: torch.Tensor | None = None) -> list[torch.Tensor]:
        if context is not None:
            if context.ndim != 3:
                raise ValueError(f"context must be [B,L,4096], got {tuple(context.shape)}")
            return [u.to(device=self.device, dtype=self.torch_dtype) for u in context]
        if prompts is None:
            raise ValueError("Either prompts or context must be provided.")
        if self.text_encoder is None:
            raise ValueError("text_encoder is not loaded; provide precomputed context.")
        missing = [prompt for prompt in prompts if prompt not in self._text_context_cache]
        if missing:
            unique_missing = list(dict.fromkeys(missing))
            with torch.no_grad():
                encoded = self.text_encoder(unique_missing, self.device)
            for prompt, tensor in zip(unique_missing, encoded):
                self._text_context_cache[prompt] = tensor.detach().cpu()
        return [self._text_context_cache[prompt].to(device=self.device, dtype=self.torch_dtype) for prompt in prompts]

    def _context_to_tensor(self, context_list: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(int(u.shape[0]) for u in context_list)
        dim = int(context_list[0].shape[1])
        out = context_list[0].new_zeros((len(context_list), max_len, dim))
        mask = torch.zeros((len(context_list), max_len), dtype=torch.bool, device=out.device)
        for idx, item in enumerate(context_list):
            out[idx, : item.shape[0]] = item
            mask[idx, : item.shape[0]] = True
        return out, mask

    def encode_video_latents(self, video: torch.Tensor) -> torch.Tensor:
        if video.ndim != 5:
            raise ValueError(f"video must be [B,3,T,H,W], got {tuple(video.shape)}")
        if self.vae is None:
            raise ValueError("vae is not loaded; provide precomputed latents.")
        vae_device = torch.device(getattr(self.vae, "device", self.device))
        vae_dtype = getattr(self.vae, "dtype", self.torch_dtype)
        video = video.to(device=vae_device, dtype=vae_dtype)
        if video.min() >= 0:
            video = video * 2.0 - 1.0
        latents = self.vae.encode([u for u in video])
        if latents is None:
            raise RuntimeError("VAE encode failed.")
        return torch.stack(latents, dim=0).to(device=self.device, dtype=self.torch_dtype)

    def _seq_len_for_latents(self, latents: torch.Tensor) -> int:
        _, _, frames, height, width = latents.shape
        pt, ph, pw = self.wan_model.patch_size
        return int((frames // pt) * (height // ph) * (width // pw))

    def _autocast_context(self):
        if self.device.type == "cuda" and self.torch_dtype in {torch.bfloat16, torch.float16}:
            return torch.autocast(device_type="cuda", dtype=self.torch_dtype)
        return nullcontext()

    def _adapter_text_context(
        self,
        context_tensor: torch.Tensor,
        text_mask: torch.Tensor,
        proprio: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        adapter_context = self.text_projector(context_tensor.to(dtype=self.torch_dtype))
        adapter_mask = text_mask
        if proprio is not None:
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
            if proprio.ndim == 3:
                proprio = proprio[:, 0]
            proprio_token = self.proprio_projector(proprio).unsqueeze(1)
            adapter_context = torch.cat([adapter_context, proprio_token], dim=1)
            adapter_mask = torch.cat(
                [adapter_mask, torch.ones((adapter_mask.shape[0], 1), dtype=torch.bool, device=adapter_mask.device)],
                dim=1,
            )
        return adapter_context, adapter_mask

    def encode_world(
        self,
        latents: torch.Tensor,
        context_list: list[torch.Tensor],
        proprio: torch.Tensor | None = None,
        add_noise: bool = True,
    ) -> WorldEncoding:
        batch_size = latents.shape[0]
        context_tensor, text_mask = self._context_to_tensor(context_list)
        context_adapter, adapter_mask = self._adapter_text_context(context_tensor, text_mask, proprio=proprio)

        target_video_velocity = None
        timestep_video = None
        model_latents = latents
        if add_noise:
            noise = torch.randn_like(latents)
            timestep_video = self.world_scheduler.sample_training_t(batch_size, self.device, latents.dtype)
            model_latents = self.world_scheduler.add_noise(latents, noise, timestep_video)
            target_video_velocity = self.world_scheduler.training_target(latents, noise, timestep_video)
        else:
            timestep_video = torch.zeros((batch_size,), device=self.device, dtype=latents.dtype)

        model_latents = model_latents.to(device=self.device, dtype=self.torch_dtype)
        context_list = [u.to(device=self.device, dtype=self.torch_dtype) for u in context_list]
        seq_len = self._seq_len_for_latents(model_latents)
        with self._autocast_context():
            out = self.wan_model(
                [u for u in model_latents],
                timestep_video,
                context_list,
                seq_len=seq_len,
                return_hidden_states=True,
                hidden_state_layers=self.config_obj.world.selected_layers,
                return_tokens=True,
            )
        hidden_states = {k: v.to(dtype=self.torch_dtype) for k, v in out.hidden_states.items()}
        world_memory = self.world_feature_bank(hidden_states, seq_lens=out.seq_lens)
        action_query_memory = self.action_query(
            world_memory.memory,
            text_context=context_adapter,
            text_mask=adapter_mask,
        ).memory
        pred_video_velocity = torch.stack(out.video, dim=0).to(dtype=latents.dtype)
        return WorldEncoding(
            world_memory=world_memory,
            action_query_memory=action_query_memory,
            text_context_adapter=context_adapter,
            text_mask=adapter_mask,
            pred_video_velocity=pred_video_velocity,
            target_video_velocity=target_video_velocity,
            video_timestep=timestep_video,
        )

    def training_loss(self, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        latents = batch.get("latents")
        if latents is None:
            latents = self.encode_video_latents(batch["video"])
        else:
            latents = latents.to(device=self.device, dtype=self.torch_dtype)
        context_list = self.encode_text(prompts=batch.get("prompt"), context=batch.get("context"))
        proprio = batch.get("proprio")
        world = self.encode_world(latents=latents, context_list=context_list, proprio=proprio, add_noise=True)

        raw_action = batch["action"].to(device=self.device, dtype=self.torch_dtype)
        action = self.normalizer.to(self.device, self.torch_dtype).normalize(raw_action)
        head_type = str(self.config_obj.action.head_type).lower()
        if head_type in {"bc", "bc_deterministic", "deterministic"}:
            with self._autocast_context():
                pred_action, gripper_logits = self.action_generator.predict_bc(
                    batch_size=action.shape[0],
                    device=self.device,
                    dtype=self.torch_dtype,
                    world_memory=world.world_memory.memory,
                    action_query_memory=world.action_query_memory,
                    text_context=world.text_context_adapter,
                    text_mask=world.text_mask,
                )

            action_is_pad = batch.get("action_is_pad")
            if action_is_pad is not None:
                valid = (~action_is_pad.to(device=self.device, dtype=torch.bool)).to(dtype=torch.float32)
            else:
                valid = torch.ones(action.shape[:2], device=self.device, dtype=torch.float32)

            gripper_raw = raw_action[..., -1].float()
            token_weight = torch.ones_like(valid)
            close_mask = gripper_raw <= float(self.config_obj.action.gripper_close_threshold)
            if self.config_obj.action.close_token_weight > 1.0:
                token_weight = token_weight + close_mask.to(token_weight.dtype) * (
                    float(self.config_obj.action.close_token_weight) - 1.0
                )
            if gripper_raw.shape[1] > 1 and self.config_obj.action.transition_token_weight > 1.0:
                transition = torch.zeros_like(close_mask)
                delta = torch.abs(gripper_raw[:, 1:] - gripper_raw[:, :-1])
                transition[:, 1:] |= delta >= float(self.config_obj.action.gripper_transition_threshold)
                transition[:, :-1] |= delta >= float(self.config_obj.action.gripper_transition_threshold)
                token_weight = token_weight + transition.to(token_weight.dtype) * (
                    float(self.config_obj.action.transition_token_weight) - 1.0
                )
            valid_weight = valid * token_weight

            dim_weights_cfg = tuple(float(v) for v in self.config_obj.action.dim_weights)
            if dim_weights_cfg:
                if len(dim_weights_cfg) != action.shape[-1]:
                    raise ValueError(
                        f"action.dim_weights must have {action.shape[-1]} values, got {len(dim_weights_cfg)}"
                    )
                continuous_dim_weights = torch.tensor(
                    dim_weights_cfg[:-1], device=self.device, dtype=torch.float32
                )
            else:
                continuous_dim_weights = torch.ones((action.shape[-1] - 1,), device=self.device, dtype=torch.float32)

            pred_cont = pred_action[..., :-1].float()
            target_cont = action[..., :-1].float()
            if str(self.config_obj.action.continuous_loss).lower() in {"smooth_l1", "huber"}:
                cont_raw = F.smooth_l1_loss(pred_cont, target_cont, reduction="none")
            else:
                cont_raw = F.mse_loss(pred_cont, target_cont, reduction="none")
            cont_token = (cont_raw * continuous_dim_weights.view(1, 1, -1)).sum(dim=-1) / continuous_dim_weights.sum().clamp(min=1e-6)
            continuous_loss = (cont_token * valid_weight).sum() / valid_weight.sum().clamp(min=1.0)

            gripper_target_open = (gripper_raw > float(self.config_obj.action.gripper_close_threshold)).to(dtype=torch.float32)
            gripper_loss_token = F.binary_cross_entropy_with_logits(
                gripper_logits.float(),
                gripper_target_open,
                reduction="none",
            )
            gripper_loss = (gripper_loss_token * valid_weight).sum() / valid_weight.sum().clamp(min=1.0)
            action_loss = continuous_loss + float(self.config_obj.action.gripper_loss_weight) * gripper_loss

            temporal_loss = action_loss.new_tensor(0.0)
            if self.config_obj.action.temporal_smoothness_weight > 0 and pred_action.shape[1] > 1:
                pred_delta = pred_action[:, 1:, :-1].float() - pred_action[:, :-1, :-1].float()
                target_delta = action[:, 1:, :-1].float() - action[:, :-1, :-1].float()
                temporal_raw = F.mse_loss(pred_delta, target_delta, reduction="none")
                temporal_token = (temporal_raw * continuous_dim_weights.view(1, 1, -1)).sum(dim=-1) / continuous_dim_weights.sum().clamp(min=1e-6)
                valid_pair = (valid[:, 1:] * valid[:, :-1]).to(dtype=temporal_token.dtype)
                temporal_loss = (temporal_token * valid_pair).sum() / valid_pair.sum().clamp(min=1.0)

            world_loss = latents.new_tensor(0.0, dtype=torch.float32)
            if world.target_video_velocity is not None and world.pred_video_velocity is not None:
                world_loss = F.mse_loss(world.pred_video_velocity.float(), world.target_video_velocity.float())

            total = (
                self.config_obj.action.lambda_action * action_loss
                + self.config_obj.action.temporal_smoothness_weight * temporal_loss
                + self.config_obj.world.lambda_world * world_loss
            )
            pred_gripper_open = (torch.sigmoid(gripper_logits.float()) > 0.5).to(dtype=torch.float32)
            gripper_acc = ((pred_gripper_open == gripper_target_open) * valid).sum() / valid.sum().clamp(min=1.0)
            metrics = {
                "loss": float(total.detach().item()),
                "loss_action": float(action_loss.detach().item()),
                "loss_continuous": float(continuous_loss.detach().item()),
                "loss_gripper_bce": float(gripper_loss.detach().item()),
                "loss_temporal": float(temporal_loss.detach().item()),
                "loss_world": float(world_loss.detach().item()),
                "gripper_acc": float(gripper_acc.detach().item()),
                "pred_open_frac": float((pred_gripper_open * valid).sum().detach().item() / max(float(valid.sum().detach().item()), 1.0)),
            }
            return total, metrics

        if head_type != "diffusion":
            raise ValueError(f"Unsupported action.head_type={self.config_obj.action.head_type!r}")

        noise_action = torch.randn_like(action)
        timestep_action = self.action_scheduler.sample_training_t(action.shape[0], self.device, action.dtype)
        noisy_action = self.action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.action_scheduler.training_target(action, noise_action, timestep_action)
        with self._autocast_context():
            pred_action = self.action_generator(
                noisy_action,
                timestep_action,
                world_memory=world.world_memory.memory,
                action_query_memory=world.action_query_memory,
                text_context=world.text_context_adapter,
                text_mask=world.text_mask,
            )

        action_loss_raw = F.mse_loss(pred_action.float(), target_action.float(), reduction="none")
        dim_weights_cfg = tuple(float(v) for v in self.config_obj.action.dim_weights)
        if dim_weights_cfg:
            if len(dim_weights_cfg) != action_loss_raw.shape[-1]:
                raise ValueError(
                    f"action.dim_weights must have {action_loss_raw.shape[-1]} values, got {len(dim_weights_cfg)}"
                )
            dim_weights = torch.tensor(dim_weights_cfg, device=self.device, dtype=action_loss_raw.dtype)
        else:
            dim_weights = torch.ones((action_loss_raw.shape[-1],), device=self.device, dtype=action_loss_raw.dtype)
        action_loss_token = (action_loss_raw * dim_weights.view(1, 1, -1)).sum(dim=-1) / dim_weights.sum().clamp(min=1e-6)

        token_weight = torch.ones_like(action_loss_token)
        gripper = raw_action[..., -1].float()
        close_mask = gripper <= float(self.config_obj.action.gripper_close_threshold)
        if self.config_obj.action.close_token_weight > 1.0:
            token_weight = token_weight + close_mask.to(token_weight.dtype) * (
                float(self.config_obj.action.close_token_weight) - 1.0
            )
        if gripper.shape[1] > 1 and self.config_obj.action.transition_token_weight > 1.0:
            transition = torch.zeros_like(close_mask)
            delta = torch.abs(gripper[:, 1:] - gripper[:, :-1])
            transition[:, 1:] |= delta >= float(self.config_obj.action.gripper_transition_threshold)
            transition[:, :-1] |= delta >= float(self.config_obj.action.gripper_transition_threshold)
            token_weight = token_weight + transition.to(token_weight.dtype) * (
                float(self.config_obj.action.transition_token_weight) - 1.0
            )

        action_is_pad = batch.get("action_is_pad")
        if action_is_pad is not None:
            valid = (~action_is_pad.to(device=self.device, dtype=torch.bool)).to(dtype=action_loss_token.dtype)
            weighted_valid = valid * token_weight
            action_loss = (action_loss_token * weighted_valid).sum() / weighted_valid.sum().clamp(min=1.0)
        else:
            action_loss = (action_loss_token * token_weight).sum() / token_weight.sum().clamp(min=1.0)
        action_weight = self.action_scheduler.training_weight(timestep_action).to(action_loss.device, dtype=action_loss.dtype)
        action_loss = action_loss * action_weight.mean()

        sigma = (timestep_action / float(self.action_scheduler.num_train_timesteps)).to(device=self.device, dtype=action.dtype)
        clean_pred = noisy_action - sigma.view(-1, 1, 1) * pred_action
        gripper_clean_loss = action_loss.new_tensor(0.0)
        if self.config_obj.action.gripper_clean_weight > 0:
            gripper_loss_token = F.mse_loss(clean_pred[..., -1].float(), action[..., -1].float(), reduction="none")
            if action_is_pad is not None:
                valid = (~action_is_pad.to(device=self.device, dtype=torch.bool)).to(dtype=gripper_loss_token.dtype)
                weighted_valid = valid * token_weight.to(dtype=gripper_loss_token.dtype)
                gripper_clean_loss = (gripper_loss_token * weighted_valid).sum() / weighted_valid.sum().clamp(min=1.0)
            else:
                gripper_clean_loss = (gripper_loss_token * token_weight.to(dtype=gripper_loss_token.dtype)).sum() / token_weight.sum().clamp(min=1.0)

        temporal_loss = action_loss.new_tensor(0.0)
        if self.config_obj.action.temporal_smoothness_weight > 0 and clean_pred.shape[1] > 1:
            pred_delta = clean_pred[:, 1:] - clean_pred[:, :-1]
            target_delta = action[:, 1:] - action[:, :-1]
            temporal_token = F.mse_loss(pred_delta.float(), target_delta.float(), reduction="none")
            temporal_token = (temporal_token * dim_weights.view(1, 1, -1)).sum(dim=-1) / dim_weights.sum().clamp(min=1e-6)
            if action_is_pad is not None:
                valid_pair = (
                    (~action_is_pad[:, 1:].to(device=self.device, dtype=torch.bool))
                    & (~action_is_pad[:, :-1].to(device=self.device, dtype=torch.bool))
                ).to(dtype=temporal_token.dtype)
                temporal_loss = (temporal_token * valid_pair).sum() / valid_pair.sum().clamp(min=1.0)
            else:
                temporal_loss = temporal_token.mean()

        world_loss = latents.new_tensor(0.0, dtype=torch.float32)
        if world.target_video_velocity is not None and world.pred_video_velocity is not None:
            world_loss = F.mse_loss(world.pred_video_velocity.float(), world.target_video_velocity.float())

        total = (
            self.config_obj.action.lambda_action * action_loss
            + self.config_obj.action.gripper_clean_weight * gripper_clean_loss
            + self.config_obj.action.temporal_smoothness_weight * temporal_loss
            + self.config_obj.world.lambda_world * world_loss
        )
        metrics = {
            "loss": float(total.detach().item()),
            "loss_action": float(action_loss.detach().item()),
            "loss_gripper_clean": float(gripper_clean_loss.detach().item()),
            "loss_temporal": float(temporal_loss.detach().item()),
            "loss_world": float(world_loss.detach().item()),
        }
        return total, metrics

    @torch.no_grad()
    def infer_action(
        self,
        video: torch.Tensor | None = None,
        latents: torch.Tensor | None = None,
        prompt: str | list[str] | None = None,
        context: torch.Tensor | None = None,
        proprio: torch.Tensor | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        if latents is None:
            if video is None:
                raise ValueError("Either video or latents must be provided.")
            latents = self.encode_video_latents(video)
        else:
            latents = latents.to(device=self.device, dtype=self.torch_dtype)
        prompts = None
        if prompt is not None:
            prompts = [prompt] if isinstance(prompt, str) else prompt
        context_list = self.encode_text(prompts=prompts, context=context)
        world = self.encode_world(latents=latents, context_list=context_list, proprio=proprio, add_noise=False)
        head_type = str(self.config_obj.action.head_type).lower()
        if head_type in {"bc", "bc_deterministic", "deterministic"}:
            action, _ = self.action_generator.predict_bc(
                batch_size=latents.shape[0],
                device=self.device,
                dtype=self.torch_dtype,
                world_memory=world.world_memory.memory,
                action_query_memory=world.action_query_memory,
                text_context=world.text_context_adapter,
                text_mask=world.text_mask,
            )
            action = action.clamp(-1.0, 1.0)
            return self.normalizer.to(self.device, self.torch_dtype).unnormalize(action).float().cpu()
        if head_type != "diffusion":
            raise ValueError(f"Unsupported action.head_type={self.config_obj.action.head_type!r}")

        generator = None if seed is None else torch.Generator(device=self.device).manual_seed(seed)
        action = torch.randn(
            (latents.shape[0], self.config_obj.action.horizon, self.config_obj.action.dim),
            generator=generator,
            device=self.device,
            dtype=self.torch_dtype,
        )
        steps = num_inference_steps or self.config_obj.action.inference_steps
        timesteps, deltas = self.action_scheduler.build_inference_schedule(steps, self.device, action.dtype)
        for t, delta in zip(timesteps, deltas):
            pred = self.action_generator(
                action,
                t.expand(action.shape[0]),
                world_memory=world.world_memory.memory,
                action_query_memory=world.action_query_memory,
                text_context=world.text_context_adapter,
                text_mask=world.text_mask,
            )
            action = self.action_scheduler.step(pred, delta, action)
        return self.normalizer.to(self.device, self.torch_dtype).unnormalize(action).float().cpu()

    def save_checkpoint(self, path: str | Path) -> None:
        payload = {
            "config": asdict(self.config_obj),
            "state_dict": self.state_dict(),
            "normalizer": self.normalizer.state_dict(),
        }
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        wan_model: WanModel,
        vae: Wan2_2_VAE | None = None,
        text_encoder: T5EncoderModel | None = None,
        device: str | torch.device = "cuda",
    ) -> "WAMAdapter":
        payload = torch.load(path, map_location="cpu")
        cfg = payload["config"]
        config = WAMAdapterConfig(
            dtype=cfg.get("dtype", "bfloat16"),
            text_len=int(cfg.get("text_len", 512)),
            world=WorldConfig(**cfg.get("world", {})),
            world_memory=WorldMemoryConfig(**cfg.get("world_memory", {})),
            action_query=ActionQueryConfig(**cfg.get("action_query", {})),
            bridge_adapter=BridgeAdapterConfig(**cfg.get("bridge_adapter", {})),
            action=ActionConfig(**cfg.get("action", {})),
            data=DataConfig(**cfg.get("data", {})),
        )
        model = cls(
            config=config,
            wan_model=wan_model,
            vae=vae,
            text_encoder=text_encoder,
            normalizer=ActionNormalizer.load_state_dict(payload["normalizer"]),
            device=device,
        )
        state = payload["state_dict"]
        target_state = model.state_dict()
        missing = [key for key in target_state if key not in state]
        compatible_missing = [
            key
            for key in missing
            if key == "action_generator.horizon_embedding.weight"
            or key.startswith("action_generator.bc_continuous_head.")
            or key.startswith("action_generator.bc_gripper_head.")
        ]
        if missing and len(compatible_missing) != len(missing):
            bad = [key for key in missing if key not in compatible_missing]
            raise RuntimeError(f"Checkpoint is missing non-compatible parameters: {bad[:10]}")
        unexpected = [key for key in state if key not in target_state]
        if unexpected:
            raise RuntimeError(f"Checkpoint has unexpected parameters: {unexpected[:10]}")
        target_state.update(state)
        model.load_state_dict(target_state, strict=True)
        return model
