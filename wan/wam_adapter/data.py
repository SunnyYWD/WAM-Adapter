from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def _to_chw_video(video: np.ndarray | torch.Tensor) -> torch.Tensor:
    x = torch.as_tensor(video)
    if x.ndim != 4:
        raise ValueError(f"video must be 4D, got {tuple(x.shape)}")
    if x.shape[-1] == 3:
        x = x.permute(3, 0, 1, 2)
    elif x.shape[0] != 3:
        raise ValueError(f"Cannot infer video channel dimension from {tuple(x.shape)}")
    x = x.float()
    if x.max() > 2:
        x = x / 255.0
    return x


def resize_video(video: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    if video.ndim != 4:
        raise ValueError(f"video must be [C,T,H,W], got {tuple(video.shape)}")
    c, t, h, w = video.shape
    x = video.permute(1, 0, 2, 3)
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    return x.permute(1, 0, 2, 3).contiguous()


class CachedEpisodeDataset(Dataset):
    """Dataset for pre-extracted episodes saved as .npz or .pt files.

    Expected per-file keys:
      - image: [T,H,W,3] or [3,T,H,W]
      - wrist_image: optional, same layout as image
      - action: [T,7]
      - prompt/language_instruction: str
      - proprio/state: optional [T,8]
    """

    def __init__(
        self,
        root: str | Path,
        horizon: int = 8,
        video_frames: int = 9,
        image_size: tuple[int, int] = (256, 512),
        camera_mode: str = "main_wrist_concat",
        window_mode: str = "history",
        random_window: bool = True,
        latent_root: str | Path | None = None,
        use_latent_cache: bool = False,
        latent_temporal_stride: int = 4,
        contact_sample_prob: float = 0.0,
        contact_radius: int = 16,
        close_sample_weight: float = 1.0,
        transition_sample_weight: float = 4.0,
        gripper_close_threshold: float = 0.5,
        gripper_transition_threshold: float = 0.25,
    ):
        self.root = Path(root)
        self.files = sorted(list(self.root.glob("*.npz")) + list(self.root.glob("*.pt")))
        if not self.files:
            raise FileNotFoundError(f"No .npz/.pt episode files found in {self.root}")
        self.horizon = int(horizon)
        self.video_frames = int(video_frames)
        self.image_size = tuple(image_size)
        self.camera_mode = camera_mode
        self.window_mode = window_mode
        self.random_window = bool(random_window)
        self.latent_root = Path(latent_root) if latent_root is not None else None
        self.use_latent_cache = bool(use_latent_cache)
        self.latent_temporal_stride = int(latent_temporal_stride)
        self.contact_sample_prob = float(contact_sample_prob)
        self.contact_radius = int(contact_radius)
        self.close_sample_weight = float(close_sample_weight)
        self.transition_sample_weight = float(transition_sample_weight)
        self.gripper_close_threshold = float(gripper_close_threshold)
        self.gripper_transition_threshold = float(gripper_transition_threshold)
        if self.use_latent_cache and self.latent_root is None:
            raise ValueError("latent_root is required when use_latent_cache=True.")
        if self.window_mode not in {"history", "future"}:
            raise ValueError(f"Unsupported window_mode={self.window_mode!r}; expected 'history' or 'future'.")

    def __len__(self) -> int:
        return len(self.files)

    def _load(self, path: Path) -> dict[str, Any]:
        if path.suffix == ".npz":
            data = np.load(path, allow_pickle=True)
            return {k: data[k].item() if data[k].shape == () else data[k] for k in data.files}
        return torch.load(path, map_location="cpu")

    def _latent_path(self, episode_path: Path) -> Path:
        if self.latent_root is None:
            raise ValueError("latent_root is not configured.")
        return self.latent_root / f"{episode_path.stem}_latents.npy"

    def _load_latent_window(self, episode_path: Path, start: int) -> torch.Tensor:
        latent_path = self._latent_path(episode_path)
        if not latent_path.exists():
            raise FileNotFoundError(f"Missing latent cache file: {latent_path}")
        latents = np.load(latent_path, mmap_mode="r")  # [C,T,H,W]
        if latents.ndim != 4:
            raise ValueError(f"latent cache must be [C,T,H,W], got {tuple(latents.shape)} from {latent_path}")
        if self.window_mode != "history":
            raise ValueError("latent cache currently supports only history window_mode.")
        latent_frames = 1 + max(0, self.video_frames - 1) // max(1, self.latent_temporal_stride)
        end = min(latents.shape[1] - 1, (start + self.latent_temporal_stride - 1) // self.latent_temporal_stride)
        begin = max(0, end - latent_frames + 1)
        window = torch.as_tensor(np.array(latents[:, begin : end + 1], copy=True), dtype=torch.float16)
        if window.shape[1] < latent_frames:
            pad = window[:, :1].expand(-1, latent_frames - window.shape[1], -1, -1)
            window = torch.cat([pad, window], dim=1)
        return window.contiguous()

    def _sample_start(self, action_src: torch.Tensor, max_start: int) -> int:
        if max_start <= 0:
            return 0
        if not self.random_window:
            return 0
        if self.contact_sample_prob <= 0 or torch.rand(()) >= self.contact_sample_prob:
            return int(torch.randint(0, max_start + 1, (1,)).item())

        action = torch.as_tensor(action_src, dtype=torch.float32)
        if action.ndim != 2 or action.shape[-1] == 0:
            return int(torch.randint(0, max_start + 1, (1,)).item())
        gripper = action[: max_start + 1, -1]
        if gripper.numel() == 0:
            return int(torch.randint(0, max_start + 1, (1,)).item())

        weights = torch.ones_like(gripper)
        close = gripper <= self.gripper_close_threshold
        if self.close_sample_weight > 1.0:
            weights = weights + close.to(weights.dtype) * (self.close_sample_weight - 1.0)

        if gripper.numel() > 1 and self.transition_sample_weight > 1.0:
            transition = torch.zeros_like(gripper, dtype=torch.bool)
            delta = torch.abs(gripper[1:] - gripper[:-1])
            transition[1:] |= delta >= self.gripper_transition_threshold
            transition[:-1] |= delta >= self.gripper_transition_threshold
            if self.contact_radius > 0 and bool(transition.any()):
                idxs = torch.nonzero(transition, as_tuple=False).flatten()
                expanded = torch.zeros_like(transition)
                for idx in idxs.tolist():
                    lo = max(0, idx - self.contact_radius)
                    hi = min(transition.numel(), idx + self.contact_radius + 1)
                    expanded[lo:hi] = True
                transition = expanded
            weights = weights + transition.to(weights.dtype) * (self.transition_sample_weight - 1.0)

        if not torch.isfinite(weights).all() or float(weights.sum().item()) <= 0:
            return int(torch.randint(0, max_start + 1, (1,)).item())
        return int(torch.multinomial(weights, num_samples=1).item())

    def __getitem__(self, idx: int) -> dict[str, Any]:
        episode_path = self.files[idx]
        item = self._load(episode_path)
        action_src = torch.as_tensor(item["action"])
        if self.use_latent_cache:
            num_steps = int(action_src.shape[0])
            image = None
        else:
            image = _to_chw_video(item["image"])
            if self.camera_mode == "main_wrist_concat":
                wrist = _to_chw_video(item["wrist_image"])
                image = torch.cat([image, wrist], dim=-1)
            num_steps = min(int(image.shape[1]), int(action_src.shape[0]))
        max_start = max(0, num_steps - self.horizon)
        start = self._sample_start(action_src, max_start)

        if self.use_latent_cache:
            latents = self._load_latent_window(episode_path, start)
        else:
            assert image is not None
            if self.window_mode == "history":
                frame_start = max(0, start - self.video_frames + 1)
                frame_end = min(num_steps, start + 1)
            else:
                frame_start = start
                frame_end = min(num_steps, start + self.video_frames)
            image = image[:, frame_start:frame_end]
            if image.shape[1] == 0:
                image = torch.zeros((3, 1, *image.shape[-2:]), dtype=torch.float32)
            if image.shape[1] < self.video_frames:
                pad_frame = image[:, :1] if self.window_mode == "history" else image[:, -1:]
                pad = pad_frame.expand(-1, self.video_frames - image.shape[1], -1, -1)
                image = torch.cat([pad, image], dim=1) if self.window_mode == "history" else torch.cat([image, pad], dim=1)
            image = resize_video(image, self.image_size)

        action = torch.as_tensor(item["action"], dtype=torch.float32)[start : start + self.horizon]
        if action.shape[0] < self.horizon:
            pad = torch.zeros((self.horizon - action.shape[0], action.shape[1]), dtype=action.dtype)
            action = torch.cat([action, pad], dim=0)
            action_is_pad = torch.cat([
                torch.zeros(action.shape[0] - pad.shape[0], dtype=torch.bool),
                torch.ones(pad.shape[0], dtype=torch.bool),
            ])
        else:
            action_is_pad = torch.zeros((self.horizon,), dtype=torch.bool)

        prompt = item.get("prompt", item.get("language_instruction", ""))
        if not isinstance(prompt, str):
            prompt = str(prompt)
        proprio_src = item.get("proprio", item.get("state", None))
        proprio = torch.zeros(8, dtype=torch.float32)
        if proprio_src is not None:
            proprio_tensor = torch.as_tensor(proprio_src, dtype=torch.float32)
            proprio = proprio_tensor[start] if proprio_tensor.ndim == 2 else proprio_tensor
        out = {
            "action": action,
            "action_is_pad": action_is_pad,
            "prompt": prompt,
            "proprio": proprio,
            "start_index": start,
        }
        if self.use_latent_cache:
            out["latents"] = latents
        else:
            out["video"] = image
        return out


def collate_wam_adapter(batch: list[dict[str, Any]]) -> dict[str, Any]:
    out = {
        "action": torch.stack([item["action"] for item in batch], dim=0),
        "action_is_pad": torch.stack([item["action_is_pad"] for item in batch], dim=0),
        "prompt": [item["prompt"] for item in batch],
        "proprio": torch.stack([item["proprio"] for item in batch], dim=0),
        "start_index": torch.as_tensor([item["start_index"] for item in batch], dtype=torch.long),
    }
    if "latents" in batch[0]:
        out["latents"] = torch.stack([item["latents"] for item in batch], dim=0)
    else:
        out["video"] = torch.stack([item["video"] for item in batch], dim=0)
    return out


class LiberoOXEDataset(Dataset):
    def __init__(self, *args, **kwargs):
        del args, kwargs
        raise RuntimeError(
            "Direct LIBERO OXE tfrecord reading requires a real tensorflow-datasets install. "
            "This machine currently exposes /home/yuwenda/tensorflow_datasets as a namespace "
            "without builder APIs. Convert OXE episodes to .npz/.pt cache first or install "
            "tensorflow-datasets in the active environment."
        )


def find_statistics_file(dataset_dir: str | Path) -> Path:
    paths = sorted(Path(dataset_dir).glob("dataset_statistics*.json"))
    if not paths:
        raise FileNotFoundError(f"No dataset_statistics*.json found in {dataset_dir}")
    return paths[0]
