from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from wan.configs import ti2v_5B
from wan.modules.vae2_2 import Wan2_2_VAE

from .config_io import load_config
from .data import _to_chw_video, resize_video
from .model import _parse_dtype


def _load_episode(path: Path) -> dict:
    if path.suffix == ".npz":
        data = np.load(path, allow_pickle=True)
        return {k: data[k].item() if data[k].shape == () else data[k] for k in data.files}
    return torch.load(path, map_location="cpu")


def _episode_video(item: dict, image_size: tuple[int, int], camera_mode: str) -> torch.Tensor:
    image = _to_chw_video(item["image"])
    if camera_mode == "main_wrist_concat":
        wrist = _to_chw_video(item["wrist_image"])
        image = torch.cat([image, wrist], dim=-1)
    image = resize_video(image, image_size)
    return image


@torch.no_grad()
def _encode_episode(vae: Wan2_2_VAE, video: torch.Tensor, device: torch.device, dtype: torch.dtype) -> np.ndarray:
    video = video.to(device=device, dtype=dtype)
    if video.min() >= 0:
        video = video * 2.0 - 1.0
    latents = vae.encode([video])
    if not latents:
        raise RuntimeError("VAE returned no latents.")
    latent = latents[0].detach().cpu().float().numpy().astype(np.float16)
    return latent


def precompute_root(
    data_root: Path,
    latent_root: Path,
    *,
    config_path: Path,
    checkpoint_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    overwrite: bool = False,
    max_episodes: int | None = None,
) -> int:
    cfg = load_config(config_path)
    files = sorted(list(data_root.glob("*.npz")) + list(data_root.glob("*.pt")))
    if not files:
        raise FileNotFoundError(f"No cached episode files found in {data_root}")

    latent_root.mkdir(parents=True, exist_ok=True)
    vae_dtype = torch.float32 if device.type == "cpu" else dtype
    vae = Wan2_2_VAE(
        vae_pth=os.path.join(checkpoint_dir, ti2v_5B.vae_checkpoint),
        device=device,
        dtype=vae_dtype,
    )

    count = 0
    for path in tqdm(files[:max_episodes], desc=f"latents {data_root.name}"):
        out_path = latent_root / f"{path.stem}_latents.npy"
        meta_path = latent_root / f"{path.stem}_latents.json"
        if out_path.exists() and not overwrite:
            count += 1
            continue
        item = _load_episode(path)
        video = _episode_video(item, tuple(cfg.data.image_size), cfg.data.camera_mode)
        latent = _encode_episode(vae, video, device=device, dtype=vae_dtype)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_path.open("wb") as f:
            np.save(f, latent)
        tmp_path.replace(out_path)
        meta_path.write_text(json.dumps({
            "source": str(path),
            "shape": list(latent.shape),
            "dtype": "float16",
            "image_size": list(cfg.data.image_size),
            "camera_mode": cfg.data.camera_mode,
            "latent_temporal_stride": cfg.data.latent_temporal_stride,
        }, indent=2, sort_keys=True))
        count += 1
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute Wan VAE latents for cached LIBERO episodes.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", nargs="+", required=True)
    parser.add_argument("--latent-root", nargs="+", required=True)
    parser.add_argument("--checkpoint-dir", default="Wan2.2-TI2V-5B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    if len(args.data_root) != len(args.latent_root):
        raise ValueError("--data-root and --latent-root must have the same number of entries.")
    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)
    total = 0
    for data_root, latent_root in zip(args.data_root, args.latent_root):
        total += precompute_root(
            Path(data_root),
            Path(latent_root),
            config_path=Path(args.config),
            checkpoint_dir=args.checkpoint_dir,
            device=device,
            dtype=dtype,
            overwrite=args.overwrite,
            max_episodes=args.max_episodes,
        )
    print(f"Precomputed or found {total} latent episode files.")


if __name__ == "__main__":
    main()
