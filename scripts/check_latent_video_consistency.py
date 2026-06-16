from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from wan.configs import ti2v_5B
from wan.modules.model import WanModel
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae2_2 import Wan2_2_VAE
from wan.wam_adapter.data import CachedEpisodeDataset
from wan.wam_adapter.model import WAMAdapter, _parse_dtype


def _load_model(checkpoint: Path, wan_checkpoint_dir: str, device: torch.device, dtype: torch.dtype) -> WAMAdapter:
    wan_model = WanModel.from_pretrained(wan_checkpoint_dir).to(device=device, dtype=dtype)
    vae = Wan2_2_VAE(
        vae_pth=os.path.join(wan_checkpoint_dir, ti2v_5B.vae_checkpoint),
        device=device,
        dtype=dtype,
    )
    text_encoder = T5EncoderModel(
        text_len=512,
        dtype=ti2v_5B.t5_dtype,
        device=torch.device("cpu"),
        checkpoint_path=os.path.join(wan_checkpoint_dir, ti2v_5B.t5_checkpoint),
        tokenizer_path=os.path.join(wan_checkpoint_dir, ti2v_5B.t5_tokenizer),
    )
    model = WAMAdapter.load_checkpoint(
        checkpoint,
        wan_model=wan_model,
        vae=vae,
        text_encoder=text_encoder,
        device=device,
    )
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare cached latent input with online VAE video input.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--wan-checkpoint-dir", default="Wan2.2-TI2V-5B")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--latent-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = _parse_dtype(args.dtype)
    checkpoint = Path(args.checkpoint)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = _load_model(checkpoint, args.wan_checkpoint_dir, device, dtype)
    cfg = model.config_obj
    raw_ds = CachedEpisodeDataset(
        args.data_root,
        horizon=cfg.action.horizon,
        video_frames=cfg.data.video_frames,
        image_size=tuple(cfg.data.image_size),
        camera_mode=cfg.data.camera_mode,
        window_mode=cfg.data.window_mode,
        random_window=False,
        use_latent_cache=False,
    )
    latent_ds = CachedEpisodeDataset(
        args.data_root,
        horizon=cfg.action.horizon,
        video_frames=cfg.data.video_frames,
        image_size=tuple(cfg.data.image_size),
        camera_mode=cfg.data.camera_mode,
        window_mode=cfg.data.window_mode,
        random_window=False,
        latent_root=args.latent_root,
        use_latent_cache=True,
        latent_temporal_stride=cfg.data.latent_temporal_stride,
    )

    rows: list[dict] = []
    for idx in range(min(args.num_samples, len(raw_ds), len(latent_ds))):
        raw_item = raw_ds[idx]
        latent_item = latent_ds[idx]
        prompt = raw_item["prompt"]
        proprio = raw_item["proprio"].unsqueeze(0).to(device=device, dtype=torch.float32)
        video = raw_item["video"].unsqueeze(0).to(device=device, dtype=dtype)
        latents = latent_item["latents"].unsqueeze(0).to(device=device, dtype=dtype)
        seed = args.seed + idx
        with torch.no_grad():
            action_video = model.infer_action(
                video=video,
                prompt=prompt,
                proprio=proprio,
                num_inference_steps=20,
                seed=seed,
            )
            action_latent = model.infer_action(
                latents=latents,
                prompt=prompt,
                proprio=proprio,
                num_inference_steps=20,
                seed=seed,
            )
        diff = (action_video - action_latent).abs()
        rows.append(
            {
                "index": idx,
                "prompt": prompt,
                "max_abs": float(diff.max().item()),
                "mean_abs": float(diff.mean().item()),
                "per_dim_mean_abs": np.round(diff.squeeze(0).mean(dim=0).numpy(), 6).tolist(),
                "video_action_mean": np.round(action_video.squeeze(0).mean(dim=0).numpy(), 6).tolist(),
                "latent_action_mean": np.round(action_latent.squeeze(0).mean(dim=0).numpy(), 6).tolist(),
            }
        )

    summary = {
        "checkpoint": str(checkpoint),
        "data_root": str(args.data_root),
        "latent_root": str(args.latent_root),
        "num_samples": len(rows),
        "mean_abs_avg": float(np.mean([r["mean_abs"] for r in rows])) if rows else None,
        "max_abs_max": float(np.max([r["max_abs"] for r in rows])) if rows else None,
        "rows": rows,
    }
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
