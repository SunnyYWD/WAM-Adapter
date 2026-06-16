from __future__ import annotations

import argparse
from pathlib import Path

import torch

from wan.modules.model import WanModel
from wan.modules.t5 import T5EncoderModel
from wan.modules.vae2_2 import Wan2_2_VAE
from wan.configs import ti2v_5B

from .model import WAMAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WAM-Adapter action inference from precomputed latents.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--wan-checkpoint-dir", default="Wan2.2-TI2V-5B")
    parser.add_argument("--latents", required=True, help="Torch tensor [B,48,T,H,W].")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    wan_model = WanModel.from_pretrained(args.wan_checkpoint_dir).to(device=device, dtype=torch.bfloat16)
    vae = Wan2_2_VAE(
        vae_pth=str(Path(args.wan_checkpoint_dir) / ti2v_5B.vae_checkpoint),
        device=device,
        dtype=torch.bfloat16,
    )
    text_encoder = T5EncoderModel(
        text_len=ti2v_5B.text_len,
        dtype=ti2v_5B.t5_dtype,
        device=device,
        checkpoint_path=str(Path(args.wan_checkpoint_dir) / ti2v_5B.t5_checkpoint),
        tokenizer_path=str(Path(args.wan_checkpoint_dir) / ti2v_5B.t5_tokenizer),
    )
    model = WAMAdapter.load_checkpoint(
        args.checkpoint,
        wan_model=wan_model,
        vae=vae,
        text_encoder=text_encoder,
        device=device,
    )
    latents = torch.load(args.latents, map_location="cpu")
    actions = model.infer_action(latents=latents, prompt=args.prompt)
    print(actions)


if __name__ == "__main__":
    main()

