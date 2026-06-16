from __future__ import annotations

import argparse
import json
import logging
import sys
import os
import shutil
from contextlib import nullcontext
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import ConcatDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .config_io import load_config
from .data import CachedEpisodeDataset, collate_wam_adapter, find_statistics_file
from .model import WAMAdapter
from .normalization import ActionNormalizer


def _is_distributed() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def _setup_distributed(device_arg: str) -> tuple[torch.device, int, int, int]:
    if not _is_distributed():
        device = torch.device(device_arg)
        if device.type == "cuda":
            torch.cuda.set_device(device)
        return device, 0, 0, 1
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    return torch.device("cuda", local_rank), local_rank, rank, world_size


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _rank0(rank: int) -> bool:
    return rank == 0


def _unique_run_dir(output_dir: Path, run_name: str | None) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    base = run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    candidate = output_dir / base
    suffix = 1
    while candidate.exists():
        candidate = output_dir / f"{base}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True)
    return candidate


def _setup_logging(run_dir: Path, rank: int) -> logging.Logger:
    logger = logging.getLogger("wam_adapter.train")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | rank=%(rank)s | %(levelname)s | %(message)s")

    class RankFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            record.rank = rank
            return True

    log_path = run_dir / f"train_rank{rank}.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)
    file_handler.addFilter(RankFilter())
    logger.addHandler(file_handler)
    if rank == 0:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(fmt)
        stream_handler.addFilter(RankFilter())
        logger.addHandler(stream_handler)
    return logger


def _build_dataset(args: argparse.Namespace, cfg) -> ConcatDataset | CachedEpisodeDataset:
    latent_roots = args.latent_root or []
    if cfg.data.use_latent_cache and len(latent_roots) != len(args.data_root):
        raise ValueError(
            "When data.use_latent_cache=true, --latent-root must provide one latent directory per --data-root."
        )
    datasets = [
        CachedEpisodeDataset(
            root,
            horizon=cfg.action.horizon,
            video_frames=cfg.data.video_frames,
            image_size=cfg.data.image_size,
            camera_mode=cfg.data.camera_mode,
            window_mode=cfg.data.window_mode,
            random_window=cfg.data.random_window,
            latent_root=latent_roots[idx] if latent_roots else None,
            use_latent_cache=cfg.data.use_latent_cache,
            latent_temporal_stride=cfg.data.latent_temporal_stride,
            contact_sample_prob=cfg.data.contact_sample_prob,
            contact_radius=cfg.data.contact_radius,
            close_sample_weight=cfg.data.close_sample_weight,
            transition_sample_weight=cfg.data.transition_sample_weight,
            gripper_close_threshold=cfg.data.gripper_close_threshold,
            gripper_transition_threshold=cfg.data.gripper_transition_threshold,
        )
        for idx, root in enumerate(args.data_root)
    ]
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _find_statistics(paths: list[str]) -> list[Path]:
    out = []
    for path in paths:
        candidate = Path(path)
        if candidate.is_file():
            out.append(candidate)
        else:
            out.append(find_statistics_file(candidate))
    return out


def _reduce_metrics(metrics: dict[str, float], device: torch.device, world_size: int) -> dict[str, float]:
    if world_size == 1:
        return metrics
    keys = sorted(metrics)
    values = torch.tensor([metrics[k] for k in keys], dtype=torch.float32, device=device)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= world_size
    return {k: float(v.item()) for k, v in zip(keys, values)}


def _model_state(model: WAMAdapter | DistributedDataParallel) -> WAMAdapter:
    return model.module if isinstance(model, DistributedDataParallel) else model


def _save_training_checkpoint(
    path: Path,
    model: WAMAdapter | DistributedDataParallel,
    optimizer: torch.optim.Optimizer,
    global_step: int,
    micro_step: int,
    args: argparse.Namespace,
) -> None:
    raw_model = _model_state(model)
    payload = {
        "format": "wam_adapter_training_checkpoint_v1",
        "global_step": global_step,
        "micro_step": micro_step,
        "config": asdict(raw_model.config_obj),
        "state_dict": raw_model.state_dict(),
        "normalizer": raw_model.normalizer.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": vars(args),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _is_lora_param(name: str) -> bool:
    return ".lora_a." in name or ".lora_b." in name


def _is_backward_compatible_action_param(name: str) -> bool:
    return (
        name == "action_generator.horizon_embedding.weight"
        or name.startswith("action_generator.bc_continuous_head.")
        or name.startswith("action_generator.bc_gripper_head.")
    )


def _convert_state_for_lora_transfer(source: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], list[str], list[str]]:
    converted: dict[str, torch.Tensor] = {}
    consumed: set[str] = set()
    for key in target:
        if key in source:
            converted[key] = source[key]
            consumed.add(key)
            continue
        if ".base." in key:
            raw_key = key.replace(".base.", ".")
            if raw_key in source:
                converted[key] = source[raw_key]
                consumed.add(raw_key)

    missing = [key for key in target if key not in converted]
    unexpected = [key for key in source if key not in consumed and key not in target]
    return converted, missing, unexpected


def _load_resume(
    path: str,
    model: WAMAdapter,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int]:
    logger = logging.getLogger("wam_adapter.train")
    payload = torch.load(path, map_location=device)
    state = payload.get("state_dict")
    if state is None:
        raise ValueError(f"Checkpoint does not contain state_dict: {path}")
    target_state = model.state_dict()
    same_structure = set(state) == set(target_state)
    if same_structure:
        model.load_state_dict(state, strict=True)
        load_optimizer = True
        logger.info("loaded checkpoint with exact parameter structure")
    else:
        converted, missing, unexpected = _convert_state_for_lora_transfer(state, target_state)
        bad_missing = [key for key in missing if not _is_lora_param(key) and not _is_backward_compatible_action_param(key)]
        if bad_missing:
            raise RuntimeError(
                "Checkpoint transfer would leave non-LoRA parameters uninitialized. "
                f"Examples: {bad_missing[:10]}"
            )
        target_state.update(converted)
        model.load_state_dict(target_state, strict=True)
        load_optimizer = False
        if missing:
            logger.warning("Initialized new LoRA parameters not found in source checkpoint: %s", missing[:10])
        if unexpected:
            logger.warning("Ignored source-only checkpoint parameters after transfer: %s", unexpected[:10])
        logger.info("transferred checkpoint across model structure change; optimizer state will be reset")
    if "normalizer" in payload:
        model.normalizer = ActionNormalizer.load_state_dict(payload["normalizer"]).to(device, model.torch_dtype)
    if load_optimizer and "optimizer" in payload:
        try:
            optimizer.load_state_dict(payload["optimizer"])
        except Exception:
            logger.warning("Optimizer state mismatch, starting with fresh optimizer.")
    return int(payload.get("global_step", 0)), int(payload.get("micro_step", 0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WAM-Adapter.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", required=True, nargs="+", help="One or more directories of cached .npz/.pt episodes.")
    parser.add_argument("--latent-root", nargs="*", default=None, help="One or more directories containing *_latents.npy files.")
    parser.add_argument("--statistics", nargs="*", default=None, help="dataset_statistics*.json files or directories.")
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--output-dir", default="outputs/wam_adapter")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--resume", default=None, help="Training checkpoint to resume from.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-device", default="cpu", help="Device for the frozen T5 text encoder.")
    parser.add_argument("--steps", type=int, default=1000, help="Optimizer update steps.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-rank batch size.")
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    device, local_rank, rank, world_size = _setup_distributed(args.device)
    run_dir = _unique_run_dir(Path(args.output_dir), args.run_name) if _rank0(rank) else None
    if _is_distributed():
        obj = [str(run_dir) if run_dir is not None else ""]
        dist.broadcast_object_list(obj, src=0)
        run_dir = Path(obj[0])
    assert run_dir is not None
    # Redirect stdout to run_dir so logs are never overwritten across runs
    if _rank0(rank):
        sys.stdout = open(run_dir / "torchrun.log", "w")
        sys.stderr = open(run_dir / "torchrun_err.log", "w")
    logger = _setup_logging(run_dir, rank)
    metrics_path = run_dir / "metrics.jsonl"
    ckpt_dir = run_dir / "checkpoints"
    if _rank0(rank):
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config, run_dir / "config.yaml")
        (run_dir / "args.json").write_text(json.dumps(vars(args), indent=2, sort_keys=True))

    torch.manual_seed(args.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = load_config(args.config)
    dataset = _build_dataset(args, cfg)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        collate_fn=collate_wam_adapter,
        drop_last=True,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    logger.info("dataset_size=%s per_rank_batch=%s grad_accum=%s world_size=%s", len(dataset), args.batch_size, args.grad_accum, world_size)

    model = WAMAdapter.from_pretrained(
        cfg,
        checkpoint_dir=args.checkpoint_dir or cfg.world.checkpoint_dir,
        device=device,
        text_device=args.text_device,
        load_text_encoder=True,
        load_vae=not cfg.data.use_latent_cache,
    )
    if args.statistics:
        stats = _find_statistics(args.statistics)
        model.normalizer = ActionNormalizer.from_statistics_files(stats, device=device).to(device, model.torch_dtype)
        logger.info("loaded_action_statistics=%s", [str(p) for p in stats])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    start_step = 0
    micro_step = 0
    if args.resume:
        start_step, micro_step = _load_resume(args.resume, model, optimizer, device)
        logger.info("resumed checkpoint=%s global_step=%s micro_step=%s", args.resume, start_step, micro_step)

    ddp_model: WAMAdapter | DistributedDataParallel
    ddp_model = model
    if world_size > 1:
        ddp_model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    ddp_model.train()
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    progress = tqdm(total=args.steps, initial=start_step, desc="train", disable=not _rank0(rank))
    global_step = start_step
    accum_index = 0

    try:
        while global_step < args.steps:
            if sampler is not None and accum_index == 0:
                sampler.set_epoch(global_step)
            total_metrics: dict[str, float] | None = None
            for accum_index in range(args.grad_accum):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                sync_context = (
                    ddp_model.no_sync()
                    if isinstance(ddp_model, DistributedDataParallel) and accum_index < args.grad_accum - 1
                    else nullcontext()
                )
                with sync_context:
                    loss, metrics = ddp_model(batch)
                    (loss / args.grad_accum).backward()
                total_metrics = metrics
                micro_step += 1

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            reduced = _reduce_metrics(total_metrics or {}, device, world_size)
            if _rank0(rank) and global_step % args.log_every == 0:
                row: dict[str, Any] = {"step": global_step, "micro_step": micro_step, "lr": optimizer.param_groups[0]["lr"], **reduced}
                with metrics_path.open("a") as f:
                    f.write(json.dumps(row, sort_keys=True) + "\n")
                progress.set_postfix({k: f"{v:.4f}" for k, v in reduced.items()})

            if _rank0(rank) and args.save_every > 0 and global_step % args.save_every == 0:
                _save_training_checkpoint(ckpt_dir / f"checkpoint_step_{global_step}.pt", ddp_model, optimizer, global_step, micro_step, args)
                _save_training_checkpoint(ckpt_dir / "latest.pt", ddp_model, optimizer, global_step, micro_step, args)
                logger.info("saved checkpoint step=%s", global_step)
            progress.update(1)

        if _rank0(rank):
            _save_training_checkpoint(ckpt_dir / "checkpoint_final.pt", ddp_model, optimizer, global_step, micro_step, args)
            _save_training_checkpoint(ckpt_dir / "latest.pt", ddp_model, optimizer, global_step, micro_step, args)
            logger.info("training complete global_step=%s run_dir=%s", global_step, run_dir)
    finally:
        progress.close()
        _cleanup_distributed()


if __name__ == "__main__":
    main()
