#!/usr/bin/env python
"""LIBERO evaluation script for WAM-Adapter.

Usage:
    python experiments/libero/eval_libero.py \
        --checkpoint outputs/wam_adapter_smoke/smoke_xxx/checkpoints/latest.pt \
        --task_suite libero_spatial \
        --task_id 0 \
        --num_trials 50 \
        --output_dir results/libero

Key differences from FastWAM eval:
    - Uses WAM-Adapter's infer_action(video=...) API (single backbone pass)
    - Action horizon = 8 (configurable), replan_steps = 4
    - Observation: 2 cameras concatenated to [256, 512], VAE-encoded on the fly
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

# Fix LIBERO torch.load compatibility with PyTorch >= 2.6
# LIBERO init_states contain numpy objects; patch torch.load to use weights_only=False
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

# Ensure the WAM-Adapter root is on sys.path
_project_root = Path(__file__).resolve().parents[2]
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))


# ---------------------------------------------------------------------------
# Constants (matching FastWAM's libero_utils.py)
# ---------------------------------------------------------------------------

LIBERO_ENV_RESOLUTION = 256        # Render resolution for each camera
DEFAULT_PROMPT_TEMPLATE = (
    "A video recorded from a robot's point of view "
    "executing the following instruction: {task}"
)

# LIBERO task suite default max_steps
TASK_SUITE_MAX_STEPS: dict[str, int] = {
    "libero_spatial": 400,
    "libero_object": 400,
    "libero_goal": 400,
    "libero_10": 700,
    "libero_90": 700,
}

# Default eval parameters (mirrors FastWAM's sim_libero.yaml)
DEFAULT_REPLAN_STEPS = 4          # Execute N actions per chunk before replanning
DEFAULT_NUM_STEPS_WAIT = 30       # Warmup steps with dummy action
DEFAULT_BINARIZE_GRIPPER = True
DEFAULT_NUM_INFERENCE_STEPS = 20  # Flow-matching denoising steps


# ---------------------------------------------------------------------------
# Environment helpers
# ---------------------------------------------------------------------------

def _get_libero_path(subfolder: str) -> Path:
    """Resolve a LIBERO asset directory relative to the installed package."""
    import libero.libero
    root = Path(libero.libero.__file__).resolve().parent
    return root / subfolder


def get_libero_env(task, resolution: int = 256, seed: int = 42):
    """Create a LIBERO OffScreenRenderEnv for a single task instance."""
    from libero.libero.envs import OffScreenRenderEnv

    task_bddl_file = (
        Path(_get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": str(task_bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task.language


# ---------------------------------------------------------------------------
# Observation processing (mirrors FastWAM's _obs_to_model_input / get_libero_image)
# ---------------------------------------------------------------------------

def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to axis-angle representation (3D)."""
    w, x, y, z = quat[0], quat[1], quat[2], quat[3]
    w = np.clip(w, -1.0, 1.0)
    den = np.sqrt(1.0 - w * w) + 1e-8
    if den > 1e-6:
        theta = 2.0 * np.arccos(w)
        return np.array([x / den, y / den, z / den]) * theta
    else:
        return np.zeros(3, dtype=np.float32)


def _extract_proprio(obs: dict) -> np.ndarray:
    """Extract 8D proprioceptive state: 3 pos + 3 axis-angle + 2 gripper."""
    eef_pos = obs["robot0_eef_pos"].astype(np.float32)
    eef_quat = obs["robot0_eef_quat"].astype(np.float32)
    eef_aa = _quat2axisangle(eef_quat).astype(np.float32)
    gripper = obs["robot0_gripper_qpos"].astype(np.float32)
    return np.concatenate([eef_pos, eef_aa, gripper], axis=-1)  # shape [8]


def _obs_to_model_frame(obs: dict, normalize: bool = True) -> np.ndarray:
    """Convert a LIBERO observation into one concatenated model frame [3,H,2W]."""
    agentview = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    concatenated = np.concatenate([agentview, wrist], axis=1)
    if normalize:
        frame = (concatenated.astype(np.float32) / 127.5) - 1.0
    else:
        frame = concatenated.astype(np.float32) / 255.0
    return np.transpose(frame, (2, 0, 1))


def _frames_to_model_video(frames: list[np.ndarray], video_frames: int) -> np.ndarray:
    if not frames:
        raise ValueError("frames must not be empty")
    selected = list(frames[-video_frames:])
    while len(selected) < video_frames:
        selected.insert(0, selected[0])
    return np.stack(selected, axis=1)


def _process_observation(obs: dict, history_frames: list[np.ndarray], video_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Convert LIBERO observation history into model-ready (image, proprio) tensors.

    Returns:
        image:   np.ndarray [3,T,256,512]  (history video, pixels in [-1, 1])
        proprio: np.ndarray [1, 8]             (raw / un-normalized 8D state)
    """
    image = _frames_to_model_video(history_frames, video_frames)
    proprio = _extract_proprio(obs)
    return image, proprio


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Action post-processing
# ---------------------------------------------------------------------------

def _denormalize_and_convert_action(
    action: np.ndarray,
    binarize_gripper: bool = True,
) -> np.ndarray:
    """Convert model output (normalized) to LIBERO environment format.

    The model outputs actions in [-1, 1] after normalizer.  The action layout
    follows the WAM-Adapter convention: [dx, dy, dz, dax, day, daz, gripper]
    where gripper is a scalar.

    LIBERO expects:
        - eef delta: [dx, dy, dz]         in robot frame
        - rotation:  [dax, day, daz]      axis-angle delta
        - gripper:   [-1 (open), +1 (close)]

    By default the normalizer is loaded from the checkpoint, so `infer_action`
    returns already unnormalized values. LIBERO OXE stores the final gripper
    dimension in the RLDS/OpenVLA convention: 0 = close, 1 = open. The LIBERO
    environment expects -1 = open, +1 = close, so convert [0, 1] -> [-1, 1]
    and then invert the sign before env.step().
    """
    action = np.asarray(action, dtype=np.float32)
    action = action.copy()
    action[..., :6] = np.clip(action[..., :6], -1.0, 1.0)
    action[..., -1] = np.clip(action[..., -1], 0.0, 1.0)
    action[..., -1] = action[..., -1] * 2.0 - 1.0
    action[..., -1] = action[..., -1] * -1.0
    if binarize_gripper:
        action[..., -1] = np.sign(action[..., -1])
    else:
        action[..., -1] = np.clip(action[..., -1], -1.0, 1.0)
    return action


# ---------------------------------------------------------------------------
# Episode runner
# ---------------------------------------------------------------------------

def run_single_episode(
    model,
    normalizer,
    env,
    task_description: str,
    initial_state: dict,
    *,
    max_steps: int = 400,
    num_steps_wait: int = 30,
    replan_steps: int = 4,
    action_horizon: int = 8,
    binarize_gripper: bool = True,
    num_inference_steps: int = 20,
    device: torch.device = torch.device("cuda"),
    dtype: torch.dtype = torch.bfloat16,
    video_path: str | None = None,
    action_trace_path: str | None = None,
) -> dict:
    """Run one LIBERO episode and return outcome."""
    import imageio

    frames_for_video: list[np.ndarray] = [] if video_path else []

    obs = env.reset()
    env.set_init_state(initial_state)
    video_frames = int(model.config_obj.data.video_frames)
    history_frames: deque[np.ndarray] = deque(maxlen=video_frames)
    history_frames.append(_obs_to_model_frame(obs))
    pending_actions: list[np.ndarray] = []
    action_trace: list[dict[str, Any]] = []

    done = False
    step_count = 0
    success = False

    for t in range(max_steps + num_steps_wait):
        if done:
            break

        if t < num_steps_wait:
            # Warmup: dummy action (do nothing)
            action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            obs, _, done, _ = env.step(action)
            history_frames.append(_obs_to_model_frame(obs))
            step_count += 1
            continue

        # ---- Replan when pending actions are exhausted ------------------
        if len(pending_actions) == 0:
            try:
                # Process observation history. Training uses history windows
                # ending at the action start, so eval must do the same.
                image, proprio = _process_observation(obs, list(history_frames), video_frames)
                image_t = torch.from_numpy(image).unsqueeze(0).to(device=device, dtype=dtype)  # [1,3,T,H,W]
                proprio_t = torch.from_numpy(proprio).unsqueeze(0).to(device=device, dtype=torch.float32)  # [1,8]

                # Predict action chunk
                action_chunk = model.infer_action(
                    video=image_t,
                    prompt=task_description,
                    proprio=proprio_t,
                    num_inference_steps=num_inference_steps,
                )  # [1, horizon, 7]
                action_chunk = action_chunk.squeeze(0).cpu().numpy()  # [horizon, 7]
                raw_action_chunk = action_chunk.copy()

                # Denormalize and convert
                action_chunk = _denormalize_and_convert_action(
                    action_chunk, binarize_gripper=binarize_gripper
                )

                if action_trace_path:
                    action_trace.append({
                        "env_step": int(t),
                        "raw_chunk": raw_action_chunk.tolist(),
                        "exec_chunk": action_chunk.tolist(),
                    })

                # Take first replan_steps actions as pending
                pending_actions = [action_chunk[i] for i in range(min(replan_steps, action_chunk.shape[0]))]

            except Exception:
                print(f"[ERROR] Inference failed at step {t}:")
                traceback.print_exc()
                break

        # ---- Execute one action -------------------------------------------
        action = pending_actions.pop(0)
        obs, _, done, _ = env.step(action)
        history_frames.append(_obs_to_model_frame(obs))
        step_count += 1

        if video_path:
            # LIBERO renders to agentview; capture for video
            frames_for_video.append(
                np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            )

    # Determine success
    success = bool(done) and step_count > 0

    # Save rollout video
    if video_path and frames_for_video:
        os.makedirs(os.path.dirname(video_path), exist_ok=True)
        imageio.mimsave(video_path, frames_for_video, fps=24)
    if action_trace_path:
        trace_payload = {
            "success": success,
            "steps": step_count,
            "binarize_gripper": binarize_gripper,
            "chunks": action_trace,
        }
        _write_json_atomic(Path(action_trace_path), trace_payload)

    return {
        "success": success,
        "steps": step_count,
    }


# ---------------------------------------------------------------------------
# Main eval entry point
# ---------------------------------------------------------------------------

def evaluate_task(
    model,
    normalizer,
    task_suite_name: str,
    task_id: int,
    *,
    num_trials: int = 50,
    max_steps: int = 400,
    num_steps_wait: int = 30,
    replan_steps: int = 4,
    action_horizon: int = 8,
    binarize_gripper: bool = True,
    num_inference_steps: int = 20,
    output_dir: str = "results/libero",
    save_videos: bool = True,
    save_action_traces: bool = False,
    seed: int = 42,
    device: torch.device = torch.device("cuda"),
    dtype: torch.dtype = torch.bfloat16,
    gpu_id: int = 0,
) -> dict:
    """Evaluate a single LIBERO task across multiple trials."""
    from libero.libero import benchmark

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[task_suite_name]()
    task = task_suite.get_task(task_id)
    initial_states = task_suite.get_task_init_states(task_id)

    # Cycle initial states if fewer than num_trials
    if len(initial_states) < num_trials:
        initial_states = initial_states * (num_trials // len(initial_states) + 1)
    initial_states = initial_states[:num_trials]

    print(f"\n{'='*60}")
    print(f"Task: {task_suite_name} #{task_id}")
    print(f"Description: {task.language}")
    print(f"Trials: {num_trials}  |  Max steps: {max_steps}  |  Replan: {replan_steps}")
    print(f"Action horizon: {action_horizon}  |  Inference steps: {num_inference_steps}")
    print(f"{'='*60}\n")

    successes: list[int] = []
    failures: list[int] = []
    start_time = time.time()
    result_path = Path(output_dir) / task_suite_name / f"gpu{gpu_id}_task{task_id}_results.json"

    for trial in range(num_trials):
        env, task_desc = get_libero_env(task, resolution=LIBERO_ENV_RESOLUTION, seed=seed + trial)
        prompt = DEFAULT_PROMPT_TEMPLATE.format(task=task_desc)

        video_path = None
        if save_videos:
            video_path = os.path.join(
                output_dir, task_suite_name, "videos",
                f"task{task_id}_trial{trial:03d}.mp4",
            )
        action_trace_path = None
        if save_action_traces:
            action_trace_path = os.path.join(
                output_dir, task_suite_name, "action_traces",
                f"task{task_id}_trial{trial:03d}.json",
            )

        result = run_single_episode(
            model=model,
            normalizer=normalizer,
            env=env,
            task_description=prompt,
            initial_state=initial_states[trial],
            max_steps=max_steps,
            num_steps_wait=num_steps_wait,
            replan_steps=replan_steps,
            action_horizon=action_horizon,
            binarize_gripper=binarize_gripper,
            num_inference_steps=num_inference_steps,
            device=device,
            dtype=dtype,
            video_path=video_path,
            action_trace_path=action_trace_path,
        )

        env.close()
        status = "✓ SUCCESS" if result["success"] else "✗ FAIL"
        print(f"  Trial {trial+1:3d}/{num_trials}: {status}  ({result['steps']} steps)")
        if result["success"]:
            successes.append(trial)
        else:
            failures.append(trial)
        partial = {
            "task_suite": task_suite_name,
            "task_id": task_id,
            "task_description": task.language,
            "successes": len(successes),
            "total_episodes": trial + 1,
            "requested_episodes": num_trials,
            "gpu_id": gpu_id,
            "success_episodes": successes,
            "failure_episodes": failures,
            "complete": False,
            "start_time": datetime.now().isoformat(),
            "duration": time.time() - start_time,
        }
        _write_json_atomic(result_path, partial)

    duration = time.time() - start_time
    print(f"\n  Success: {len(successes)}/{num_trials}  ({100*len(successes)/num_trials:.1f}%)  [{duration:.1f}s]\n")

    return {
        "task_suite": task_suite_name,
        "task_id": task_id,
        "task_description": task.language,
        "successes": len(successes),
        "total_episodes": num_trials,
        "gpu_id": gpu_id,
        "success_episodes": successes,
        "failure_episodes": failures,
        "complete": True,
        "start_time": datetime.now().isoformat(),
        "duration": duration,
    }


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="WAM-Adapter LIBERO Evaluation")
    # Required
    p.add_argument("--checkpoint", required=True, help="Path to WAM-Adapter .pt checkpoint")
    p.add_argument("--wan-checkpoint-dir", default="Wan2.2-TI2V-5B",
                   help="Path to Wan2.2 model weights")
    # Task selection
    p.add_argument("--task_suite", default="libero_spatial",
                   choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"])
    p.add_argument("--task_id", type=int, default=0, help="Task id within the suite (0-9)")
    # Eval params
    p.add_argument("--num_trials", type=int, default=50)
    p.add_argument("--max_steps", type=int, default=None,
                   help="Max env steps (auto-detect if unset)")
    p.add_argument("--num_steps_wait", type=int, default=DEFAULT_NUM_STEPS_WAIT)
    p.add_argument("--replan_steps", type=int, default=DEFAULT_REPLAN_STEPS)
    p.add_argument("--action_horizon", type=int, default=8)
    p.add_argument("--binarize_gripper", type=lambda x: x.lower() in {"1", "true", "yes"},
                   default=DEFAULT_BINARIZE_GRIPPER)
    p.add_argument("--num_inference_steps", type=int, default=DEFAULT_NUM_INFERENCE_STEPS)
    # Output
    p.add_argument("--output_dir", default="results/libero")
    p.add_argument("--no_videos", action="store_true", help="Skip saving rollout videos")
    p.add_argument("--save_action_traces", action="store_true", help="Save raw and executed action chunks for each trial.")
    # Hardware
    p.add_argument("--device", default="cuda")
    p.add_argument("--vae_device", default=None, help="Device for VAE encoding; use cpu to reduce GPU memory during eval.")
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", default="bfloat16", choices=["float16", "bfloat16", "float32"])
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Resolve max_steps per suite
    max_steps = args.max_steps or TASK_SUITE_MAX_STEPS.get(args.task_suite, 400)

    # CUDA_VISIBLE_DEVICES already handles GPU selection; always use cuda:0
    device = torch.device("cuda:0" if args.device == "cuda" else args.device)
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]
    vae_device = torch.device(args.vae_device or device)
    vae_dtype = torch.float32 if vae_device.type == "cpu" else dtype

    # ---- Load model ---------------------------------------------------------
    print(f"\nLoading WAM-Adapter checkpoint: {args.checkpoint}")
    print(f"  Wan2.2 weights: {args.wan_checkpoint_dir}")
    print(f"  Device: {device}  |  dtype: {dtype}  |  VAE device: {vae_device}")

    from wan.modules.model import WanModel
    from wan.modules.t5 import T5EncoderModel
    from wan.modules.vae2_2 import Wan2_2_VAE
    from wan.configs import ti2v_5B
    from wan.wam_adapter.model import WAMAdapter

    wan_model = WanModel.from_pretrained(args.wan_checkpoint_dir).to(device=device, dtype=dtype)
    vae = Wan2_2_VAE(
        vae_pth=os.path.join(args.wan_checkpoint_dir, ti2v_5B.vae_checkpoint),
        device=vae_device,
        dtype=vae_dtype,
    )
    text_encoder = T5EncoderModel(
        text_len=ti2v_5B.text_len,
        dtype=ti2v_5B.t5_dtype,
        device=torch.device("cpu"),  # T5 on CPU to save GPU memory
        checkpoint_path=os.path.join(args.wan_checkpoint_dir, ti2v_5B.t5_checkpoint),
        tokenizer_path=os.path.join(args.wan_checkpoint_dir, ti2v_5B.t5_tokenizer),
    )

    model = WAMAdapter.load_checkpoint(
        args.checkpoint,
        wan_model=wan_model,
        vae=vae,
        text_encoder=text_encoder,
        device=device,
    )
    model.eval()
    normalizer = model.normalizer

    print(f"  Model loaded.  Action dim: {model.config_obj.action.dim}   Horizon: {model.config_obj.action.horizon}")
    print(f"  Normalizer type: q01/q99  (dim={normalizer.q01.shape[0]})")

    # ---- Evaluate -----------------------------------------------------------
    result = evaluate_task(
        model=model,
        normalizer=normalizer,
        task_suite_name=args.task_suite,
        task_id=args.task_id,
        num_trials=args.num_trials,
        max_steps=max_steps,
        num_steps_wait=args.num_steps_wait,
        replan_steps=args.replan_steps,
        action_horizon=args.action_horizon,
        binarize_gripper=args.binarize_gripper,
        num_inference_steps=args.num_inference_steps,
        output_dir=args.output_dir,
        save_videos=not args.no_videos,
        save_action_traces=args.save_action_traces,
        seed=args.seed,
        device=device,
        dtype=dtype,
        gpu_id=args.gpu_id,
    )

    # ---- Save results -------------------------------------------------------
    result_dir = Path(args.output_dir) / args.task_suite
    result_dir.mkdir(parents=True, exist_ok=True)
    result_path = result_dir / f"gpu{args.gpu_id}_task{args.task_id}_results.json"
    _write_json_atomic(result_path, result)
    print(f"Results saved to {result_path}")


if __name__ == "__main__":
    main()
