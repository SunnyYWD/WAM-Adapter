from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from tqdm import tqdm


def _decode_text(value) -> str:
    arr = np.asarray(value)
    if arr.ndim > 0:
        value = arr.reshape(-1)[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _load_tfds_builder(oxe_dir: str):
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError("tensorflow-datasets is required for direct OXE conversion.") from exc
    if not hasattr(tfds, "builder_from_directory") or not hasattr(tfds, "as_numpy"):
        raise RuntimeError(
            "The imported tensorflow_datasets module does not expose builder_from_directory/as_numpy. "
            "This machine currently appears to shadow the real package with /home/yuwenda/tensorflow_datasets. "
            "Install or expose the real tensorflow-datasets package, or prepare .npz episode cache manually."
        )
    return tfds, tfds.builder_from_directory(oxe_dir)


def _episode_to_arrays(episode) -> dict[str, np.ndarray | str]:
    images = []
    wrist_images = []
    states = []
    actions = []
    prompt = ""

    for step in episode["steps"]:
        obs = step["observation"]
        images.append(np.asarray(obs["image"]))
        wrist_images.append(np.asarray(obs["wrist_image"]))
        states.append(np.asarray(obs.get("state", obs.get("joint_state"))))
        actions.append(np.asarray(step["action"]))
        if not prompt and "language_instruction" in step:
            prompt = _decode_text(step["language_instruction"])

    if not images:
        raise ValueError("Encountered an empty RLDS episode.")
    return {
        "image": np.stack(images, axis=0),
        "wrist_image": np.stack(wrist_images, axis=0),
        "state": np.stack(states, axis=0),
        "action": np.stack(actions, axis=0),
        "prompt": prompt,
    }


def convert_oxe_to_cache(oxe_dir: str, output_dir: str, max_episodes: int | None = None) -> int:
    tfds, builder = _load_tfds_builder(oxe_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = builder.as_dataset(split="train", shuffle_files=False)
    count = 0
    for episode in tqdm(tfds.as_numpy(dataset), desc=f"convert {Path(oxe_dir).name}"):
        item = _episode_to_arrays(episode)
        np.savez_compressed(
            output / f"episode_{count:06d}.npz",
            image=item["image"],
            wrist_image=item["wrist_image"],
            state=item["state"],
            action=item["action"],
            prompt=item["prompt"],
        )
        count += 1
        if max_episodes is not None and count >= max_episodes:
            break
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert LIBERO OXE tfrecords to WAM-Adapter episode cache.")
    parser.add_argument("--oxe-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    count = convert_oxe_to_cache(args.oxe_dir, args.output_dir, args.max_episodes)
    print(f"Wrote {count} cached episodes to {args.output_dir}")


if __name__ == "__main__":
    main()
