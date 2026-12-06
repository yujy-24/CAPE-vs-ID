"""Convert openvla/modified_libero_rlds into the four per-suite LeRobot datasets
expected by the official V-JEPA-Policy pipeline (docs/training.md#libero):
    libero_object_no_noops_1.0.0_lerobot/  libero_goal_no_noops_1.0.0_lerobot/
    libero_spatial_no_noops_1.0.0_lerobot/ libero_10_no_noops_1.0.0_lerobot/

Per-suite rewrite of openpi's examples/libero/convert_libero_data_to_lerobot.py
(log entry 二十四; only REPO_NAME handling and resume logic differ).
Usage: python convert_rlds_to_lerobot.py --rlds_dir <dir> --out_dir <dir>
"""
import argparse
import os
import shutil

RAW_SUITES = [
    "libero_10_no_noops",
    "libero_goal_no_noops",
    "libero_object_no_noops",
    "libero_spatial_no_noops",
]


def convert_one(raw_dataset_name: str, rlds_dir: str, out_dir: str) -> None:
    import tensorflow_datasets as tfds
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out_name = f"{raw_dataset_name}_1.0.0_lerobot"
    out_path = os.path.join(out_dir, out_name)
    if os.path.isfile(os.path.join(out_path, ".conversion_done")):
        n_eps = sum(1 for _ in open(os.path.join(out_path, "meta", "episodes.jsonl")))
        print(f"[skip] {out_name} already converted ({n_eps} episodes)")
        return
    if os.path.isdir(out_path):
        try:
            shutil.rmtree(out_path)  # unfinished partial from an interrupted run
        except OSError:
            # Windows AV/indexer can hold a transient handle on the dir itself
            # after rmtree emptied it; an empty husk is safe to reuse.
            leftover = [f for _, dirs, files in os.walk(out_path) for f in dirs + files]
            if leftover:
                raise

    dataset = LeRobotDataset.create(
        repo_id=out_name,
        root=out_path,
        robot_type="panda",
        fps=10,
        features={
            "observation.images.image": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "observation.images.wrist_image": {"dtype": "video", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "action": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
        image_writer_threads=8,
        image_writer_processes=2,
    )
    raw = tfds.load(raw_dataset_name, data_dir=rlds_dir, split="train")
    n = 0
    for episode in raw:
        for step in episode["steps"].as_numpy_iterator():
            dataset.add_frame(
                {
                    "observation.images.image": step["observation"]["image"],
                    "observation.images.wrist_image": step["observation"]["wrist_image"],
                    "observation.state": step["observation"]["state"],
                    "action": step["action"],
                },
                task=step["language_instruction"].decode(),
            )
        dataset.save_episode()
        n += 1
        print(f"  {raw_dataset_name}: episode {n}", flush=True)
    print(f"[done] {out_name}: {n} episodes -> {out_path}")
    from pathlib import Path
    Path(out_path, ".conversion_done").touch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlds_dir", required=True, help="dir containing the four RAW_SUITES subdirs")
    ap.add_argument("--out_dir", required=True, help="LIBERO_DATA_ROOT for the official pipeline")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    for suite in RAW_SUITES:
        convert_one(suite, args.rlds_dir, args.out_dir)
    print("ALL_DONE")
