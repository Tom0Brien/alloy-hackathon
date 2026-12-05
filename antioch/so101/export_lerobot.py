"""Export saved simulated demonstrations into a local LeRobot dataset; never uploads."""

import argparse
import json
from pathlib import Path

import numpy as np

from so101.episodes import load_episode
from so101.recording import JOINTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, nargs="+")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/alloy-so101")
    parser.add_argument("--task", required=True)
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args()
    if args.root.exists():
        parser.error("choose a new --root; existing datasets are never overwritten")
    episodes = [load_episode(path) for path in args.episodes]
    first = episodes[0][1]
    for data, metadata in episodes:
        if metadata["source"] == "synthetic" and not args.allow_synthetic:
            parser.error("synthetic probes need --allow-synthetic and must stay separate from demonstrations")
        for key in ("asset", "version", "fps", "joint_order", "state_units", "action_units", "source"):
            if metadata[key] != first[key]:
                parser.error(f"incompatible {key}; export different conventions/sources separately")
        if not np.allclose(np.diff(data["sim_time"]), 1 / metadata["fps"], atol=1e-6):
            parser.error("nonuniform simulation sampling; inspect the episode before training")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.root,
        fps=first["fps"],
        robot_type="so101_sim",
        use_videos=False,
        video_backend="pyav",
        features={
            "observation.state": {
                "dtype": "float32",
                "shape": (9,),
                "names": [*JOINTS, "cube_x_m", "cube_y_m", "cube_z_m"],
            },
            "action": {"dtype": "float32", "shape": (6,), "names": list(JOINTS)},
        },
    )
    try:
        for data, _ in episodes:
            for i in range(len(data["state"])):
                dataset.add_frame(
                    {
                        "observation.state": np.concatenate([data["state"][i], data["cube_position"][i]]),
                        "action": data["action"][i],
                        "task": args.task,
                    }
                )
            dataset.save_episode()
    finally:
        dataset.finalize()
    (args.root / "alloy-provenance.json").write_text(
        json.dumps(
            {
                "episodes": [
                    {"file": str(path), "metadata": metadata}
                    for path, (_, metadata) in zip(args.episodes, episodes, strict=True)
                ],
                "note": "State-based simulation dataset; privileged cube pose; no RGB or physical follower data.",
            },
            indent=2,
        )
    )
    print(f"Saved {len(episodes)} episodes to {args.root}. Nothing uploaded.")


if __name__ == "__main__":
    main()
