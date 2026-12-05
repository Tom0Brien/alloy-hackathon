"""State/action demonstrations with explicit episode boundaries and source labels."""

import json
from pathlib import Path

import numpy as np

from so101.recording import JOINTS


class Episodes:
    def __init__(self, directory, metadata):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.metadata = metadata
        self.rows = None
        self.files = []
        self.discarded = 0

    def start(self, source):
        if self.rows is not None:
            raise ValueError("finish or discard the current episode before starting another")
        self.source = source
        self.rows = []

    def add(self, state, action, cube, sim_t, wall_t):
        if self.rows is None:
            return
        values = np.asarray([*state, *action, *cube, sim_t, wall_t], dtype=np.float64)
        if values.shape != (17,) or not np.isfinite(values).all():
            raise ValueError("episode sample must contain finite state, action, object pose, and times")
        self.rows.append(values)

    def finish(self, save=False):
        if self.rows is None:
            return None
        rows, self.rows = self.rows, None
        if not save or len(rows) < 2:
            self.discarded += 1
            return None
        data = np.stack(rows)
        path = self.directory / f"episode-{len(self.files):04d}.npz"
        metadata = {
            **self.metadata,
            "format": "alloy-so101-demo-v1",
            "source": self.source,
            "joint_order": list(JOINTS),
            "state_units": "radians",
            "action_units": "radians",
            "action_semantics": "absolute position target applied after observation.state",
            "observation": "measured joints and cube world position before action",
            "success": "unlabelled; operator saved, task success is not inferred",
        }
        with path.open("xb") as file:
            np.savez_compressed(
                file,
                state=data[:, :6].astype("float32"),
                action=data[:, 6:12].astype("float32"),
                cube_position=data[:, 12:15].astype("float32"),
                sim_time=data[:, 15],
                wall_time=data[:, 16],
                metadata=np.asarray(json.dumps(metadata)),
            )
        self.files.append(path)
        return path


def load_episode(path):
    with np.load(path, allow_pickle=False) as file:
        data = {key: file[key] for key in file.files}
    metadata = json.loads(str(data["metadata"]))
    n = len(data["state"])
    if metadata.get("format") != "alloy-so101-demo-v1" or n < 2:
        raise ValueError("invalid episode format or empty episode")
    for key, shape in (
        ("state", (n, 6)),
        ("action", (n, 6)),
        ("cube_position", (n, 3)),
        ("sim_time", (n,)),
        ("wall_time", (n,)),
    ):
        if data[key].shape != shape or not np.isfinite(data[key]).all():
            raise ValueError(f"invalid {key}")
    if not (np.diff(data["sim_time"]) > 0).all() or not (np.diff(data["wall_time"]) > 0).all():
        raise ValueError("episode clocks must increase")
    return data, metadata
