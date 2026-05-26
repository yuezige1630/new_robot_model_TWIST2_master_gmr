#!/usr/bin/env python3
"""Convert recorded gensong_wheel motion files to the 19-DOF RL training layout."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Iterable, List

import numpy as np
import yaml


RL_DOF_NAMES = [
    "leg_low_joint",
    "leg_up_joint",
    "waist_low_joint",
    "waist_up_joint",
    "chest_joint",
    "arm1_left_joint",
    "arm2_left_joint",
    "arm3_left_joint",
    "arm4_left_joint",
    "wrist1_left_joint",
    "wrist2_left_joint",
    "wrist3_left_joint",
    "arm1_right_joint",
    "arm2_right_joint",
    "arm3_right_joint",
    "arm4_right_joint",
    "wrist1_right_joint",
    "wrist2_right_joint",
    "wrist3_right_joint",
]

# qpos order after the free root in assets/gensong_wheel/mjcf/gensong_wheel.xml.
FULL_DOF_INDEX = {
    "wheel_drive_left_joint": 0,
    "wheel_drive_right_joint": 1,
    "wheel_driven_left_joint": 2,
    "wheel_driven_right_joint": 3,
    "leg_low_joint": 4,
    "leg_up_joint": 5,
    "waist_low_joint": 6,
    "waist_up_joint": 7,
    "chest_joint": 8,
    "arm1_left_joint": 9,
    "arm2_left_joint": 10,
    "arm3_left_joint": 11,
    "arm4_left_joint": 12,
    "arm5_left_joint": 13,
    "wrist1_left_joint": 14,
    "wrist2_left_joint": 15,
    "wrist3_left_joint": 16,
    "arm1_right_joint": 27,
    "arm2_right_joint": 28,
    "arm3_right_joint": 29,
    "arm4_right_joint": 30,
    "arm5_right_joint": 31,
    "wrist1_right_joint": 32,
    "wrist2_right_joint": 33,
    "wrist3_right_joint": 34,
}
RL_DOF_INDICES = [FULL_DOF_INDEX[name] for name in RL_DOF_NAMES]


def _iter_inputs(paths: Iterable[Path]) -> List[Path]:
    files: List[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(path.glob("*.pkl")))
        else:
            files.append(path)
    return files


def _convert_dof_pos(dof_pos: np.ndarray, source: Path) -> np.ndarray:
    if dof_pos.ndim != 2:
        raise ValueError(f"{source}: dof_pos must be 2-D, got {dof_pos.shape}")
    if dof_pos.shape[1] == len(RL_DOF_NAMES):
        return dof_pos.astype(np.float64, copy=True)
    if dof_pos.shape[1] <= max(RL_DOF_INDICES):
        raise ValueError(
            f"{source}: expected full gensong dof_pos with at least {max(RL_DOF_INDICES) + 1} columns "
            f"or already-cropped {len(RL_DOF_NAMES)} columns, got {dof_pos.shape[1]}"
        )
    return dof_pos[:, RL_DOF_INDICES].astype(np.float64, copy=True)


def convert_file(source: Path, output_dir: Path, suffix: str) -> Path:
    with source.open("rb") as f:
        data = pickle.load(f)

    required = ["fps", "root_pos", "root_rot", "dof_pos", "local_body_pos", "link_body_list"]
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{source}: missing required motion keys: {missing}")

    converted = dict(data)
    converted["dof_pos"] = _convert_dof_pos(np.asarray(data["dof_pos"]), source)
    converted["rl_dof_names"] = RL_DOF_NAMES
    converted["source_dof_indices"] = RL_DOF_INDICES
    converted["source_file"] = str(source)

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{source.stem}{suffix}.pkl"
    with output.open("wb") as f:
        pickle.dump(converted, f)
    return output


def write_yaml(converted_files: List[Path], yaml_path: Path) -> None:
    if not converted_files:
        return
    root_path = converted_files[0].parent.resolve()
    motions = [
        {"file": path.name, "weight": 1.0, "description": "gensong_wheel 19-DOF teleop motion"}
        for path in converted_files
    ]
    with yaml_path.open("w") as f:
        yaml.safe_dump({"root_path": str(root_path), "motions": motions}, f, sort_keys=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Motion/session .pkl files or directories")
    parser.add_argument("--output_dir", type=Path, required=True, help="Directory for converted 19-DOF pkl files")
    parser.add_argument("--suffix", type=str, default="_rl", help="Suffix appended to converted file stems")
    parser.add_argument("--yaml", type=Path, default=None, help="Optional MotionLib yaml to write")
    args = parser.parse_args()

    converted = [convert_file(path, args.output_dir, args.suffix) for path in _iter_inputs(args.inputs)]
    if args.yaml is not None:
        write_yaml(converted, args.yaml)

    for path in converted:
        print(path)


if __name__ == "__main__":
    main()
