"""Build a LeRobot dataset from the intermediate RLBench joint export format.

Expected input layout (produced by `examples/rlbench/export_rlbench_split.py`):

<input_dir>/
  <split>/
    <task>/
      episode0/
        state.npy
        actions.npy
        phase_before_action.npy
        phase_after_action.npy
        meta.json
        effective_index.npz  # effective_v2 exports only

This script writes a LeRobot dataset that can be consumed by the OpenPI
training pipeline. The vector layout is the 16D left-first joint-control layout:

    [left_joint_positions(7), left_gripper_open(1),
     right_joint_positions(7), right_gripper_open(1)]

Each written frame keeps the images, measured state, and action of the same
source transition. The builder audits the full timeline before optional idle
compression. The fps sets logical row timestamps without resampling physics_step gaps.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import tempfile
from typing import Literal

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np
from PIL import Image
import tyro

from openpi.shared import rlbench_timing
from openpi.training import config as train_config
from openpi.training import oracle_phase_sidecar as oracle

IMAGE_FEATURES = {
    "front_rgb": {
        "dtype": "image",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "wrist_left_rgb": {
        "dtype": "image",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
    "wrist_right_rgb": {
        "dtype": "image",
        "shape": (256, 256, 3),
        "names": ["height", "width", "channel"],
    },
}

JOINT16_DIM_NAMES = [
    "left_joint_0",
    "left_joint_1",
    "left_joint_2",
    "left_joint_3",
    "left_joint_4",
    "left_joint_5",
    "left_joint_6",
    "left_gripper_open",
    "right_joint_0",
    "right_joint_1",
    "right_joint_2",
    "right_joint_3",
    "right_joint_4",
    "right_joint_5",
    "right_joint_6",
    "right_gripper_open",
]

VECTOR_FEATURES = {
    "state": {
        "dtype": "float32",
        "shape": (16,),
        "names": [JOINT16_DIM_NAMES],
    },
    "actions": {
        "dtype": "float32",
        "shape": (16,),
        "names": [JOINT16_DIM_NAMES],
    },
}

JOINT16_GRIPPER_IDXS = (7, 15)
JOINT16_JOINT_IDXS = np.r_[0:7, 8:15]
GRIPPER_VALUE_ATOL = 1e-5
RAW_ACTION_SEMANTICS = "executed_joint_target_commanded_gripper"
EFFECTIVE_ACTION_SEMANTICS = "executed_joint_target_commanded_gripper_effective_v2"


def load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if array.shape != (256, 256, 3):
        raise ValueError(f"Expected image shape (256, 256, 3), got {array.shape} for {path}")
    return array


def sorted_episode_dirs(split_dir: Path) -> list[Path]:
    # The oracle sidecar uses this same lexical order to recover episode_index.
    return sorted(
        [path for path in split_dir.glob("*/*") if path.is_dir()],
        key=lambda path: (path.parent.name, path.name),
    )


def validate_export_semantics(episode_dirs: list[Path]) -> str:
    """Reject mixed or obsolete exports before creating the output repository."""
    semantics = {
        json.loads((episode_dir / "meta.json").read_text()).get("action_semantics") for episode_dir in episode_dirs
    }
    if len(semantics) != 1:
        raise ValueError(f"Cannot mix action_semantics in one LeRobot repository: {semantics}")
    action_semantics = semantics.pop()
    if action_semantics not in (RAW_ACTION_SEMANTICS, EFFECTIVE_ACTION_SEMANTICS):
        raise ValueError(f"Unsupported action_semantics: {action_semantics!r}; regenerate the export")
    return action_semantics


def validate_effective_index(episode_dir: Path, metadata: dict, num_frames: int) -> None:
    """Check the effective node count and timing without expanding physical gaps."""
    num_nodes = num_frames + 1
    if metadata.get("num_transitions") != num_frames or metadata.get("num_observations") != num_nodes:
        raise ValueError(f"Effective export must have {num_frames} transitions and {num_nodes} nodes: {episode_dir}")
    index_file = metadata.get("effective_index_file")
    if not index_file:
        raise ValueError(f"Missing effective_index_file in {episode_dir / 'meta.json'}")
    with np.load(episode_dir / index_file, allow_pickle=False) as index:
        for key in ("raw_observation_row", "raw_command_row", "physics_step"):
            values = index[key]
            if values.shape != (num_nodes,) or not np.issubdtype(values.dtype, np.integer):
                raise ValueError(f"Expected {key} to contain {num_nodes} integer node entries: {episode_dir}")
        oracle.validate_raw_observation_rows(index["raw_observation_row"], num_nodes)
        physics_step = index["physics_step"]
        if physics_step[0] != 0 or np.any(physics_step[1:] <= physics_step[:-1]):
            raise ValueError(f"Effective physics_step must start at 0 and strictly increase: {episode_dir}")


def validate_joint16_array(array: np.ndarray, path: Path) -> None:
    """Validate the joint16 contract expected from export_rlbench_split.py."""
    if array.ndim != 2 or array.shape[1] != 16:
        raise ValueError(f"Expected {path.name} shape (T, 16), got {array.shape} in {path.parent}")
    if len(array) == 0:
        raise ValueError(f"Expected at least one transition in {path}")
    if not np.isfinite(array).all():
        raise ValueError(f"Found non-finite values in {path}")

    gripper_values = array[:, JOINT16_GRIPPER_IDXS]
    if gripper_values.min() < -GRIPPER_VALUE_ATOL or gripper_values.max() > 1.0 + GRIPPER_VALUE_ATOL:
        raise ValueError(
            f"Expected gripper values in {path} to be within [0, 1], "
            f"got min {float(gripper_values.min()):.6f}, max {float(gripper_values.max()):.6f}."
        )


def validate_episode_artifacts(episode_dir: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    state_path = episode_dir / "state.npy"
    actions_path = episode_dir / "actions.npy"
    meta_path = episode_dir / "meta.json"

    if not state_path.is_file():
        raise FileNotFoundError(f"Missing state.npy: {state_path}")
    if not actions_path.is_file():
        raise FileNotFoundError(f"Missing actions.npy: {actions_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing meta.json: {meta_path}")

    states = np.asarray(np.load(state_path, allow_pickle=False), dtype=np.float32)
    actions = np.asarray(np.load(actions_path, allow_pickle=False), dtype=np.float32)
    metadata = json.loads(meta_path.read_text())

    validate_joint16_array(states, state_path)
    validate_joint16_array(actions, actions_path)
    if len(states) != len(actions):
        raise ValueError(f"state/action length mismatch in {episode_dir}: {len(states)} vs {len(actions)}")

    for key in ("front_rgb", "wrist_left_rgb", "wrist_right_rgb"):
        if key not in metadata:
            raise KeyError(f"Missing '{key}' in {meta_path}")
        if len(metadata[key]) != len(states):
            raise ValueError(
                f"Metadata image count mismatch for {key} in {episode_dir}: {len(metadata[key])} vs {len(states)}"
            )

    if "task" not in metadata:
        raise KeyError(f"Missing 'task' in {meta_path}")

    if metadata["action_semantics"] == EFFECTIVE_ACTION_SEMANTICS:
        validate_effective_index(episode_dir, metadata, len(states))

    return states, actions, metadata


def create_dataset(
    repo_id: str,
    fps: int,
    *,
    output_root: str | None = None,
    image_writer_threads: int = 10,
    image_writer_processes: int = 5,
) -> tuple[LeRobotDataset, Path]:
    dataset_root = (Path(output_root).expanduser().resolve() / repo_id) if output_root else (HF_LEROBOT_HOME / repo_id)
    if dataset_root.exists():
        raise FileExistsError(f"Dataset already exists: {dataset_root}. Choose a new repo_id or output_root.")

    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        root=dataset_root,
        robot_type="panda",
        fps=fps,
        features={**IMAGE_FEATURES, **VECTOR_FEATURES},
        image_writer_threads=image_writer_threads,
        image_writer_processes=image_writer_processes,
    )
    return dataset, dataset_root


def _assess_export_episode(episode_dir: Path, replan_steps: int | None, *, phase_filter: bool) -> dict:
    states, _, metadata = validate_episode_artifacts(episode_dir)
    task = episode_dir.parent.name
    match = re.fullmatch(r"episode(\d+)", episode_dir.name)
    if match is None:
        raise ValueError(f"Invalid source episode directory: {episode_dir}")
    number = int(match[1])
    if metadata.get("source_task_name", task) != task or metadata.get("source_episode_number", number) != number:
        raise ValueError(f"Source identity differs from the export directory: {episode_dir}")
    decision = None
    if replan_steps is not None:
        if metadata.get("phase_semantics") != oracle.PHASE_SEMANTICS:
            raise ValueError(f"Expected {oracle.PHASE_SEMANTICS!r} phase semantics in {episode_dir / 'meta.json'}.")
        before = np.load(episode_dir / "phase_before_action.npy", allow_pickle=False)
        after = np.load(episode_dir / "phase_after_action.npy", allow_pickle=False)
        phases = oracle.reconstruct_observation_phases(before, after)
        decision = oracle.assess_source_episode(phases, len(states), replan_steps)
    return oracle.build_episode_record(task, number, len(states), decision, phase_filter=phase_filter)


def _select_non_idle_indices(
    states: np.ndarray,
    actions: np.ndarray,
    phase_before: np.ndarray,
    phase_after: np.ndarray,
    max_idle_run: int,
    joint_tol: float,
) -> np.ndarray:
    """Keep the first row and up to max_idle_run consecutive idle steps between motions or phase changes."""
    joint_command_delta = np.diff(actions[:, JOINT16_JOINT_IDXS], axis=0)
    joint_state_delta = np.diff(states[:, JOINT16_JOINT_IDXS], axis=0)
    grippers = actions[:, JOINT16_GRIPPER_IDXS]
    idle = (
        (np.abs(joint_command_delta) < joint_tol).all(axis=1)
        & (np.abs(joint_state_delta) < joint_tol).all(axis=1)
        & (grippers[1:] == grippers[:-1]).all(axis=1)
        & (phase_before[1:] == phase_after[1:])
    )
    keep = np.ones(len(states), dtype=bool)
    run = 0
    for index, is_idle in enumerate(idle, start=1):
        run = run + 1 if is_idle else 0
        keep[index] = run <= max_idle_run
    return np.flatnonzero(keep)


def _write_frames(
    dataset: LeRobotDataset, episode_dirs: list[Path], *, max_idle_run: int | None, idle_joint_tol: float
) -> dict[Path, int]:
    written_counts = {}
    try:
        for episode_dir in episode_dirs:
            states, actions, metadata = validate_episode_artifacts(episode_dir)
            indices: range | np.ndarray = range(len(states))
            if max_idle_run is not None:
                before = np.load(episode_dir / "phase_before_action.npy", allow_pickle=False)
                after = np.load(episode_dir / "phase_after_action.npy", allow_pickle=False)
                indices = _select_non_idle_indices(states, actions, before, after, max_idle_run, idle_joint_tol)
            for idx in indices:
                dataset.add_frame(
                    {
                        **{key: load_rgb(Path(metadata[key][idx])) for key in IMAGE_FEATURES},
                        "state": states[idx],
                        "actions": actions[idx],
                        "task": str(metadata["task"]),
                    }
                )
            dataset.save_episode()
            written_counts[episode_dir] = len(indices)
    finally:
        dataset.stop_image_writer()
    return written_counts


def main(
    input_dir: str,
    split: Literal["train", "val", "test"],
    repo_id: str,
    fps: int = 20,
    output_root: str | None = None,
    push_to_hub: bool = False,  # noqa: FBT001, FBT002 - Tyro CLI option.
    image_writer_threads: int = 10,
    image_writer_processes: int = 5,
    phase_filter: bool | None = None,
    replan_steps: int | None = None,
    max_idle_run: int | None = None,
    idle_joint_tol: float = 1e-3,
) -> None:
    """Build a LeRobot split and record the phase decision for each source episode.

    Args:
        phase_filter: Filter training episodes by default. Validation and test splits retain every audited episode.
        replan_steps: Window used for phase auditing. Defaults to the active OCC_TIMING_FILE contract.
        max_idle_run: Optional cap on consecutive idle steps in phase-filtered effective_v2 training data.
        idle_joint_tol: Per-joint command and state change threshold in radians for idle compression.
    """
    input_root = Path(input_dir).expanduser().resolve()
    split_dir = input_root / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Split directory does not exist: {split_dir}")

    episode_dirs = sorted_episode_dirs(split_dir)
    if not episode_dirs:
        raise FileNotFoundError(f"No episode directories found under: {split_dir}")
    action_semantics = validate_export_semantics(episode_dirs)

    dataset_root = (Path(output_root).expanduser().resolve() if output_root else HF_LEROBOT_HOME) / repo_id
    if dataset_root.exists():
        raise FileExistsError(f"Dataset already exists: {dataset_root}. Choose a new repo_id or output_root.")

    filter_enabled = split == "train" if phase_filter is None else phase_filter
    if replan_steps is None:
        if os.environ.get(rlbench_timing.OCC_TIMING_FILE_ENV):
            replan_steps = rlbench_timing.load_runtime_contract().replan_steps
        elif phase_filter is not False:
            raise ValueError("Phase auditing requires --replan-steps or OCC_TIMING_FILE.")
        # Explicit --phase-filter False with no timing can still import historical data without phase arrays.
    if replan_steps is not None:
        horizon = train_config.get_config(rlbench_timing.RLBENCH_CONFIG_NAME).model.action_horizon
        if not 1 <= replan_steps <= horizon:
            raise ValueError(f"Expected 1 <= replan_steps <= action_horizon ({horizon}), got {replan_steps}.")

    if max_idle_run is not None:
        if isinstance(max_idle_run, bool) or not isinstance(max_idle_run, int | np.integer) or max_idle_run < 0:
            raise ValueError("max_idle_run must be a non-negative integer.")
        if not np.isfinite(idle_joint_tol) or idle_joint_tol < 0:
            raise ValueError("idle_joint_tol must be finite and non-negative.")
        if (
            split != "train"
            or action_semantics != EFFECTIVE_ACTION_SEMANTICS
            or not filter_enabled
            or replan_steps is None
        ):
            raise ValueError("Idle compression requires phase-filtered effective_v2 training data and an audit K.")

    episodes = [_assess_export_episode(path, replan_steps, phase_filter=filter_enabled) for path in episode_dirs]
    written = [path for path, record in zip(episode_dirs, episodes, strict=True) if record["written_to_repo"]]
    if not written:
        raise ValueError(f"Phase filtering excluded all {len(episodes)} source episodes.")
    report = oracle.make_build_report(split, action_semantics, replan_steps, episodes, phase_filter=filter_enabled)

    dataset_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dataset_root.parent, prefix=f".{dataset_root.name}-") as temporary:
        dataset, staged = create_dataset(
            repo_id,
            fps,
            output_root=temporary,
            image_writer_threads=image_writer_threads,
            image_writer_processes=image_writer_processes,
        )
        written_counts = _write_frames(dataset, written, max_idle_run=max_idle_run, idle_joint_tol=idle_joint_tol)
        if max_idle_run is not None:
            for path, record in zip(episode_dirs, episodes, strict=True):
                record["written_num_actions"] = written_counts.get(path, 0)
            total_rows = sum(written_counts.values())
            report["idle_compression"] = {
                "max_idle_run": int(max_idle_run),
                "idle_joint_tol": float(idle_joint_tol),
                "source_dataset_rows": report["num_dataset_rows"],
                "written_dataset_rows": total_rows,
            }
            report["num_dataset_rows"] = total_rows
        if dataset.meta.total_frames != report["num_dataset_rows"] or dataset.meta.total_episodes != len(written):
            raise ValueError("Written LeRobot rows or episodes differ from the build report.")
        (staged / oracle.BUILD_REPORT_PATH).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.rename(dataset_root)

    if push_to_hub:
        LeRobotDataset(repo_id, root=dataset_root).push_to_hub(
            tags=["rlbench", "bimanual", "joint-control"], private=False
        )

    print(
        json.dumps(
            {
                "input_dir": str(input_root),
                "split": split,
                "repo_id": repo_id,
                "dataset_root": str(dataset_root),
                "num_episodes": len(written),
                "num_frames": report["num_dataset_rows"],
                "num_tasks": dataset.meta.total_tasks,
                "action_semantics": action_semantics,
                "vector_layout": JOINT16_DIM_NAMES,
                "build_report": str(dataset_root / oracle.BUILD_REPORT_PATH),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    tyro.cli(main)
