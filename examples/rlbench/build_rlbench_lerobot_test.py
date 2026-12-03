from functools import partial
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from examples.rlbench import build_rlbench_lerobot as builder
from openpi.training import oracle_phase_sidecar as oracle
from scripts import generate_pi05_rlbench_oracle_sidecar as generator


def make_effective_episode(episode_dir: Path, offset: int = 0) -> tuple[np.ndarray, np.ndarray, dict]:
    episode_dir.mkdir(parents=True)
    observation_rows = np.array([1, 2, 5, 6])
    command_rows = np.array([0, 2, 4, 6])
    raw_states = np.arange(7 * 16, dtype=np.float32).reshape(7, 16) / 100 + offset
    raw_states[:, [7, 15]] = 0.4
    raw_commands = -raw_states.copy()
    raw_commands[:, [7, 15]] = 1.0
    states = raw_states[observation_rows[:-1]]
    actions = raw_commands[command_rows[1:]]
    np.save(episode_dir / "state.npy", states)
    np.save(episode_dir / "actions.npy", actions)
    np.savez(
        episode_dir / "effective_index.npz",
        raw_observation_row=observation_rows,
        raw_command_row=command_rows,
        physics_step=np.array([0, 2, 9, 10]),
        command_kind=np.array(["initial", "step", "step", "step"]),
    )
    metadata = {
        "task": "pick the plate",
        "action_semantics": builder.EFFECTIVE_ACTION_SEMANTICS,
        "num_observations": 4,
        "num_transitions": 3,
        "effective_index_file": "effective_index.npz",
    }
    for camera_index, key in enumerate(builder.IMAGE_FEATURES):
        paths = []
        for raw_row in observation_rows:
            path = episode_dir / f"{key}_{raw_row}.png"
            pixels = np.full((256, 256, 3), offset + camera_index * 20 + raw_row, dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            paths.append(str(path))
        metadata[key] = paths[:-1]
    (episode_dir / "meta.json").write_text(json.dumps(metadata))
    return states, actions, metadata


def test_effective_export_roundtrip_preserves_rows_and_logical_timing(tmp_path, monkeypatch):
    monkeypatch.delenv("OCC_TIMING_FILE", raising=False)
    export_root = tmp_path / "export"
    task_dir = export_root / "train" / "bimanual_pick_plate"
    episode2 = make_effective_episode(task_dir / "episode2", offset=60)
    episode10 = make_effective_episode(task_dir / "episode10", offset=10)
    output_root = tmp_path / "lerobot"
    repo_id = "local/effective_test"
    builder.main(
        input_dir=str(export_root),
        split="train",
        repo_id=repo_id,
        output_root=str(output_root),
        phase_filter=False,
        image_writer_threads=0,
        image_writer_processes=0,
    )

    report = json.loads((output_root / repo_id / oracle.BUILD_REPORT_PATH).read_text())
    assert report["phase_failed_episode_count"] is None
    assert report["episodes"][0]["phase_source"] == "not_audited"
    dataset = builder.LeRobotDataset(
        repo_id,
        root=output_root / repo_id,
        delta_timestamps={"actions": [0.0, 0.05, 0.1]},
    )
    assert len(dataset) == 6  # Three transitions per episode; no terminal row or gap expansion.
    for episode_index, (states, actions, metadata) in enumerate((episode10, episode2)):
        for frame_index in range(3):
            row = dataset.hf_dataset[episode_index * 3 + frame_index]
            assert row["episode_index"].item() == episode_index
            assert row["frame_index"].item() == frame_index
            assert row["timestamp"].item() == pytest.approx(frame_index / 20)
            np.testing.assert_array_equal(row["state"].numpy(), states[frame_index])
            np.testing.assert_array_equal(row["actions"].numpy(), actions[frame_index])
            for key in builder.IMAGE_FEATURES:
                expected = builder.load_rgb(Path(metadata[key][frame_index]))
                actual = row[key].numpy().transpose(1, 2, 0) * 255
                np.testing.assert_allclose(actual, expected, atol=1e-5)
        sample = dataset[episode_index * 3]
        assert sample["task"] == metadata["task"]
        np.testing.assert_array_equal(sample["actions"].numpy(), actions)


@pytest.mark.parametrize(
    "other_semantics", [builder.RAW_ACTION_SEMANTICS, "executed_joint_target_commanded_gripper_effective_v1"]
)
def test_rejects_incompatible_semantics_before_creating_repo(tmp_path, other_semantics):
    task_dir = tmp_path / "export" / "train" / "bimanual_pick_plate"
    make_effective_episode(task_dir / "episode0")
    _, _, metadata = make_effective_episode(task_dir / "episode1")
    metadata["action_semantics"] = other_semantics
    (task_dir / "episode1" / "meta.json").write_text(json.dumps(metadata))
    output_root = tmp_path / "lerobot"
    with pytest.raises(ValueError, match="Cannot mix action_semantics"):
        builder.main(str(tmp_path / "export"), "train", "local/test", output_root=str(output_root))
    assert not output_root.exists()


def test_effective_index_rejects_zero_step_boundary(tmp_path):
    episode_dir = tmp_path / "episode0"
    make_effective_episode(episode_dir)
    index_path = episode_dir / "effective_index.npz"
    with np.load(index_path) as index:
        arrays = dict(index)
    arrays["physics_step"] = np.array([0, 2, 2, 10])
    np.savez(index_path, **arrays)
    with pytest.raises(ValueError, match="strictly increase"):
        builder.validate_episode_artifacts(episode_dir)


def test_existing_repository_is_preserved(tmp_path):
    repo_root = tmp_path / "local" / "existing"
    repo_root.mkdir(parents=True)
    sentinel = repo_root / "keep.txt"
    sentinel.write_text("existing data")
    with pytest.raises(FileExistsError, match="Dataset already exists"):
        builder.create_dataset("local/existing", 20, output_root=str(tmp_path))
    assert sentinel.read_text() == "existing data"


def _write_phase_episode(path, phases, offset):
    states, actions, metadata = make_effective_episode(path, offset)
    n = len(phases) - 1
    for key, values in (("state", states), ("actions", actions)):
        np.save(path / f"{key}.npy", np.repeat(values[:1], n, axis=0))
    for key in builder.IMAGE_FEATURES:
        metadata[key] = [metadata[key][0]] * n
    metadata.update(
        source_task_name=path.parent.name,
        source_episode_number=int(path.name.removeprefix("episode")),
        phase_semantics=oracle.PHASE_SEMANTICS,
        num_observations=n + 1,
        num_transitions=n,
    )
    (path / "meta.json").write_text(json.dumps(metadata))
    rows = np.arange(n + 1)
    np.savez(
        path / "effective_index.npz",
        raw_observation_row=rows,
        raw_command_row=rows,
        physics_step=rows,
        command_kind=["initial"] + ["step"] * n,
    )
    np.save(path / "phase_before_action.npy", phases[:-1])
    np.save(path / "phase_after_action.npy", phases[1:])


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_build_audits_and_binds_written_episode_order(tmp_path, monkeypatch, split):
    task = "bimanual_pick_plate"
    export = tmp_path / "export"
    phases = [
        np.repeat([1, 2, 3, 4], 12),
        np.repeat([1, 2, 3, 4], [12, 2, 12, 12]),
        np.repeat([1, 2, 1, 2, 3, 4], [12, 12, 8, 12, 12, 12]),
    ]
    for number, sequence in enumerate(phases):
        _write_phase_episode(export / split / task / f"episode{number}", sequence, number)
    output_root = tmp_path / "lerobot"
    repo_id = "local/phases"
    repo = output_root / repo_id
    monkeypatch.delenv("OCC_TIMING_FILE", raising=False)
    with pytest.raises(ValueError, match="--replan-steps or OCC_TIMING_FILE"):
        builder.main(str(export), split, repo_id, output_root=str(output_root))
    assert not repo.exists()
    builder.main(
        str(export),
        split,
        repo_id,
        output_root=str(output_root),
        replan_steps=10,
        image_writer_threads=0,
        image_writer_processes=0,
    )
    report_file = repo / oracle.BUILD_REPORT_PATH
    report = json.loads(report_file.read_text())
    assert [r["phase_passed"] for r in report["episodes"]] == [True, False, True]
    assert [r["written_to_repo"] for r in report["episodes"]] == [True, split != "train", True]
    assert report["phase_failed_episode_count"] == 1
    assert report["episodes"][2]["phase_source"] == "first_transitions"
    if split != "train":
        assert builder.LeRobotDataset(repo_id, root=repo).meta.total_episodes == 3
        return

    monkeypatch.setattr(generator, "LeRobotDataset", partial(builder.LeRobotDataset, root=repo))
    monkeypatch.setattr(generator, "LeRobotDatasetMetadata", partial(generator.LeRobotDatasetMetadata, root=repo))
    timing_file = tmp_path / "policy.yaml"
    timing_file.write_text("replan_steps: 10\n")
    monkeypatch.setenv("OCC_TIMING_FILE", str(timing_file))
    sidecar = tmp_path / "sidecar"
    generator.main(generator.Args(repo_id, str(export), str(sidecar)))
    manifest, records, quality = oracle.load_and_validate_sidecar(sidecar)
    assert manifest["num_dataset_rows"] == len(phases[0]) + len(phases[2]) - 2
    assert [a["source_episode_number"] for a in quality["episodes"]] == [0, 2]
    second = records[len(phases[0]) - 1]
    assert (second["source_episode_number"], second["episode_index"], second["frame_index"]) == (2, 1, 0)
    assert second["global_index"] == quality["episodes"][1]["global_start_index"] == len(phases[0]) - 1
    report["episodes"][2]["boundaries"][0] += 1
    report_file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="build report differs"):
        generator.main(generator.Args(repo_id, str(export), str(tmp_path / "different")))
    timing_file.write_text("replan_steps: 20\n")
    with pytest.raises(ValueError, match="runtime K"):
        generator.main(generator.Args(repo_id, str(export), str(tmp_path / "wrong_k")))
