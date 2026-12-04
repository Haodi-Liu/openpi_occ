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
    assert "idle_compression" not in report
    assert all("written_num_actions" not in record for record in report["episodes"])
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
        rows = np.repeat(values[:1], n, axis=0)
        rows[:, 0] += np.arange(n) * 1e-5  # Distinguish source rows below the idle threshold.
        np.save(path / f"{key}.npy", rows)
    for key in builder.IMAGE_FEATURES:
        paths = metadata[key]
        metadata[key] = [paths[t % len(paths)] for t in range(n)]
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


def test_idle_selection_preserves_motion_gripper_edges_and_phase_transitions():
    states = np.zeros((16, 16), dtype=np.float32)
    actions = np.zeros_like(states)
    # Differences are with the previous source row, even after dropping an idle row.
    states[:, 0] = np.arange(16) * 0.0625
    actions[3:, 6] = 0.125  # Exactly at the tolerance.
    states[6:, 14] = 0.25  # Right arm still moving with a fixed command.
    actions[9:, 15] = 1
    actions[11:, 7] = 1
    phases = np.ones(17, dtype=int)
    phases[14:] = 2  # Row 13 crosses a phase boundary while both arms are still.

    def select(cap):
        return builder._select_non_idle_indices(states, actions, phases[:-1], phases[1:], cap, 0.125)  # noqa: SLF001

    np.testing.assert_array_equal(select(0), [0, 3, 6, 9, 11, 13])
    np.testing.assert_array_equal(select(1), [0, 1, 3, 4, 6, 7, 9, 10, 11, 12, 13, 14])


def test_compression_requires_phase_audited_effective_training_data(tmp_path, monkeypatch):
    monkeypatch.delenv("OCC_TIMING_FILE", raising=False)
    export = tmp_path / "export"
    make_effective_episode(export / "train" / "bimanual_pick_plate" / "episode0")
    build = partial(builder.main, str(export), "train", "local/compressed", output_root=str(tmp_path))
    with pytest.raises(ValueError, match="phase-filtered effective_v2"):
        build(phase_filter=False, max_idle_run=3)
    with pytest.raises(ValueError, match="phase semantics"):
        build(replan_steps=20, max_idle_run=3)
    with pytest.raises(ValueError, match="max_idle_run"):
        build(replan_steps=20, max_idle_run=-1)
    with pytest.raises(ValueError, match="idle_joint_tol"):
        build(replan_steps=20, max_idle_run=3, idle_joint_tol=-1)
    assert not (tmp_path / "local/compressed").exists()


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

    # Use the same B1-allowlisted source and K for both builds. Only D2 changes the row binding.
    cap_id = "local/phases_cap3"
    cap_root = output_root / cap_id
    builder.main(
        str(export),
        split,
        cap_id,
        output_root=str(output_root),
        max_idle_run=3,
        image_writer_threads=0,
        image_writer_processes=0,
    )
    compressed = builder.LeRobotDataset(cap_id, root=cap_root)
    cap_report = json.loads((cap_root / oracle.BUILD_REPORT_PATH).read_text())
    counts = [r["written_num_actions"] for r in cap_report["episodes"]]
    assert counts[:2] == [16, 0]
    assert sum(counts) == compressed.meta.total_frames == cap_report["num_dataset_rows"]
    assert cap_report["idle_compression"] == {
        "max_idle_run": 3,
        "idle_joint_tol": 1e-3,
        "source_dataset_rows": report["num_dataset_rows"],
        "written_dataset_rows": sum(counts),
    }
    for before, after in zip(report["episodes"], cap_report["episodes"], strict=True):
        assert before == {key: value for key, value in after.items() if key != "written_num_actions"}
    states, actions, metadata = builder.validate_episode_artifacts(export / split / task / "episode0")
    for written_index, source_index in enumerate((0, 1, 2, 3, 11, 12, 13, 14, 23, 24, 25, 26, 35, 36, 37, 38)):
        row = compressed.hf_dataset[written_index]
        assert row["frame_index"].item() == written_index
        assert row["timestamp"].item() == pytest.approx(written_index / 20)
        np.testing.assert_array_equal(row["state"], states[source_index])
        np.testing.assert_array_equal(row["actions"], actions[source_index])
        for key in builder.IMAGE_FEATURES:
            expected = builder.load_rgb(Path(metadata[key][source_index]))
            np.testing.assert_allclose(row[key].numpy().transpose(1, 2, 0) * 255, expected, atol=1e-5)
    with monkeypatch.context() as patch:
        patch.setattr(generator, "LeRobotDataset", partial(builder.LeRobotDataset, root=cap_root))
        patch.setattr(generator, "LeRobotDatasetMetadata", partial(generator.LeRobotDatasetMetadata, root=cap_root))
        with pytest.raises(ValueError, match="LeRobot (dataset ends inside|episode_index mismatch)"):
            generator.main(generator.Args(cap_id, str(export), str(tmp_path / "cap3_sidecar")))

    report["episodes"][2]["boundaries"][0] += 1
    report_file.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="build report differs"):
        generator.main(generator.Args(repo_id, str(export), str(tmp_path / "different")))
    timing_file.write_text("replan_steps: 20\n")
    with pytest.raises(ValueError, match="runtime K"):
        generator.main(generator.Args(repo_id, str(export), str(tmp_path / "wrong_k")))
