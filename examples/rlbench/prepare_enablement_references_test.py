import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from examples.rlbench import enablement_sim_worker as worker
from examples.rlbench import prepare_enablement_references as prepare


def make_inputs(task="bimanual_pick_plate"):
    n = 36
    demo = []
    for raw in range(2 * n - 1):
        pose = [0.002 * raw, 0, 0.2, 0, 0, 0, 2]
        demo.append(
            SimpleNamespace(
                object_6d_pose={"position": pose[:3], "quaternion": pose[3:]},
                left=SimpleNamespace(gripper_pose=pose, gripper_joint_positions=[raw / 1000, 0.02]),
                right=SimpleNamespace(gripper_pose=pose, gripper_joint_positions=[0.01, 0.03]),
                misc={
                    "grasp_position": [0, 0, 0.2],
                    "grasp_quaternion": [0, 0, 0, -1],
                    "contact_position": [0, 0, 0.1],
                    "contact_quaternion": [0, 0, 0, 1],
                    "has_affordance": False,
                    "affordance_position": None,
                    "affordance_quaternion": [0] * 4,
                },
            )
        )
    command = np.zeros((n, 16))
    command[:, 0] = np.r_[0, np.arange(n - 1) * 2 + 1]  # Values from command rows, not observation rows.
    index = {
        "raw_observation_row": np.arange(n) * 2,
        "raw_command_row": command[:, 0].astype(int),
        "physics_step": np.cumsum(np.r_[0, np.tile([1, 3, 2, 1, 1], 7)]),
        "command_kind": np.array(["initial"] + ["step"] * (n - 1)),
    }
    return worker.ReplayInputs(
        demo=demo,
        metadata={"source_task_name": task, "source_episode_number": 7},
        index=index,
        commanded_joint16=command,
        clean_phase=np.array([1] * 5 + [2] * 6 + [3] * 12 + [4] * 13),
        roles={"grasper": "left", "pusher": "right"},
        identity={
            "source_content_sha256": "sha256:source",
            "source_task_name": task,
            "source_episode_number": 7,
            "variation_number": 0,
            "scheme": {"active_scheme": "left_grasper"},
            "action_semantics": "effective_v2",
            "sim_dt": 0.05,
            "sidecar_manifest_digest": "sha256:sidecar",
            "repo_id": "local/test",
            "export_episode_dir": "/source/episode7",
            "annotations_dir": "/oracle",
            "lerobot_root": "/lerobot/local/test",
        },
    )


def make_replay(inputs, directory, *, settle=0, last=24, held=True):
    directory.mkdir(parents=True)
    n, m = len(inputs.clean_phase), last + 1
    names = ["box_edge", "phone_edge"] if inputs.metadata["source_task_name"] == "bimanual_edge_phone" else []
    gt = worker.ground_truth_geometry_from_names(inputs, names)
    np.savez(
        directory / "replay.npz",
        **{key: value[:m] for key, value in inputs.index.items()},
        clean_phase=inputs.clean_phase[:m],
        commanded_joint16=inputs.commanded_joint16[:m],
        physics_steps_per_command=np.diff(inputs.index["physics_step"][:m], prepend=0),
        executed_physics_steps=inputs.index["physics_step"][:m],
        elapsed_sim_time=inputs.index["physics_step"][:m] * 0.05,
        gt_geometry_full=gt,
        gt_geometry=gt[:m],
        geometry=np.full(m, 999.0),
    )
    evidence = []
    for i, phase in enumerate(inputs.clean_phase[:m]):
        evidence.append(
            {
                "effective_node": i,
                "clean_phase": int(phase),
                "condition_status": {"1": True, "3": bool(phase >= 3)},
                "gt_grasper_attached": bool(held and phase >= 2),
                "evaluator_grasp_held": bool(held and phase >= 2),
                "assistant_target_contact": bool(phase < 3),
            }
        )
    report = {
        "source": inputs.identity,
        "status": "complete",
        "execution_rule": worker.EXECUTION_RULE,
        "settle_steps": settle,
        "sim_dt": 0.05,
        "num_available_commands": n - 1,
        "num_executed_commands": last,
        "full_episode_replayed": m == n,
        "stop_reason": "end of episode" if m == n else "withdrawal hold confirmed",
        "trajectory_file": "replay.npz",
        "evidence": evidence,
        "task_object_names": names,
    }
    prepare.write_json(directory / "replay.json", report)
    return directory / "replay.json"


def test_gt_intervals_use_strict_proximity_and_latch_within_each_phase():
    phase = np.array([1] * 5 + [2] * 4 + [3])
    contact = np.tile([0.0, 0, 0, 0, 0, 0, 1], (10, 1))
    grasp = contact.copy()
    assistant_tip = contact.copy()
    assistant_tip[:, 0] = [0.2, 0.15, 0.149, 0.2, 0.3, 0, 0, 0, 0, 0]
    grasper_tip = grasp.copy()
    grasper_tip[:, 0] = [0.01] * 5 + [0.15, 0.149, 0.2, 0.2, 0]
    one, two = prepare.gt_star_masks(assistant_tip, contact, grasper_tip, grasp, phase)
    assert np.flatnonzero(one).tolist() == [2, 3, 4]
    assert np.flatnonzero(two).tolist() == [6, 7, 8]  # Earlier proximity in phase 1 cannot start phase 2*.
    assistant_tip[phase == 1, 0] = 0.2
    grasper_tip[phase == 2, 0] = 0.2
    one, two = prepare.gt_star_masks(assistant_tip, contact, grasper_tip, grasp, phase)
    assert not one.any()
    assert not two.any()


@pytest.mark.parametrize("grasper", worker.SIDES)
def test_reference_star_masks_follow_gt_roles_before_object_motion(grasper):
    inputs = make_inputs()
    assistant = next(side for side in worker.SIDES if side != grasper)
    inputs.roles = {"grasper": grasper, "pusher": assistant}
    for obs in inputs.demo:
        obs.object_6d_pose["position"] = [0, 0, 0.2]
        obs.misc["contact_position"] = [0, 0, 0]
        obs.misc["grasp_position"] = [1, 0, 0]
        getattr(obs, assistant).gripper_pose = [0.14, 0, 0, 0, 0, 0, 1]
        getattr(obs, grasper).gripper_pose = [1.14, 0, 0, 0, 0, 0, 1]
    arrays = prepare.extract_reference_arrays(inputs)
    np.testing.assert_array_equal(arrays["phase1_star"], inputs.clean_phase == 1)
    np.testing.assert_array_equal(arrays["phase2_star"], inputs.clean_phase == 2)


def test_reference_uses_observation_mapping_real_fingers_and_separate_commands():
    inputs = make_inputs()
    arrays = prepare.extract_reference_arrays(inputs)
    n = len(inputs.clean_phase)
    assert all(len(value) == n for value in arrays.values())
    np.testing.assert_allclose(arrays["tip_pose"][:, 0, 0], np.arange(n) * 0.004)
    np.testing.assert_allclose(arrays["grasp_finger"][:, 0], np.arange(n) * 0.002)
    np.testing.assert_array_equal(arrays["commanded_joint16"][:, 0], inputs.index["raw_command_row"])
    np.testing.assert_allclose(np.linalg.norm(arrays["tip_pose"][:, :, 3:], axis=-1), 1)
    np.testing.assert_allclose(arrays["geometry"], 0.2)
    np.testing.assert_array_equal(arrays["physics_steps_per_command"], np.diff(inputs.index["physics_step"], prepend=0))
    assert not arrays["has_affordance"].any()  # Invalid placeholders are never evaluated.
    del inputs.demo[4].misc["contact_quaternion"]
    with pytest.raises(KeyError, match="contact_quaternion"):
        prepare.extract_reference_arrays(inputs)


def test_reuse_preserves_full_gt_after_early_stop_and_rejects_stale_or_short_evidence(tmp_path):
    inputs = make_inputs()
    path = make_replay(inputs, tmp_path / "good")
    report, gt = prepare.load_matching_replay(path, inputs, 0)
    assert len(gt) == 36
    assert len(report["evidence"]) == 25
    np.testing.assert_allclose(gt, 0.2)  # Never the measured 999.
    assert prepare.functional_summary(report, inputs.clean_phase)["screening_satisfied"]
    with pytest.raises(ValueError, match="exceeds the available phase sequence"):
        prepare.functional_summary(report, inputs.clean_phase[:24])
    with pytest.raises(ValueError, match="settings"):
        prepare.load_matching_replay(path, inputs, 20)
    inputs.identity = {**inputs.identity, "source_content_sha256": "sha256:changed-demo"}
    with pytest.raises(ValueError, match="identity"):
        prepare.load_matching_replay(path, inputs, 0)
    path = make_replay(inputs, tmp_path / "prefix", last=15)
    with pytest.raises(ValueError, match="prefix"):
        prepare.load_matching_replay(path, inputs, 0)


@pytest.mark.parametrize(
    ("task", "zero_held", "expected"),
    [
        ("bimanual_pick_plate", False, [0]),
        ("bimanual_pivot_phone", True, [0]),
        ("bimanual_pivot_phone", False, [0, 20]),
    ],
)
def test_fresh_process_attempts_only_retry_pivot_and_keep_admission_pending(
    tmp_path, monkeypatch, task, zero_held, expected
):
    inputs = make_inputs(task)
    attempted = []

    def run(command, **kwargs):
        assert command[:3] == [sys.executable, str(Path(worker.__file__).resolve()), "run-replay"]
        assert kwargs["check"]
        assert kwargs["timeout"] == 600
        request = prepare.read_json(Path(command[4]))
        settle = request["settle_steps"]
        attempted.append(settle)
        held = zero_held or settle == 20
        make_replay(inputs, Path(command[6]), settle=settle, last=24 if held else 35, held=held)

    monkeypatch.setattr(subprocess, "run", run)
    arrays = prepare.extract_reference_arrays(inputs)
    attempts, selected = prepare.collect_episode(inputs, arrays, {}, tmp_path / "attempts", 600)
    assert attempted == expected
    assert selected == (expected[-1] if zero_held or 20 in expected else None)
    assert all(attempt["summary"]["recovery_status"] == "pending" for attempt in attempts)
    assert len(arrays["geometry"]) == 36


def test_review_consumes_only_included_and_reuses_evidence_without_simulation(tmp_path, monkeypatch):
    inputs = make_inputs()
    cache = tmp_path / "reference_review" / "replays"
    make_replay(inputs, cache / "replay")
    oracle, repo = tmp_path / "oracle", tmp_path / "repo"
    oracle.mkdir()
    (repo / "meta").mkdir(parents=True)
    (repo / "meta/info.json").write_text("{}")
    audits = [
        {
            "source_task_name": "bimanual_pick_plate",
            "source_episode_number": 7,
            "status": "included",
            "source_episode_relpath": "train/bimanual_pick_plate/episode7",
        },
        {
            "source_task_name": "bimanual_pick_plate",
            "source_episode_number": 8,
            "status": "excluded",
            "reasons": ["phase"],
        },
    ]
    prepare.write_json(oracle / "quality_report.json", {"episodes": audits})
    prepare.write_json(
        oracle / "manifest.json",
        {
            "status": "complete",
            "protocol": "oracle_phase_dense_text",
            "included_episode_count": 1,
            "manifest_digest": "sha256:sidecar",
            "repo_id": "local/test",
            "quality_report_sha256": "sha256:"
            + hashlib.sha256((oracle / "quality_report.json").read_bytes()).hexdigest(),
        },
    )
    loaded = []

    def load(export_dir, annotations_dir, lerobot_root):
        loaded.append(export_dir.name)
        return inputs

    monkeypatch.setattr(worker, "load_replay_inputs", load)
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: pytest.fail("Matching replay should be reused"))
    output = tmp_path / "review"
    report = prepare.review(tmp_path / "export", oracle, output, lerobot_root=repo)
    assert loaded == ["episode7"]
    assert report == json.loads((output / "review.json").read_text())
    entry = report["episodes"][0]
    assert entry["reference_status"] == "complete"
    assert entry["recovery_status"] == "pending"
    assert entry["settle_steps"] == 0
    assert entry["settings_confirmed"] is False
    assert entry["attempts"][0]["reused"]
    with np.load(output / entry["reference_file"], allow_pickle=False) as arrays:
        assert len(arrays["geometry"]) == len(arrays["phase2_star"]) == 36
    with pytest.raises(FileExistsError):
        prepare.review(tmp_path / "export", oracle, output, lerobot_root=repo)


def test_source_digest_changes_when_same_named_demo_is_recollected(tmp_path):
    raw = tmp_path / "low_dim_obs.pkl"
    raw.write_bytes(b"first demo")
    before = worker.source_content_digest([raw])
    raw.write_bytes(b"other demo")
    assert worker.source_content_digest([raw]) != before


def test_edge_reference_reconstructs_raw_geometry_and_keeps_unreplayed_tail(tmp_path):
    inputs = make_inputs("bimanual_edge_phone")
    for raw, obs in enumerate(inputs.demo):
        obs.task_low_dim_state = np.array([[0, 0, 0, 0, 0, 0, 1, 0, -raw * 0.001, 0, 0, 0, 0, 1]])
    arrays = prepare.extract_reference_arrays(inputs)
    assert "geometry" not in arrays
    cache = tmp_path / "cache"
    make_replay(inputs, cache)
    attempts, selected = prepare.collect_episode(
        inputs, arrays, prepare.index_replays([cache]), tmp_path / "review", 600
    )
    assert selected == 0
    assert attempts[0]["reused"]
    np.testing.assert_allclose(arrays["geometry"], np.arange(36) * 0.002)


def test_failed_second_process_keeps_first_attempt_and_records_technical_error(tmp_path, monkeypatch):
    inputs = make_inputs("bimanual_pivot_phone")
    cache = tmp_path / "cache"
    make_replay(inputs, cache, held=False, last=35)

    def fail(command, **kwargs):
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(subprocess, "run", fail)
    attempts = []
    with pytest.raises(subprocess.CalledProcessError):
        prepare.collect_episode(
            inputs,
            prepare.extract_reference_arrays(inputs),
            prepare.index_replays([cache]),
            tmp_path / "review",
            600,
            attempts=attempts,
        )
    assert [a["settle_steps"] for a in attempts] == [0, 20]
    assert attempts[1]["status"] == "error"
    assert prepare.read_json(tmp_path / "review/attempts.json")["attempts"] == attempts
