"""Prepare full GT references and expert-recovery evidence in the ppi environment.

Only ``review`` is implemented. It consumes the supplied sidecar without phase
cleaning, runs missing replays in fresh processes, and leaves admission pending.
No JAX/LeRobot import or persistent simulator worker is needed.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

if __package__:
    from . import enablement_sim_worker as worker
else:
    import enablement_sim_worker as worker

logger = logging.getLogger(__name__)
PHASE1_RADIUS_M = 0.15
PHASE2_RADIUS_M = 0.15
GT_THRESHOLDS = {
    "phase1_radius_m": PHASE1_RADIUS_M,
    "phase2_radius_m": PHASE2_RADIUS_M,
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def finite_array(values: Any, shape: tuple, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"Invalid {name}: expected finite array {shape}, got {result.shape}.")
    return result


def pose_array(values: Any, shape: tuple, name: str) -> np.ndarray:
    result = finite_array(values, shape, name).copy()
    norm = np.linalg.norm(result[..., 3:], axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError(f"Invalid quaternion norm in {name}.")
    result[..., 3:] /= norm
    return result


def latch_in_phase(phase: np.ndarray, phase_id: int, hit: np.ndarray) -> np.ndarray:
    result = np.zeros(len(phase), dtype=bool)
    starts = np.flatnonzero((phase == phase_id) & hit)
    if len(starts):
        result[starts[0] :] = phase[starts[0] :] == phase_id
    return result


def gt_star_masks(assistant_tip_pose, contact_pose, grasper_tip_pose, grasp_pose, phase):
    """Latch each interval on GT tip-to-keypoint proximity within its own phase."""
    phase = np.asarray(phase)
    n = len(phase)
    assistant_tip = pose_array(assistant_tip_pose, (n, 7), "assistant tip pose")
    contact = pose_array(contact_pose, (n, 7), "contact pose")
    grasper_tip = pose_array(grasper_tip_pose, (n, 7), "grasper tip pose")
    grasp = pose_array(grasp_pose, (n, 7), "grasp pose")
    contact_distance = np.linalg.norm(assistant_tip[:, :3] - contact[:, :3], axis=-1)
    grasp_distance = np.linalg.norm(grasper_tip[:, :3] - grasp[:, :3], axis=-1)
    return (
        latch_in_phase(phase, 1, contact_distance < PHASE1_RADIUS_M),
        latch_in_phase(phase, 2, grasp_distance < PHASE2_RADIUS_M),
    )


def extract_reference_arrays(inputs: worker.ReplayInputs) -> dict[str, np.ndarray]:
    """Read observation rows for GT states, and the already bound command rows for labels.

    edge_phone geometry is added after a replay supplies the task-object ordering.
    Missing required fields are errors, never zero-valued reference substitutes.
    """
    observations = [inputs.demo[int(row)] for row in inputs.index["raw_observation_row"]]
    n = len(observations)

    def point(name):
        return pose_array(
            [np.r_[obs.misc[name + "_position"], obs.misc[name + "_quaternion"]] for obs in observations],
            (n, 7),
            name,
        )

    tip = pose_array([[getattr(o, side).gripper_pose for side in worker.SIDES] for o in observations], (n, 2, 7), "tip")
    finger = finite_array(
        [[getattr(o, side).gripper_joint_positions for side in worker.SIDES] for o in observations], (n, 2, 2), "finger"
    )
    target = pose_array(
        [np.r_[o.object_6d_pose["position"], o.object_6d_pose["quaternion"]] for o in observations], (n, 7), "target"
    )
    grasp, contact = point("grasp"), point("contact")
    has = np.asarray([o.misc["has_affordance"] for o in observations])
    if has.shape != (n,) or not np.isin(has, (False, True)).all():
        raise ValueError("Invalid has_affordance flags.")
    has = has.astype(bool)
    affordance = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], (n, 1))
    environment = affordance.copy()
    for j in np.flatnonzero(has):
        misc = observations[j].misc
        affordance[j] = pose_array(
            np.r_[misc["affordance_position"], misc["affordance_quaternion"]], (7,), "affordance"
        )
    if has.any():
        environment[has] = worker.relative_pose(affordance[has], contact[has])
    gi, ci = (worker.SIDES.index(inputs.roles[role]) for role in ("grasper", "pusher"))
    one, two = gt_star_masks(tip[:, ci], contact, tip[:, gi], grasp, inputs.clean_phase)
    arrays = {
        **inputs.index,
        "physics_steps_per_command": np.diff(inputs.index["physics_step"], prepend=0),
        "commanded_joint16": inputs.commanded_joint16,
        "tip_pose": tip,
        "finger": finger,
        "target_pose": target,
        "grasp_pose": grasp,
        "contact_pose": contact,
        "affordance_pose": affordance,
        "has_affordance": has,
        "grasp_relative": worker.relative_pose(grasp, tip[:, gi]),
        "contact_relative": worker.relative_pose(contact, tip[:, ci]),
        "environment_relative": environment,
        "grasp_finger": finger[:, gi],
        "contact_finger": finger[:, ci],
        "clean_phase": inputs.clean_phase,
        "phase1_star": one,
        "phase2_star": two,
    }
    if inputs.metadata["source_task_name"] != "bimanual_edge_phone":
        arrays["geometry"] = grasp[:, 2].copy()
    return arrays


def load_matching_replay(path: Path, inputs: worker.ReplayInputs, settle_steps: int) -> tuple[dict, np.ndarray]:
    """Reject stale evidence and diagnostic prefixes that do not cover recovery review."""
    report = read_json(path)
    source = report["source"]
    identity_keys = (
        "source_content_sha256",
        "source_task_name",
        "source_episode_number",
        "variation_number",
        "scheme",
        "action_semantics",
        "sim_dt",
        "sidecar_manifest_digest",
        "repo_id",
    )
    if any(source.get(key) != inputs.identity[key] for key in identity_keys):
        raise ValueError("Replay source/sidecar identity differs or lacks a source content digest.")
    if (
        report["status"] != "complete"
        or report["execution_rule"] != worker.EXECUTION_RULE
        or report["settle_steps"] != settle_steps
        or not np.isclose(report["sim_dt"], inputs.identity["sim_dt"], rtol=1e-6, atol=0)
    ):
        raise ValueError("Replay execution settings differ.")
    n = len(inputs.clean_phase)
    m = report["num_executed_commands"] + 1
    if report["num_available_commands"] != n - 1 or not 1 < m <= n:
        raise ValueError("Replay length differs from the source.")
    evidence = report["evidence"]
    if len(evidence) != m or any(
        point["effective_node"] != i or point["clean_phase"] != int(inputs.clean_phase[i])
        for i, point in enumerate(evidence)
    ):
        raise ValueError("Replay evidence is not aligned to the effective nodes.")
    if m < n and not worker.withdrawal_hold_complete(evidence, inputs.clean_phase[:m]):
        raise ValueError("Replay prefix does not cover withdrawal and hold review.")
    if report["full_episode_replayed"] != (m == n):
        raise ValueError("Replay coverage metadata is inconsistent.")
    with np.load(path.parent / report["trajectory_file"], allow_pickle=False) as trace:
        expected = {
            **{key: value[:m] for key, value in inputs.index.items()},
            "clean_phase": inputs.clean_phase[:m],
            "commanded_joint16": inputs.commanded_joint16[:m],
            "physics_steps_per_command": np.diff(inputs.index["physics_step"][:m], prepend=0),
            "executed_physics_steps": inputs.index["physics_step"][:m],
        }
        if any(not np.array_equal(trace[key], value) for key, value in expected.items()):
            raise ValueError("Replay trace uses different commands, phases or effective indices.")
        elapsed = finite_array(trace["elapsed_sim_time"], (m,), "replay clock")
        if not np.allclose(elapsed, inputs.index["physics_step"][:m] * report["sim_dt"], rtol=1e-6, atol=1e-5):
            raise ValueError("Replay clock differs from GT command spans.")
        # Old complete replays may contain full GT under the older key. Never read measured geometry here.
        key = "gt_geometry_full" if "gt_geometry_full" in trace else "gt_geometry"
        geometry = finite_array(trace[key], (n,), "full GT geometry").copy()
    raw_geometry = worker.ground_truth_geometry_from_names(inputs, report["task_object_names"])
    if not np.allclose(geometry, raw_geometry, rtol=1e-7, atol=1e-9):
        raise ValueError("Replay GT geometry differs from the current raw demo.")
    return report, geometry


def functional_summary(report: dict, clean_phase: np.ndarray) -> dict:
    """Screen whether another settling attempt is useful; this is not admission."""
    evidence = report["evidence"]
    phase = clean_phase[: len(evidence)]
    if len(phase) != len(evidence):
        raise ValueError("Replay evidence exceeds the available phase sequence.")
    pre_grasp = [evidence[i] for i, stage in enumerate(phase) if stage in (1, 2)]
    grasp = [evidence[i] for i, stage in enumerate(phase) if stage == 2]
    checks = {
        "space_created": any(p["condition_status"]["1"] for p in pre_grasp),
        "space_maintained_in_phase2": bool(grasp) and all(p["condition_status"]["1"] for p in grasp),
        "assistant_contact_observed": any(p["assistant_target_contact"] for p in pre_grasp),
        "gt_grasper_attached": any(p["gt_grasper_attached"] for p in evidence),
        "withdrawal_hold_complete": worker.withdrawal_hold_complete(evidence, phase),
    }
    return {
        **worker.summarize_evidence(evidence, phase),
        "checks": checks,
        "screening_satisfied": all(checks.values()),
        "note": "Automatic evidence screening only. Contact occurrence does not prove necessary support; admission needs review.",
    }


def index_replays(roots: list[Path]) -> dict[tuple, list[Path]]:
    result: dict[tuple, list[Path]] = {}
    paths = {path.resolve() for root in roots for path in root.rglob("replay.json")}
    for path in sorted(paths):
        try:
            report = read_json(path)
            source = report["source"]
            key = (source["source_task_name"], source["source_episode_number"], report["settle_steps"])
            result.setdefault(key, []).append(path)
        except (KeyError, ValueError, TypeError) as exc:
            logger.warning("Ignoring unreadable replay %s: %s", path, exc)
    return result


def obtain_replay(inputs, settle_steps, replay_index, output_dir, timeout_seconds):
    key = (inputs.metadata["source_task_name"], inputs.metadata["source_episode_number"], settle_steps)
    rejected = []
    for path in replay_index.get(key, []):
        try:
            report, geometry = load_matching_replay(path, inputs, settle_steps)
            return path, report, geometry, True, rejected
        except (OSError, KeyError, ValueError, TypeError) as exc:
            rejected.append({"replay_file": str(path), "reason": str(exc)})
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    request = {key: inputs.identity[key] for key in ("export_episode_dir", "annotations_dir", "lerobot_root")}
    request["settle_steps"] = settle_steps
    request_file = output_dir.with_suffix(".request.json")
    write_json(request_file, request)
    log_file = output_dir.with_suffix(".log")
    logger.info("Running %s/episode%s, settle_steps=%d; log: %s", *key[:2], settle_steps, log_file)
    # Always use this ppi interpreter and a fresh process. No shell or persistent simulator.
    with log_file.open("w") as log:
        subprocess.run(
            [
                sys.executable,
                str(Path(worker.__file__).resolve()),
                "run-replay",
                "--request-file",
                str(request_file),
                "--output-dir",
                str(output_dir),
            ],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout_seconds,
        )
    path = output_dir / "replay.json"
    report, geometry = load_matching_replay(path, inputs, settle_steps)
    return path, report, geometry, False, rejected


def collect_episode(inputs, arrays, replay_index, episode_dir, timeout_seconds, *, attempts=None):
    attempts = [] if attempts is None else attempts
    selected = None
    for settle_steps in (0, 20) if inputs.metadata["source_task_name"] == "bimanual_pivot_phone" else (0,):
        try:
            path, report, geometry, reused, rejected = obtain_replay(
                inputs, settle_steps, replay_index, episode_dir / f"settle_{settle_steps}", timeout_seconds
            )
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            attempts.append(
                {
                    "settle_steps": settle_steps,
                    "status": "error",
                    "reason": str(exc),
                    "log_file": str(episode_dir / f"settle_{settle_steps}.log"),
                }
            )
            episode_dir.mkdir(parents=True, exist_ok=True)
            write_json(episode_dir / "attempts.json", {"source": inputs.identity, "attempts": attempts})
            raise
        arrays["geometry"] = geometry
        summary = functional_summary(report, inputs.clean_phase)
        attempt = {
            "status": "complete",
            "settle_steps": settle_steps,
            "replay_file": str(path),
            "reused": reused,
            "rejected_replays": rejected,
            "num_executed_commands": report["num_executed_commands"],
            "full_episode_replayed": report["full_episode_replayed"],
            "stop_reason": report["stop_reason"],
            "summary": summary,
        }
        attempts.append(attempt)
        # Preserve the first attempt even if the second process is interrupted.
        episode_dir.mkdir(parents=True, exist_ok=True)
        write_json(episode_dir / "attempts.json", {"source": inputs.identity, "attempts": attempts})
        if summary["screening_satisfied"]:
            selected = settle_steps
            break
    return attempts, selected


def reference_summary(arrays: dict) -> dict:
    commands = arrays["commanded_joint16"][1:]
    result = {"num_nodes": len(arrays["clean_phase"]), "num_commands": len(commands)}
    for name in ("phase1_star", "phase2_star"):
        nodes = np.flatnonzero(arrays[name])
        result[name] = {
            "count": len(nodes),
            "first_node": int(nodes[0]) if len(nodes) else None,
            "last_node": int(nodes[-1]) if len(nodes) else None,
        }
    result["close_commands_by_arm"] = {
        side: int((commands[:, column] == 0).sum()) for side, column in (("left", 7), ("right", 15))
    }
    return result


def review(
    source_export_dir: Path,
    annotations_dir: Path,
    output_dir: Path,
    *,
    lerobot_root: Path | None = None,
    replay_dirs: Sequence[Path] = (),
    timeout_seconds: float = 600,
) -> dict:
    source_export_dir, annotations_dir, output_dir = (
        p.resolve() for p in (source_export_dir, annotations_dir, output_dir)
    )
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}; choose a new directory and reuse its replays.")
    manifest = read_json(annotations_dir / "manifest.json")
    quality_path = annotations_dir / "quality_report.json"
    if manifest["status"] != "complete" or manifest["protocol"] != "oracle_phase_dense_text":
        raise ValueError("Expected a complete dense oracle sidecar.")
    if "sha256:" + hashlib.sha256(quality_path.read_bytes()).hexdigest() != manifest["quality_report_sha256"]:
        raise ValueError("Sidecar quality report does not match the manifest.")
    audits = read_json(quality_path)["episodes"]
    included = [a for a in audits if a["status"] == "included"]
    if len(included) != manifest["included_episode_count"]:
        raise ValueError("Sidecar included count is inconsistent.")
    if lerobot_root is None:
        lerobot_root = (
            Path(os.environ.get("HF_LEROBOT_HOME", source_export_dir.parent / "lerobot")) / manifest["repo_id"]
        )
    lerobot_root = lerobot_root.resolve()
    if not (lerobot_root / "meta/info.json").is_file():
        raise FileNotFoundError(f"LeRobot repo not found: {lerobot_root}; supply --lerobot-root.")
    for root in replay_dirs:
        if not root.is_dir():
            raise FileNotFoundError(f"Replay directory not found: {root}")
    replay_roots = list(replay_dirs)
    default_replays = source_export_dir.parent / "reference_review" / "replays"
    if default_replays.is_dir():
        replay_roots.append(default_replays)
    replay_index = index_replays(replay_roots)
    output_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "schema_version": 1,
        "status": "running",
        "execution_rule": worker.EXECUTION_RULE,
        "gt_thresholds": GT_THRESHOLDS,
        "sidecar_manifest_digest": manifest["manifest_digest"],
        "source_export_dir": str(source_export_dir),
        "annotations_dir": str(annotations_dir),
        "lerobot_root": str(lerobot_root),
        "repo_id": manifest["repo_id"],
        "included_episode_count": len(included),
        "excluded_episodes": [
            {"task": a["source_task_name"], "episode": a["source_episode_number"], "reasons": a["reasons"]}
            for a in audits
            if a["status"] != "included"
        ],
        "episodes": [],
    }
    write_json(output_dir / "review.json", result)
    try:
        for number, audit in enumerate(included, start=1):
            task, episode = audit["source_task_name"], audit["source_episode_number"]
            entry = {
                "task": task,
                "episode": episode,
                "reference_status": "pending",
                "recovery_status": "pending",
                "settle_steps": None,
                "settings_confirmed": False,
                "attempts": [],
                "reference_file": None,
            }
            result["episodes"].append(entry)
            inputs = worker.load_replay_inputs(
                source_export_dir / audit["source_episode_relpath"], annotations_dir, lerobot_root
            )
            entry.update(source=inputs.identity, roles=inputs.roles, execution_rule=worker.EXECUTION_RULE)
            try:
                arrays = extract_reference_arrays(inputs)
            except (KeyError, AttributeError, ValueError, TypeError) as exc:
                entry["reason"] = f"Incomplete GT reference: {exc}"
                logger.warning("%s/episode%s: %s", task, episode, entry["reason"])
                write_json(output_dir / "review.json", result)
                continue
            reference_file = output_dir / "gt" / task / f"episode{episode}.npz"
            reference_file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(reference_file, **arrays)
            entry.update(
                reference_file=str(reference_file.relative_to(output_dir)),
                reference_summary=reference_summary(arrays),
                reference_status="complete" if "geometry" in arrays else "pending",
            )
            attempts, selected = collect_episode(
                inputs,
                arrays,
                replay_index,
                output_dir / "replays" / task / f"episode{episode}",
                timeout_seconds,
                attempts=entry["attempts"],
            )
            np.savez(reference_file, **arrays)
            entry.update(
                reference_status="complete",
                attempts=attempts,
                settle_steps=selected,
                checks=attempts[-1]["summary"]["checks"],
                reason="Evidence prepared; confirm functional admission and settling settings in the next review step.",
            )
            logger.info(
                "[%d/%d] %s/episode%d: GT complete, recovery pending, proposed settle_steps=%s",
                number,
                len(included),
                task,
                episode,
                selected,
            )
            write_json(output_dir / "review.json", result)
    except BaseException as exc:
        result["status"] = "interrupted"
        result["error"] = f"{type(exc).__name__}: {exc}"
        write_json(output_dir / "review.json", result)
        raise
    result["status"] = "complete"
    result["summary"] = {
        "reference_complete": sum(e["reference_status"] == "complete" for e in result["episodes"]),
        "reference_pending": sum(e["reference_status"] == "pending" for e in result["episodes"]),
        "recovery_pending": len(result["episodes"]),
    }
    write_json(output_dir / "review.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True).add_parser("review")
    command.add_argument("--source-export-dir", type=Path, required=True)
    command.add_argument("--annotations-dir", type=Path, required=True)
    command.add_argument(
        "--output-dir", type=Path, required=True, help="New directory; existing output is never overwritten."
    )
    command.add_argument(
        "--lerobot-root", type=Path, help="Concrete repo; defaults to HF_LEROBOT_HOME/repo_id or ../lerobot/repo_id."
    )
    command.add_argument(
        "--replay-dir",
        type=Path,
        action="append",
        default=[],
        help="Search recursively for reusable replay.json files; repeatable.",
    )
    command.add_argument("--replay-timeout-seconds", type=float, default=600)
    args = parser.parse_args()
    if not np.isfinite(args.replay_timeout_seconds) or args.replay_timeout_seconds <= 0:
        parser.error("--replay-timeout-seconds must be finite and positive.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    result = review(
        args.source_export_dir,
        args.annotations_dir,
        args.output_dir,
        lerobot_root=args.lerobot_root,
        replay_dirs=args.replay_dir,
        timeout_seconds=args.replay_timeout_seconds,
    )
    logger.info("Wrote %s: %s", args.output_dir / "review.json", result["summary"])


if __name__ == "__main__":
    main()
