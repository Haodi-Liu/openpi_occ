from types import SimpleNamespace
from unittest import mock

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from openpi.models import model as _model
from openpi.shared import checkpoint_fingerprint
from openpi.shared import normalize
from openpi.training import checkpoints
from openpi.training import config as _config
from openpi.training import oracle_phase_sidecar as oracle
from openpi.training import utils as training_utils


def _toy_model(vlm_value: float, action_value: float) -> nnx.Dict:
    return nnx.Dict(
        PaliGemma=nnx.Dict(img=nnx.Dict(kernel=nnx.Param(jnp.array([vlm_value])))),
        action_in_proj=nnx.Dict(kernel=nnx.Param(jnp.array([action_value]))),
    )


def _training_state(ema_decay):
    model_def, params = nnx.split(_toy_model(3.0, 3.0))
    ema_params = nnx.state(_toy_model(2.0, 2.0)) if ema_decay is not None else None
    tx = optax.adam(0.1)
    _, opt_state = tx.update(jax.tree.map(jnp.ones_like, params), tx.init(params), params)
    return training_utils.TrainState(
        step=jnp.array(5),
        params=params,
        model_def=model_def,
        opt_state=opt_state,
        tx=tx,
        ema_decay=ema_decay,
        ema_params=ema_params,
    )


@pytest.mark.parametrize(("use_oracle", "ema_decay"), [(False, 0.999), (True, None), (True, 0.999)])
def test_checkpoint_exports_inference_weights_and_restores_training_state(tmp_path, use_oracle, ema_decay):
    state = _training_state(ema_decay)
    provenance = None
    if use_oracle:
        source_params = nnx.state(_toy_model(1.0, 1.0))
        provenance = {
            "action_trainable_protocol": oracle.FULL_MODEL_TRAINABLE_PROTOCOL,
            "source_vlm_fingerprint": checkpoint_fingerprint.fingerprint_frozen_vlm(source_params),
            "source_action_fingerprint": checkpoint_fingerprint.fingerprint_trainable_action(source_params),
        }
    data_config = _config.DataConfig(
        checkpoint_provenance=provenance,
        asset_id="local/rlbench",
        norm_stats={"state": normalize.NormStats(mean=np.zeros(1), std=np.ones(1))},
    )
    data_loader = SimpleNamespace(data_config=lambda: data_config)
    root = tmp_path / "checkpoints"
    manager, _ = checkpoints.initialize_checkpoint_dir(root, keep_period=None, overwrite=False, resume=False)
    with manager:
        checkpoints.save_state(manager, state, data_loader, step=5)
        manager.wait_until_finished()
        step_dir = checkpoints.validate_local_orbax_step(root / "5", require_train_state=True)
        restored = checkpoints.restore_state(manager, jax.tree.map(jnp.zeros_like, state), data_loader, step=5)

    exported = _model.restore_params(step_dir / "params", restore_type=np.ndarray, dtype=jnp.bfloat16)
    stats = checkpoints.load_norm_stats(step_dir / "assets", data_config.asset_id)
    np.testing.assert_array_equal(stats["state"].std, data_config.norm_stats["state"].std)
    expected_params = state.ema_params if ema_decay is not None else state.params
    expected_action = checkpoint_fingerprint.fingerprint_trainable_action(expected_params)
    assert checkpoint_fingerprint.fingerprint_trainable_action(exported) == expected_action
    expected_vlm = checkpoint_fingerprint.fingerprint_frozen_vlm(expected_params)
    assert checkpoint_fingerprint.fingerprint_frozen_vlm(exported) == expected_vlm
    if use_oracle:
        saved = checkpoint_fingerprint.load_checkpoint_provenance(step_dir)
        assert "schema_version" not in saved
        assert saved["action_trainable_protocol"] == oracle.FULL_MODEL_TRAINABLE_PROTOCOL
        assert saved["checkpoint_vlm_fingerprint"] == expected_vlm
        assert saved["checkpoint_action_fingerprint"] == expected_action
    else:
        assert not (step_dir / "assets" / checkpoint_fingerprint.CHECKPOINT_PROVENANCE_PATH).exists()

    assert jax.tree.structure(restored) == jax.tree.structure(state)
    for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_checkpoint_rejects_retired_training_protocol():
    config = _config.DataConfig(checkpoint_provenance={"action_trainable_protocol": "pi05_action_allowlist"})
    manager = mock.Mock()
    with pytest.raises(ValueError, match="Unsupported action_trainable_protocol"):
        checkpoints.save_state(manager, _training_state(None), SimpleNamespace(data_config=lambda: config), step=5)
    manager.save.assert_not_called()
