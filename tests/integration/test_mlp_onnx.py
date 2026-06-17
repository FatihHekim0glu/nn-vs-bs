"""Tests for the MLP train/export path and the ONNX serve path.

Covers this group's model contract:

- **build_mlp_pipeline** produces a ``StandardScaler -> MLPRegressor`` Pipeline.
- **fit-on-train-only** — perturbing test-fold (future) rows leaves the fitted
  scaler statistics unchanged (the scaler never sees the test fold).
- **MLP fits the synthetic chain** to a reasonable RMSE (it RECOVERS the BS
  surface — a sanity check, not an edge).
- **ONNX vs sklearn parity** — the exported graph matches the in-process Pipeline
  to ``1e-5``.
- **OnnxPricer** loads and runs a tiny committed fixture ONNX and shape-matches.

The MLP fit is real but small (capped iterations); marked ``slow`` so the fast
suite can skip it. ``scikit-learn``/``skl2onnx``/``onnxruntime`` come from the dev
extra (NO torch).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nnvsbs._exceptions import ArtifactError, ValidationError
from nnvsbs.features.build import FEATURE_COLUMNS, build_features
from nnvsbs.models.mlp import (
    MLPConfig,
    _as_feature_matrix,
    build_mlp_pipeline,
    export_pipeline_to_onnx,
    predict_pipeline,
)
from nnvsbs.models.onnx_runtime import OnnxPricer, default_artifact_path


def _labeled_chain(synthetic_chain: pd.DataFrame) -> pd.DataFrame:
    """Fill the fixture's placeholder ``price`` with the exact BS label."""
    from nnvsbs.pricing.black_scholes import bs_price

    chain = synthetic_chain.copy()
    prices = bs_price(
        chain["S"].to_numpy(dtype="float64"),
        chain["K"].to_numpy(dtype="float64"),
        chain["T"].to_numpy(dtype="float64"),
        chain["r"].to_numpy(dtype="float64"),
        chain["q"].to_numpy(dtype="float64"),
        chain["sigma"].to_numpy(dtype="float64"),
        kind="call",
    )
    chain["price"] = np.asarray(prices, dtype="float64")
    return chain


@pytest.mark.integration
def test_build_mlp_pipeline_has_scaler_then_mlp() -> None:
    """The Pipeline is a StandardScaler followed by an MLPRegressor."""
    pytest.importorskip("sklearn")
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(8,), max_iter=50, seed=7))
    steps = dict(pipe.named_steps)
    assert isinstance(steps["scaler"], StandardScaler)
    assert isinstance(steps["mlp"], MLPRegressor)
    assert steps["mlp"].hidden_layer_sizes == (8,)


@pytest.mark.integration
@pytest.mark.slow
def test_scaler_fit_on_train_only_is_future_invariant(synthetic_chain: pd.DataFrame) -> None:
    """Perturbing future (test-fold) rows does NOT change the fitted scaler stats.

    The scaler lives inside the Pipeline, so ``fit(X_train, y_train)`` fits it on the
    train fold only. We fit on the train fold, record the scaler mean/scale, then
    re-fit on a copy whose TEST-fold rows are wildly perturbed: the fitted scaler is
    identical because the test fold never reached ``fit``.
    """
    pytest.importorskip("sklearn")
    from nnvsbs.features.build import quote_date_group_split

    chain = _labeled_chain(synthetic_chain)
    features = build_features(chain)
    train_idx, test_idx = quote_date_group_split(chain["quote_date"])

    matrix = _as_feature_matrix(features)
    y = chain["price"].to_numpy(dtype="float64")

    cfg = MLPConfig(hidden_layer_sizes=(8,), max_iter=60, seed=7)
    pipe = build_mlp_pipeline(cfg)
    pipe.fit(matrix[train_idx], y[train_idx])
    scaler = pipe.named_steps["scaler"]
    mean_before = np.array(scaler.mean_, copy=True)
    scale_before = np.array(scaler.scale_, copy=True)

    # Perturb only the test-fold rows of a fresh matrix, re-fit on the SAME train fold.
    perturbed = matrix.copy()
    perturbed[test_idx] += 1_000.0
    pipe2 = build_mlp_pipeline(cfg)
    pipe2.fit(perturbed[train_idx], y[train_idx])
    scaler2 = pipe2.named_steps["scaler"]

    np.testing.assert_array_equal(scaler2.mean_, mean_before)
    np.testing.assert_array_equal(scaler2.scale_, scale_before)


@pytest.mark.integration
@pytest.mark.slow
def test_mlp_fits_synthetic_chain_to_reasonable_rmse(synthetic_chain: pd.DataFrame) -> None:
    """The MLP RECOVERS the BS surface to a reasonable in-sample RMSE (sanity check)."""
    pytest.importorskip("sklearn")
    chain = _labeled_chain(synthetic_chain)
    features = build_features(chain)
    y = chain["price"].to_numpy(dtype="float64")

    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(64, 32), max_iter=2000, seed=7))
    pipe.fit(_as_feature_matrix(features), y)
    preds = predict_pipeline(pipe, features)
    rmse = float(np.sqrt(np.mean((preds - y) ** 2)))
    price_scale = float(np.mean(np.abs(y)))
    # It can only MATCH the data-generating BS surface; a loose band proves it is
    # learning the surface, not that it "beats" BS (impossible on BS-generated data).
    assert rmse < 0.25 * price_scale


@pytest.mark.parity
@pytest.mark.slow
def test_onnx_forward_matches_sklearn(synthetic_chain: pd.DataFrame) -> None:
    """The exported ONNX MLP forward pass matches the sklearn Pipeline to 1e-5."""
    pytest.importorskip("skl2onnx")
    pytest.importorskip("onnxruntime")

    chain = _labeled_chain(synthetic_chain)
    features = build_features(chain)
    y = chain["price"].to_numpy(dtype="float64")

    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(16, 8), max_iter=300, seed=7))
    pipe.fit(_as_feature_matrix(features), y)
    sk_pred = predict_pipeline(pipe, features)

    out = export_pipeline_to_onnx(pipe, n_features=len(FEATURE_COLUMNS), out_path="<placeholder>")
    try:
        onnx_pred = OnnxPricer(out).predict(features)
        np.testing.assert_allclose(onnx_pred, sk_pred, atol=1e-5)
        assert onnx_pred.shape == (features.shape[0],)
    finally:
        Path(out).unlink(missing_ok=True)


@pytest.mark.parity
def test_export_rejects_unfitted_pipeline() -> None:
    """Exporting an unfitted Pipeline is a ValidationError (not a crash)."""
    pytest.importorskip("skl2onnx")
    unfit = build_mlp_pipeline()
    with pytest.raises(ValidationError):
        export_pipeline_to_onnx(unfit, n_features=len(FEATURE_COLUMNS), out_path="x.onnx")


@pytest.mark.parity
def test_export_rejects_non_positive_n_features() -> None:
    """A non-positive feature count is a ValidationError."""
    pytest.importorskip("skl2onnx")
    pipe = build_mlp_pipeline()
    with pytest.raises(ValidationError):
        export_pipeline_to_onnx(pipe, n_features=0, out_path="x.onnx")


@pytest.fixture
def tiny_onnx(tmp_path: Path) -> Path:
    """A minimal committed-style ONNX MLP fixture: fit on 2 features, export, return path."""
    pytest.importorskip("skl2onnx")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(40, 2)).astype("float64")
    target = x[:, 0] * 2.0 - x[:, 1]
    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(4,), max_iter=100, seed=7))
    pipe.fit(x, target)
    return export_pipeline_to_onnx(pipe, n_features=2, out_path=tmp_path / "tiny.onnx")


@pytest.mark.integration
def test_onnx_pricer_loads_and_runs_tiny_fixture(tiny_onnx: Path) -> None:
    """OnnxPricer loads a tiny fixture ONNX, runs it, and shape-matches the input."""
    pytest.importorskip("onnxruntime")
    pricer = OnnxPricer(tiny_onnx)
    x = np.array([[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]], dtype="float64")
    preds = pricer.predict(x)
    assert preds.shape == (3,)
    assert preds.dtype == np.float64
    assert np.all(np.isfinite(preds))


@pytest.mark.integration
def test_onnx_pricer_load_is_idempotent(tiny_onnx: Path) -> None:
    """Calling load() twice reuses the same session (lazy + idempotent)."""
    pytest.importorskip("onnxruntime")
    pricer = OnnxPricer(tiny_onnx)
    pricer.load()
    session_id = id(pricer._session)
    pricer.load()
    assert id(pricer._session) == session_id


@pytest.mark.integration
def test_onnx_pricer_missing_artifact_raises(tmp_path: Path) -> None:
    """A missing artifact path raises ArtifactError on load()."""
    pytest.importorskip("onnxruntime")
    with pytest.raises(ArtifactError):
        OnnxPricer(tmp_path / "does_not_exist.onnx").load()


@pytest.mark.integration
def test_onnx_pricer_rejects_non_2d_input(tiny_onnx: Path) -> None:
    """A 1-D feature vector (wrong rank) is an ArtifactError."""
    pytest.importorskip("onnxruntime")
    pricer = OnnxPricer(tiny_onnx)
    with pytest.raises(ArtifactError):
        pricer.predict(np.array([1.0, 0.0], dtype="float64"))


@pytest.mark.integration
def test_predict_pipeline_accepts_raw_ndarray(synthetic_chain: pd.DataFrame) -> None:
    """predict_pipeline coerces a raw 2-D ndarray (not just a DataFrame)."""
    pytest.importorskip("sklearn")
    chain = _labeled_chain(synthetic_chain)
    features = build_features(chain)
    y = chain["price"].to_numpy(dtype="float64")
    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(8,), max_iter=80, seed=7))
    pipe.fit(_as_feature_matrix(features), y)

    as_array = features.to_numpy(dtype="float64")
    preds = predict_pipeline(pipe, as_array)
    assert preds.shape == (features.shape[0],)
    assert preds.dtype == np.float64


@pytest.mark.integration
def test_onnx_pricer_corrupt_artifact_raises(tmp_path: Path) -> None:
    """A present-but-corrupt .onnx file surfaces as an ArtifactError on load()."""
    pytest.importorskip("onnxruntime")
    corrupt = tmp_path / "corrupt.onnx"
    corrupt.write_bytes(b"not a valid onnx graph")
    pricer = OnnxPricer(corrupt)
    # The recorded path is exposed before any (failing) session creation.
    assert pricer.artifact_path == corrupt
    with pytest.raises(ArtifactError):
        pricer.load()


@pytest.mark.unit
def test_default_artifact_path_is_pure() -> None:
    """default_artifact_path is pure path arithmetic (no existence check / heavy import)."""
    path = default_artifact_path()
    assert path.name == "nn_vs_bs_mlp.onnx"
    assert path.parent.name == "artifacts"
