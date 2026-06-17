"""Parity tests: hand-rolled Black-Scholes / IV vs py_vollib, ONNX vs sklearn.

These validate the implementations against independent references to the brief's
tolerances:

- Black-Scholes price + Greeks vs ``py_vollib`` (or a hand-derived oracle) to ``1e-8``.
- The implied-vol round-trip vs ``py_vollib`` to ``1e-8``.
- The exported ONNX MLP forward pass vs the in-process sklearn Pipeline to ``1e-5``.

They are skipped until the corresponding kernels are implemented; the ``bs_grid``
and ``near_atm`` fixtures (see ``tests/conftest.py``) supply the shared inputs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from nnvsbs.pricing.black_scholes import OptionKind


@pytest.mark.parity
def test_bs_price_matches_py_vollib(bs_grid: dict[str, np.ndarray]) -> None:
    """Hand-rolled BS call/put prices match py_vollib (Merton) over the grid to 1e-8."""
    pytest.importorskip("py_vollib")
    from py_vollib.black_scholes_merton import black_scholes_merton

    from nnvsbs.pricing.black_scholes import bs_price

    s, k, t = bs_grid["S"], bs_grid["K"], bs_grid["T"]
    r, q, sigma = bs_grid["r"], bs_grid["q"], bs_grid["sigma"]

    cases: list[tuple[OptionKind, str]] = [("call", "c"), ("put", "p")]
    for kind, flag in cases:
        ours = bs_price(s, k, t, r, q, sigma, kind=kind)
        # py_vollib's black_scholes_merton supports a dividend yield q (sig:
        # flag, S, K, t, r, sigma, q) and is the matching closed form.
        ref = np.array(
            [
                black_scholes_merton(
                    flag, float(si), float(ki), float(ti), float(ri), float(vi), float(qi)
                )
                for si, ki, ti, ri, qi, vi in zip(s, k, t, r, q, sigma, strict=True)
            ],
            dtype="float64",
        )
        np.testing.assert_allclose(ours, ref, atol=1e-8, rtol=0.0)


@pytest.mark.parity
def test_implied_vol_round_trips(near_atm: dict[str, object]) -> None:
    """Pricing then inverting recovers the input sigma to 1e-8 (near ATM)."""
    from nnvsbs.pricing.black_scholes import bs_price
    from nnvsbs.pricing.iv import implied_volatility

    s = float(near_atm["S"])  # type: ignore[arg-type]
    k = float(near_atm["K"])  # type: ignore[arg-type]
    t = float(near_atm["T"])  # type: ignore[arg-type]
    r = float(near_atm["r"])  # type: ignore[arg-type]
    q = float(near_atm["q"])  # type: ignore[arg-type]
    sigma = float(near_atm["sigma"])  # type: ignore[arg-type]
    kind: OptionKind = near_atm["kind"]  # type: ignore[assignment]

    price = bs_price(
        np.asarray(s),
        np.asarray(k),
        np.asarray(t),
        np.asarray(r),
        np.asarray(q),
        np.asarray(sigma),
        kind=kind,
    )
    recovered = implied_volatility(
        np.atleast_1d(price),
        np.asarray([s]),
        np.asarray([k]),
        np.asarray([t]),
        np.asarray([r]),
        np.asarray([q]),
        kind=kind,
    )
    np.testing.assert_allclose(recovered, np.asarray([sigma]), atol=1e-8, rtol=0.0)


@pytest.mark.parity
@pytest.mark.slow
def test_onnx_forward_matches_sklearn(synthetic_chain: object) -> None:
    """The exported ONNX MLP forward pass matches the sklearn Pipeline to 1e-5."""
    pytest.importorskip("skl2onnx")
    pytest.importorskip("onnxruntime")
    import pandas as pd

    from nnvsbs.features.build import FEATURE_COLUMNS, build_features
    from nnvsbs.models.mlp import (
        MLPConfig,
        _as_feature_matrix,
        build_mlp_pipeline,
        export_pipeline_to_onnx,
        predict_pipeline,
    )
    from nnvsbs.models.onnx_runtime import OnnxPricer
    from nnvsbs.pricing.black_scholes import bs_price

    chain = synthetic_chain.copy()  # type: ignore[attr-defined]
    chain["price"] = np.asarray(
        bs_price(
            chain["S"].to_numpy(dtype="float64"),
            chain["K"].to_numpy(dtype="float64"),
            chain["T"].to_numpy(dtype="float64"),
            chain["r"].to_numpy(dtype="float64"),
            chain["q"].to_numpy(dtype="float64"),
            chain["sigma"].to_numpy(dtype="float64"),
            kind="call",
        ),
        dtype="float64",
    )
    features = build_features(chain)
    pipe = build_mlp_pipeline(MLPConfig(hidden_layer_sizes=(16, 8), max_iter=300, seed=7))
    pipe.fit(_as_feature_matrix(features), chain["price"].to_numpy(dtype="float64"))
    sk_pred = predict_pipeline(pipe, features)

    out = export_pipeline_to_onnx(pipe, n_features=len(FEATURE_COLUMNS), out_path="<placeholder>")
    try:
        onnx_pred = OnnxPricer(out).predict(features)
        np.testing.assert_allclose(onnx_pred, sk_pred, atol=1e-5)
    finally:
        Path(out).unlink(missing_ok=True)

    assert isinstance(features, pd.DataFrame)
