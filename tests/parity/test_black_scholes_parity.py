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

import numpy as np
import pytest


@pytest.mark.parity
@pytest.mark.skip(reason="awaiting bs_price/bs_* implementation (stub raises NotImplementedError)")
def test_bs_price_matches_py_vollib(bs_grid: dict[str, np.ndarray]) -> None:
    """Hand-rolled BS call/put prices match py_vollib over the grid to 1e-8."""
    # Authors: import bs_price, compute over bs_grid, compare to
    # py_vollib.black_scholes.black_scholes within atol=1e-8.
    raise NotImplementedError


@pytest.mark.parity
@pytest.mark.skip(
    reason="awaiting implied_volatility implementation (stub raises NotImplementedError)"
)
def test_implied_vol_round_trips(near_atm: dict[str, object]) -> None:
    """Pricing then inverting recovers the input sigma to 1e-8 (near ATM)."""
    # Authors: price near_atm with bs_price, invert with implied_volatility,
    # assert recovered sigma == near_atm["sigma"] within atol=1e-8.
    raise NotImplementedError


@pytest.mark.parity
@pytest.mark.skip(reason="awaiting MLP fit + skl2onnx export + onnxruntime serve")
def test_onnx_forward_matches_sklearn() -> None:
    """The exported ONNX MLP forward pass matches the sklearn Pipeline to 1e-5."""
    # Authors: fit build_mlp_pipeline on a small chain, export_pipeline_to_onnx,
    # compare OnnxPricer.predict to predict_pipeline within atol=1e-5.
    raise NotImplementedError
