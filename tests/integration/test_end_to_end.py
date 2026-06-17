"""Integration test: end-to-end synthetic train -> ONNX -> serve -> compare.

The full happy path: generate a synthetic Black-Scholes chain, fit the sklearn MLP
Pipeline (scaler-on-train-only), export it to ONNX via skl2onnx, then serve it via
onnxruntime through :func:`nnvsbs.serve.run_compare` and assert the JSON-safe
summary and the two figures are well-formed — and that the summary carries reprice
stats only (no Sharpe / P&L / DSR).

Skipped until the train/serve kernels and the committed artifact exist.
"""

from __future__ import annotations

import pytest


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.skip(reason="awaiting train_synthetic_mlp + run_compare + ONNX artifact")
def test_synthetic_train_export_serve_compare() -> None:
    """Train -> export ONNX -> serve -> compare yields a well-formed CompareRun."""
    # Authors: train_synthetic_mlp(out_path=tmp), then run_compare(mode="synthetic",
    # artifact_path=tmp); assert run.summary.nn_recovers_bs is True, both figures
    # have {"data", "layout"} keys, and no Sharpe/P&L key is present.
    raise NotImplementedError
