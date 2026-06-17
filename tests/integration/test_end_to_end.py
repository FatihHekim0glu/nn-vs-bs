"""Integration test: end-to-end synthetic train -> ONNX -> serve -> compare.

The full happy path: generate a synthetic Black-Scholes chain, fit the sklearn MLP
Pipeline (scaler-on-train-only), export it to ONNX via skl2onnx, then serve it via
onnxruntime through :func:`nnvsbs.serve.run_compare` and assert the JSON-safe
summary and the two figures are well-formed — and that the summary carries reprice
stats only (no Sharpe / P&L / DSR).

Skipped until the train/serve kernels and the committed artifact exist.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pytest


@pytest.mark.integration
@pytest.mark.slow
def test_synthetic_train_export_serve_compare(tmp_path: Path) -> None:
    """Train -> export ONNX -> serve -> compare yields a well-formed CompareRun."""
    pytest.importorskip("skl2onnx")
    pytest.importorskip("onnxruntime")

    from nnvsbs.serve import CompareRun, run_compare, run_nn_vs_bs
    from nnvsbs.train import train_synthetic_mlp

    warnings.filterwarnings("ignore", category=UserWarning)

    # 1. Train the MLP on a synthetic BS chain and export the ONNX artifact.
    artifact = tmp_path / "nn_vs_bs_mlp.onnx"
    result = train_synthetic_mlp(n_quotes=3000, out_path=artifact, seed=7)
    assert result.artifact_path == artifact
    assert artifact.is_file()

    # 2. Serve the committed ONNX through run_compare (onnxruntime ONLY, no torch).
    run = run_compare(mode="synthetic", n_quotes=900, seed=13, artifact_path=artifact)
    assert isinstance(run, CompareRun)

    # 3. The honest convergence verdict: the NN RECOVERS the BS surface.
    summary = run.summary
    assert summary.nn_recovers_bs is True
    assert summary.verdict == "nn_recovers_bs"
    assert summary.data_source == "synthetic"
    assert summary.n_quotes > 0

    # 4. Both figures are well-formed Plotly {data, layout} dicts.
    for figure in (run.smile_figure, run.error_by_moneyness_figure):
        assert set(figure) >= {"data", "layout"}
        assert isinstance(figure["data"], list)

    # 5. REPRICE statistics ONLY — never a fabricated tradable metric.
    payload = run.to_dict()
    flat_keys = set(payload["summary"])
    assert not (flat_keys & {"sharpe", "pnl", "p_and_l", "dsr", "returns"})

    # 6. The run_nn_vs_bs facade the backend router calls works the same way.
    via_facade = run_nn_vs_bs("synthetic", {"n_quotes": 400, "artifact_path": artifact}, seed=13)
    assert via_facade.summary.nn_recovers_bs is True
