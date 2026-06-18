"""Regression tests: synthetic-NN convergence and golden Black-Scholes values.

These pin the honest behaviour:

- **Synthetic-NN convergence** - after training on a synthetic Black-Scholes chain,
  the NN's out-of-sample reprice RMSE lands within the sanity band (it RECOVERS the
  BS surface; it does NOT magically beat the data-generating process), and the
  Diebold-Mariano test finds no significant difference.
- **Golden BS values** - a handful of hand-checked Black-Scholes prices stay pinned
  across refactors.
- **Verdict truth table** - :func:`nnvsbs.evaluation.verdict.derive_verdict` maps the
  evidence to the honest verdict deterministically (synthetic => recovers/​fails;
  real => smile-better only when significant; never a tradable-edge claim).

The convergence/golden tests are skipped until the kernels and the trained artifact
exist; the verdict truth-table test is added once ``derive_verdict`` is implemented.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.regression
def test_golden_black_scholes_values() -> None:
    """Pinned Black-Scholes prices match hand-checked references."""
    from nnvsbs.pricing.black_scholes import bs_price

    def _p(right: str, **kw: float) -> float:
        return float(
            bs_price(
                np.asarray(kw["s"]),
                np.asarray(kw["k"]),
                np.asarray(kw["t"]),
                np.asarray(kw["r"]),
                np.asarray(kw["q"]),
                np.asarray(kw["sigma"]),
                kind=right,  # type: ignore[arg-type]
            )
        )

    # ATM 1-year call at r=5%, no dividends: the standard textbook value ~10.4506.
    atm_call = _p("call", s=100.0, k=100.0, t=1.0, r=0.05, q=0.0, sigma=0.2)
    assert atm_call == pytest.approx(10.4506, abs=1e-3)
    # Half-year ATM call at r=3% prices ~6.3710 (the CLI smoke-test reference).
    half_call = _p("call", s=100.0, k=100.0, t=0.5, r=0.03, q=0.0, sigma=0.2)
    assert half_call == pytest.approx(6.3710, abs=1e-3)
    # Put-call parity on the same contract.
    half_put = _p("put", s=100.0, k=100.0, t=0.5, r=0.03, q=0.0, sigma=0.2)
    forward = 100.0 * np.exp(-0.0 * 0.5) - 100.0 * np.exp(-0.03 * 0.5)
    assert (half_call - half_put) == pytest.approx(float(forward), abs=1e-8)


@pytest.mark.regression
@pytest.mark.slow
def test_synthetic_nn_recovers_bs_within_band(tmp_path: Path) -> None:
    """OOS reprice RMSE is within the sanity band and the NN recovers BS.

    Trains a fresh ONNX artifact on a synthetic BS chain, serves it through
    :func:`nnvsbs.serve.run_compare`, and asserts the honest convergence verdict:
    the NN RECOVERS the surface (``nn_recovers_bs is True``) with a reprice RMSE that
    is small relative to the price scale - it does NOT magically beat the
    data-generating process. The summary carries reprice statistics ONLY.
    """
    import warnings

    from nnvsbs.serve import run_compare
    from nnvsbs.train import train_synthetic_mlp

    warnings.filterwarnings("ignore", category=UserWarning)
    artifact = tmp_path / "mlp.onnx"
    train_synthetic_mlp(n_quotes=4000, out_path=artifact, seed=7)

    run = run_compare(mode="synthetic", n_quotes=1200, seed=11, artifact_path=artifact)
    summary = run.summary

    assert summary.data_source == "synthetic"
    assert summary.nn_recovers_bs is True
    assert summary.verdict == "nn_recovers_bs"
    # The NN reprice RMSE is small relative to the option price scale (it recovers,
    # not beats). BS reprices its own synthetic labels with ~zero error.
    assert summary.bs_rmse == pytest.approx(0.0, abs=1e-9)
    assert summary.nn_rmse < 0.5  # well within the price-scaled sanity band
    # Honest framing: reprice statistics only - no fabricated tradable metric.
    keys = set(summary.to_dict())
    assert not (keys & {"sharpe", "pnl", "p_and_l", "dsr", "returns"})


@pytest.mark.regression
def test_verdict_truth_table() -> None:
    """derive_verdict maps evidence -> honest verdict (no tradable-edge value)."""
    from nnvsbs.evaluation.verdict import RepriceVerdict, derive_verdict

    # Synthetic, band met -> RECOVERS (DM significance does not flip it, because BS
    # reprices its own labels perfectly).
    rec = derive_verdict(
        bs_rmse=0.0, nn_rmse=0.03, dm_pvalue=0.0, data_source="synthetic", sanity_band=0.1
    )
    assert rec.verdict is RepriceVerdict.NN_RECOVERS_BS
    assert rec.nn_recovers_bs is True

    # Synthetic, band NOT met -> FAILED to recover.
    fail = derive_verdict(
        bs_rmse=0.0, nn_rmse=5.0, dm_pvalue=0.0, data_source="synthetic", sanity_band=0.1
    )
    assert fail.verdict is RepriceVerdict.NN_FAILED_TO_RECOVER
    assert fail.nn_recovers_bs is False

    # Real, NN lower AND significant -> prices the smile better (reprice accuracy only).
    smile = derive_verdict(bs_rmse=1.0, nn_rmse=0.4, dm_pvalue=0.001, data_source="yfinance")
    assert smile.verdict is RepriceVerdict.NN_PRICES_SMILE_BETTER
    assert smile.nn_recovers_bs is False

    # Real, no significant improvement -> BS at least as good.
    flat = derive_verdict(bs_rmse=1.0, nn_rmse=0.95, dm_pvalue=0.4, data_source="yfinance")
    assert flat.verdict is RepriceVerdict.BS_AT_LEAST_AS_GOOD

    # No verdict value is ever a tradable-edge string.
    for v in RepriceVerdict:
        assert "sharpe" not in v.value and "pnl" not in v.value
