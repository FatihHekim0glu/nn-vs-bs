"""Regression tests: synthetic-NN convergence and golden Black-Scholes values.

These pin the honest behaviour:

- **Synthetic-NN convergence** — after training on a synthetic Black-Scholes chain,
  the NN's out-of-sample reprice RMSE lands within the sanity band (it RECOVERS the
  BS surface; it does NOT magically beat the data-generating process), and the
  Diebold-Mariano test finds no significant difference.
- **Golden BS values** — a handful of hand-checked Black-Scholes prices stay pinned
  across refactors.
- **Verdict truth table** — :func:`nnvsbs.evaluation.verdict.derive_verdict` maps the
  evidence to the honest verdict deterministically (synthetic => recovers/​fails;
  real => smile-better only when significant; never a tradable-edge claim).

The convergence/golden tests are skipped until the kernels and the trained artifact
exist; the verdict truth-table test is added once ``derive_verdict`` is implemented.
"""

from __future__ import annotations

import pytest


@pytest.mark.regression
@pytest.mark.skip(reason="awaiting bs_price golden values (stub raises NotImplementedError)")
def test_golden_black_scholes_values() -> None:
    """Pinned Black-Scholes prices match hand-checked references."""
    raise NotImplementedError


@pytest.mark.regression
@pytest.mark.slow
@pytest.mark.skip(reason="awaiting train_synthetic_mlp + ONNX artifact")
def test_synthetic_nn_recovers_bs_within_band() -> None:
    """OOS reprice RMSE is within the sanity band and DM is not significant."""
    raise NotImplementedError


@pytest.mark.regression
@pytest.mark.skip(reason="awaiting derive_verdict implementation (stub raises NotImplementedError)")
def test_verdict_truth_table() -> None:
    """derive_verdict maps evidence -> honest verdict (no tradable-edge value)."""
    raise NotImplementedError
