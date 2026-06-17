"""Property tests (Hypothesis): the pricing and leakage invariants.

These encode the correctness guards from the brief as property-based tests:

- **Put-call parity** ``C - P = S e^{-qT} - K e^{-rT}`` holds for all valid params.
- **Black-Scholes monotonicity** — a call price is non-decreasing in spot ``S``.
- **No-IV-in-features** — :func:`nnvsbs.features.build.assert_no_leakage` rejects any
  implied-vol / price column reaching the model.
- **Quote-date split has no future-in-train** — the test fold is strictly later than
  the train fold.
- **Scaler fit-on-train-only** — perturbing future (test-fold) rows does not change
  the fitted scaler statistics.

Authors wire each body to ``hypothesis.given`` with the relevant strategies (the
``hypothesis`` dependency ships in the ``[dev]`` extra). They are skipped until the
kernels are implemented; the ``synthetic_chain`` fixture supplies a leakage-test
panel.
"""

from __future__ import annotations

import pytest


@pytest.mark.property
@pytest.mark.skip(reason="awaiting bs_price implementation (stub raises NotImplementedError)")
def test_put_call_parity() -> None:
    """C - P == S e^{-qT} - K e^{-rT} for all valid parameters (to 1e-10)."""
    raise NotImplementedError


@pytest.mark.property
@pytest.mark.skip(reason="awaiting bs_price implementation (stub raises NotImplementedError)")
def test_call_price_monotone_in_spot() -> None:
    """A European call price is non-decreasing in the underlying spot S."""
    raise NotImplementedError


@pytest.mark.property
@pytest.mark.skip(
    reason="awaiting assert_no_leakage implementation (stub raises NotImplementedError)"
)
def test_no_iv_in_features_is_rejected() -> None:
    """assert_no_leakage raises if any implied-vol / price column is present."""
    raise NotImplementedError


@pytest.mark.property
@pytest.mark.skip(
    reason="awaiting quote_date_group_split implementation (stub raises NotImplementedError)"
)
def test_quote_date_split_has_no_future_in_train() -> None:
    """max(quote_date[train]) < min(quote_date[test]) for every split."""
    raise NotImplementedError


@pytest.mark.property
@pytest.mark.skip(reason="awaiting MLP pipeline implementation (stub raises NotImplementedError)")
def test_scaler_fit_on_train_only_is_future_invariant() -> None:
    """Perturbing future (test-fold) rows leaves the fitted scaler unchanged."""
    raise NotImplementedError
