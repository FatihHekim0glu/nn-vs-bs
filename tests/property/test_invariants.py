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

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nnvsbs.pricing.black_scholes import bs_price


def _a(value: float) -> np.ndarray:
    """Wrap a scalar as a 0-D float64 array (the kernel's ``FloatArray`` input)."""
    return np.asarray(value, dtype="float64")


# Strategies for economically sensible Black-Scholes parameters.
_spot = st.floats(min_value=1.0, max_value=1_000.0, allow_nan=False, allow_infinity=False)
_strike = st.floats(min_value=1.0, max_value=1_000.0, allow_nan=False, allow_infinity=False)
_expiry = st.floats(min_value=1e-3, max_value=10.0, allow_nan=False, allow_infinity=False)
_rate = st.floats(min_value=-0.05, max_value=0.20, allow_nan=False, allow_infinity=False)
_div = st.floats(min_value=0.0, max_value=0.10, allow_nan=False, allow_infinity=False)
_vol = st.floats(min_value=1e-3, max_value=2.0, allow_nan=False, allow_infinity=False)


@pytest.mark.property
@settings(max_examples=300, deadline=None)
@given(s=_spot, k=_strike, t=_expiry, r=_rate, q=_div, sigma=_vol)
def test_put_call_parity(s: float, k: float, t: float, r: float, q: float, sigma: float) -> None:
    """C - P == S e^{-qT} - K e^{-rT} for all valid parameters (to 1e-10)."""
    sa, ka, ta, ra, qa, va = _a(s), _a(k), _a(t), _a(r), _a(q), _a(sigma)
    call = float(bs_price(sa, ka, ta, ra, qa, va, kind="call"))
    put = float(bs_price(sa, ka, ta, ra, qa, va, kind="put"))
    forward_value = s * np.exp(-q * t) - k * np.exp(-r * t)
    assert call - put == pytest.approx(forward_value, abs=1e-10)


@pytest.mark.property
@settings(max_examples=300, deadline=None)
@given(
    s=st.floats(min_value=1.0, max_value=900.0, allow_nan=False, allow_infinity=False),
    bump=st.floats(min_value=1e-2, max_value=100.0, allow_nan=False, allow_infinity=False),
    k=_strike,
    t=_expiry,
    r=_rate,
    q=_div,
    sigma=_vol,
)
def test_call_price_monotone_in_spot(
    s: float, bump: float, k: float, t: float, r: float, q: float, sigma: float
) -> None:
    """A European call price is non-decreasing in the underlying spot S."""
    ka, ta, ra, qa, va = _a(k), _a(t), _a(r), _a(q), _a(sigma)
    lo = float(bs_price(_a(s), ka, ta, ra, qa, va, kind="call"))
    hi = float(bs_price(_a(s + bump), ka, ta, ra, qa, va, kind="call"))
    # Monotone non-decreasing; tiny negative slack absorbs float round-off.
    assert hi >= lo - 1e-9


@pytest.mark.property
@settings(max_examples=300, deadline=None)
@given(
    k=st.floats(min_value=1.0, max_value=900.0, allow_nan=False, allow_infinity=False),
    bump=st.floats(min_value=1e-2, max_value=100.0, allow_nan=False, allow_infinity=False),
    s=_spot,
    t=_expiry,
    r=_rate,
    q=_div,
    sigma=_vol,
)
def test_call_price_monotone_decreasing_in_strike(
    k: float, bump: float, s: float, t: float, r: float, q: float, sigma: float
) -> None:
    """A European call price is non-increasing in the strike K."""
    sa, ta, ra, qa, va = _a(s), _a(t), _a(r), _a(q), _a(sigma)
    lo_strike = float(bs_price(sa, _a(k), ta, ra, qa, va, kind="call"))
    hi_strike = float(bs_price(sa, _a(k + bump), ta, ra, qa, va, kind="call"))
    assert hi_strike <= lo_strike + 1e-9


@pytest.mark.property
@settings(max_examples=50, deadline=None)
@given(
    extra=st.sampled_from(
        sorted(
            {
                "iv",
                "implied_vol",
                "implied_volatility",
                "sigma",
                "sigma_implied",
                "price",
                # Renamed-IV / arbitrary smuggled columns the old blocklist would miss:
                "realized_vol_2",
                "smile_iv",
                "anything_else",
                "x",
            }
        )
    )
)
def test_no_iv_in_features_is_rejected(extra: str) -> None:
    """assert_no_leakage (positive allowlist) rejects ANY non-permitted column.

    The allowlist guard rejects any column outside :data:`FEATURE_COLUMNS`, so a leak
    cannot slip through by renaming — a relabeled IV or an arbitrary extra column is
    caught just like a literally-named ``iv``/``price`` column.
    """
    import pandas as pd

    from nnvsbs._exceptions import LeakageError
    from nnvsbs.features.build import FEATURE_COLUMNS, assert_no_leakage

    clean = pd.DataFrame({col: [0.0, 1.0] for col in FEATURE_COLUMNS})
    assert_no_leakage(clean)  # exactly the allowlist => no raise

    leaky = clean.copy()
    leaky[extra] = [0.2, 0.3]
    with pytest.raises(LeakageError):
        assert_no_leakage(leaky)


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(
    n_dates=st.integers(min_value=4, max_value=12),
    per_date=st.integers(min_value=1, max_value=6),
    train_frac=st.floats(min_value=0.3, max_value=0.8),
)
def test_quote_date_split_has_no_future_in_train(
    n_dates: int, per_date: int, train_frac: float
) -> None:
    """max(quote_date[train]) < min(quote_date[test]) for every split."""
    import pandas as pd

    from nnvsbs.features.build import quote_date_group_split

    dates = pd.bdate_range("2026-01-05", periods=n_dates)
    # Several contracts per quote date (same-day near-duplicates the split defends).
    quote_dates = pd.Series([d for d in dates for _ in range(per_date)])

    train_idx, test_idx = quote_date_group_split(quote_dates, train_frac=train_frac, embargo=1)
    values = quote_dates.to_numpy()
    # The test fold is strictly in the future of the train fold (no leakage), and the
    # two folds never overlap.
    assert values[train_idx].max() < values[test_idx].min()
    assert set(train_idx.tolist()).isdisjoint(test_idx.tolist())


@pytest.mark.property
@pytest.mark.slow
@settings(max_examples=5, deadline=None)
@given(bump=st.floats(min_value=10.0, max_value=10_000.0, allow_nan=False, allow_infinity=False))
def test_scaler_fit_on_train_only_is_future_invariant(bump: float) -> None:
    """Perturbing future (test-fold) rows leaves the fitted scaler unchanged."""
    pytest.importorskip("sklearn")
    import pandas as pd

    from nnvsbs.features.build import FEATURE_COLUMNS, quote_date_group_split
    from nnvsbs.models.mlp import MLPConfig, build_mlp_pipeline

    dates = pd.bdate_range("2026-01-05", periods=6)
    rng = np.random.default_rng(7)
    rows = []
    for d in dates:
        for _ in range(8):
            rows.append({"quote_date": d, **{c: float(rng.normal()) for c in FEATURE_COLUMNS}})
    frame = pd.DataFrame(rows)
    matrix = frame[list(FEATURE_COLUMNS)].to_numpy(dtype="float64")
    y = rng.normal(size=matrix.shape[0])
    train_idx, test_idx = quote_date_group_split(frame["quote_date"])

    cfg = MLPConfig(hidden_layer_sizes=(4,), max_iter=20, seed=7)
    pipe = build_mlp_pipeline(cfg)
    pipe.fit(matrix[train_idx], y[train_idx])
    scaler = pipe.named_steps["scaler"]
    mean_before = np.array(scaler.mean_, copy=True)
    scale_before = np.array(scaler.scale_, copy=True)

    perturbed = matrix.copy()
    perturbed[test_idx] += bump
    pipe2 = build_mlp_pipeline(cfg)
    pipe2.fit(perturbed[train_idx], y[train_idx])
    scaler2 = pipe2.named_steps["scaler"]

    # The scaler never saw the test fold, so perturbing it cannot move the fitted stats.
    np.testing.assert_array_equal(scaler2.mean_, mean_before)
    np.testing.assert_array_equal(scaler2.scale_, scale_before)
