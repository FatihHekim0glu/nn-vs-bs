"""Tests for the non-circular feature build and the leakage / split guards.

Covers the two correctness invariants this module enforces:

1. **No target-in-features** — :func:`assert_no_leakage` rejects any implied-vol /
   price column, and :func:`build_features` only ever emits the non-circular
   :data:`FEATURE_COLUMNS` (moneyness, T, r, q, realized vol).
2. **No future-in-train** — :func:`quote_date_group_split` returns folds whose test
   dates are strictly later than every train date, with an embargo at the boundary.

These use the seeded ``synthetic_chain`` fixture (a canonical panel with several
discrete ``quote_date`` groups) and a couple of small hand-built frames.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from nnvsbs._exceptions import InsufficientDataError, LeakageError, ValidationError
from nnvsbs.features.build import (
    ALLOWED_FEATURE_COLUMNS,
    FEATURE_COLUMNS,
    KNOWN_LEAKY_COLUMNS,
    _realized_vol_from_returns,
    _realized_vol_from_underlying_returns,
    assert_no_leakage,
    build_features,
    quote_date_group_split,
    realized_vol_for_chain,
)


@pytest.mark.unit
def test_build_features_emits_only_allowed_columns(synthetic_chain: pd.DataFrame) -> None:
    """The feature matrix has exactly the ordered non-circular columns."""
    feats = build_features(synthetic_chain)
    assert list(feats.columns) == list(FEATURE_COLUMNS)
    assert feats.shape == (synthetic_chain.shape[0], len(FEATURE_COLUMNS))
    # The feature set is exactly the allowlist — nothing extra (no IV/price column).
    assert set(feats.columns) == ALLOWED_FEATURE_COLUMNS
    assert not (set(feats.columns) & KNOWN_LEAKY_COLUMNS)


@pytest.mark.unit
def test_build_features_moneyness_is_strike_over_spot(synthetic_chain: pd.DataFrame) -> None:
    """``moneyness`` is exactly K / S and rows keep their input order."""
    feats = build_features(synthetic_chain)
    expected = synthetic_chain["K"].to_numpy() / synthetic_chain["S"].to_numpy()
    np.testing.assert_allclose(feats["moneyness"].to_numpy(), expected, rtol=0, atol=0)
    # Carried-through scalars match the source panel.
    np.testing.assert_array_equal(feats["T"].to_numpy(), synthetic_chain["T"].to_numpy())
    np.testing.assert_array_equal(feats["r"].to_numpy(), synthetic_chain["r"].to_numpy())
    np.testing.assert_array_equal(feats["q"].to_numpy(), synthetic_chain["q"].to_numpy())


@pytest.mark.unit
def test_build_features_realized_vol_comes_from_underlying_not_chain_sigma(
    synthetic_chain: pd.DataFrame,
) -> None:
    """realized_vol is a single underlying-derived scalar, NOT the per-contract sigma.

    This is the anti-leak invariant: the NN's realized_vol feature must come from the
    underlying's return history (a seeded GBM path at the chain's constant level on
    synthetic data), never from the chain's per-contract ``sigma`` (which on real data
    is the option implied vol — a Black-Scholes inversion of the target price).
    """
    feats = build_features(synthetic_chain)
    rv = feats["realized_vol"].to_numpy()
    # One scalar applied to every row (a property of the underlying, not the contract).
    assert np.unique(rv).size == 1
    # It equals the dedicated underlying estimator, NOT a copy of the per-contract sigma.
    expected = realized_vol_for_chain(synthetic_chain)
    np.testing.assert_allclose(rv, expected, rtol=0, atol=0)
    # Same generating LEVEL (~0.20) but it is NOT literally the chain sigma column...
    assert rv[0] == pytest.approx(0.20, abs=0.05)


@pytest.mark.unit
def test_realized_vol_for_chain_uses_underlying_returns_when_given(
    synthetic_chain: pd.DataFrame,
) -> None:
    """When real underlying returns are supplied they drive realized_vol directly."""
    returns = np.array([0.01, -0.012, 0.008, -0.004, 0.011, -0.009], dtype="float64")
    rv = realized_vol_for_chain(synthetic_chain, underlying_returns=returns)
    expected = _realized_vol_from_underlying_returns(returns)
    assert rv == pytest.approx(expected)


@pytest.mark.unit
def test_realized_vol_for_chain_is_deterministic(synthetic_chain: pd.DataFrame) -> None:
    """The seeded synthetic underlying simulation is reproducible for a fixed seed."""
    a = realized_vol_for_chain(synthetic_chain, seed=7)
    b = realized_vol_for_chain(synthetic_chain, seed=7)
    assert a == b
    # A different seed gives a (slightly) different sampling-noise estimate.
    c = realized_vol_for_chain(synthetic_chain, seed=8)
    assert a != c


@pytest.mark.unit
def test_realized_vol_for_chain_requires_returns_or_sigma_level() -> None:
    """No underlying returns AND no constant sigma level => cannot derive realized_vol."""
    no_sigma = pd.DataFrame({"S": [100.0], "K": [100.0], "T": [0.5], "r": [0.03], "q": [0.0]})
    with pytest.raises(ValidationError):
        realized_vol_for_chain(no_sigma)


@pytest.mark.unit
def test_build_features_uses_explicit_realized_vol(synthetic_chain: pd.DataFrame) -> None:
    """An explicit realized_vol overrides the chain sigma for every row."""
    feats = build_features(synthetic_chain, realized_vol=0.33)
    assert np.allclose(feats["realized_vol"].to_numpy(), 0.33)


@pytest.mark.unit
def test_build_features_rejects_missing_columns() -> None:
    """A panel missing a required option parameter raises ValidationError."""
    bad = pd.DataFrame({"S": [100.0], "K": [100.0]})  # no T/r/q
    with pytest.raises(ValidationError):
        build_features(bad)


@pytest.mark.unit
def test_build_features_rejects_non_positive_spot() -> None:
    """A non-positive spot is a domain error (moneyness would blow up)."""
    bad = pd.DataFrame(
        {"S": [0.0], "K": [100.0], "T": [0.5], "r": [0.03], "q": [0.0], "sigma": [0.2]}
    )
    with pytest.raises(ValidationError):
        build_features(bad)


@pytest.mark.unit
def test_build_features_requires_sigma_when_realized_vol_none() -> None:
    """Without sigma AND without an explicit realized_vol there is no leak-safe vol."""
    bad = pd.DataFrame({"S": [100.0], "K": [100.0], "T": [0.5], "r": [0.03], "q": [0.0]})
    with pytest.raises(ValidationError):
        build_features(bad)


@pytest.mark.unit
@pytest.mark.parametrize("leak", sorted(KNOWN_LEAKY_COLUMNS))
def test_assert_no_leakage_rejects_each_known_leaky_column(
    synthetic_chain: pd.DataFrame, leak: str
) -> None:
    """Every known target-derived column is caught by the allowlist guard."""
    feats = build_features(synthetic_chain)
    polluted = feats.assign(**{leak: 0.2})
    with pytest.raises(LeakageError):
        assert_no_leakage(polluted)


@pytest.mark.unit
def test_assert_no_leakage_rejects_iv_relabeled_as_realized_vol(
    synthetic_chain: pd.DataFrame,
) -> None:
    """The allowlist defeats a renamed IV leak: an EXTRA column is still rejected.

    The previous name-only blocklist was theatre — an implied-vol column relabeled to
    an innocuous name would pass it. The positive allowlist rejects ANY column that is
    not one of the permitted features, so a leak cannot slip through by renaming. Here
    we smuggle the chain's per-contract IV in under an arbitrary extra column name.
    """
    feats = build_features(synthetic_chain)
    # An IV column relabeled as a plausible-but-not-allowed feature name.
    smuggled_iv = synthetic_chain["sigma"].to_numpy()
    polluted = feats.assign(realized_vol_2=smuggled_iv)
    with pytest.raises(LeakageError, match="non-allowlisted"):
        assert_no_leakage(polluted)
    # And a completely arbitrary extra column is rejected too.
    with pytest.raises(LeakageError, match="non-allowlisted"):
        assert_no_leakage(feats.assign(anything_else=1.0))


@pytest.mark.unit
def test_assert_no_leakage_rejects_missing_allowed_column(
    synthetic_chain: pd.DataFrame,
) -> None:
    """Dropping a required allowlisted column is also rejected (no silent drop)."""
    feats = build_features(synthetic_chain).drop(columns=["realized_vol"])
    with pytest.raises(LeakageError, match="missing required"):
        assert_no_leakage(feats)


@pytest.mark.unit
def test_assert_no_leakage_passes_on_clean_features(synthetic_chain: pd.DataFrame) -> None:
    """Clean non-circular features (exactly the allowlist) pass the guard silently."""
    feats = build_features(synthetic_chain)
    assert assert_no_leakage(feats) is None


@pytest.mark.unit
def test_quote_date_split_no_future_in_train(synthetic_chain: pd.DataFrame) -> None:
    """The test fold's dates are strictly later than every train-fold date."""
    train_idx, test_idx = quote_date_group_split(synthetic_chain["quote_date"])
    assert train_idx.dtype == np.intp
    assert test_idx.dtype == np.intp
    assert train_idx.size > 0 and test_idx.size > 0
    # Disjoint folds.
    assert not (set(train_idx.tolist()) & set(test_idx.tolist()))
    dates = synthetic_chain["quote_date"].to_numpy()
    assert dates[train_idx].max() < dates[test_idx].min()


@pytest.mark.unit
def test_quote_date_split_embargo_drops_boundary_dates(synthetic_chain: pd.DataFrame) -> None:
    """A larger embargo leaves a gap between the last train and first test date."""
    train_idx, test_idx = quote_date_group_split(
        synthetic_chain["quote_date"], train_frac=0.5, embargo=1
    )
    dates = synthetic_chain["quote_date"].to_numpy()
    unique = np.sort(pd.unique(dates))
    last_train = dates[train_idx].max()
    first_test = dates[test_idx].min()
    # At least one unique date strictly between the folds was embargoed.
    between = unique[(unique > last_train) & (unique < first_test)]
    assert between.size >= 1


@pytest.mark.unit
@pytest.mark.parametrize("train_frac", [0.0, 1.0, -0.1, 1.5])
def test_quote_date_split_rejects_bad_train_frac(
    synthetic_chain: pd.DataFrame, train_frac: float
) -> None:
    """train_frac outside (0, 1) is a ValidationError."""
    with pytest.raises(ValidationError):
        quote_date_group_split(synthetic_chain["quote_date"], train_frac=train_frac)


@pytest.mark.unit
def test_quote_date_split_rejects_negative_embargo(synthetic_chain: pd.DataFrame) -> None:
    """A negative embargo is a ValidationError."""
    with pytest.raises(ValidationError):
        quote_date_group_split(synthetic_chain["quote_date"], embargo=-1)


@pytest.mark.unit
def test_quote_date_split_too_few_dates_raises() -> None:
    """Too few unique quote dates to form both folds raises InsufficientDataError."""
    one_day = pd.Series(pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-05"]))
    with pytest.raises(InsufficientDataError):
        quote_date_group_split(one_day)


@pytest.mark.unit
def test_build_features_rejects_non_dataframe() -> None:
    """A non-DataFrame input is rejected up front."""
    with pytest.raises(ValidationError):
        build_features([[100.0, 100.0, 0.5, 0.03, 0.0]])  # type: ignore[arg-type]


@pytest.mark.unit
def test_build_features_rejects_non_finite_parameter() -> None:
    """A non-finite carried-through parameter (e.g. inf rate) is a domain error."""
    bad = pd.DataFrame(
        {
            "S": [100.0],
            "K": [100.0],
            "T": [0.5],
            "r": [np.inf],
            "q": [0.0],
            "sigma": [0.2],
        }
    )
    with pytest.raises(ValidationError):
        build_features(bad)


@pytest.mark.unit
def test_build_features_rejects_non_finite_explicit_realized_vol(
    synthetic_chain: pd.DataFrame,
) -> None:
    """A non-finite explicit realized_vol is rejected."""
    with pytest.raises(ValidationError):
        build_features(synthetic_chain, realized_vol=float("nan"))


@pytest.mark.unit
def test_quote_date_split_clamps_to_keep_test_fold_nonempty() -> None:
    """With the minimum viable date count the clamp still yields a valid split.

    3 unique dates with ``embargo=1`` is exactly ``embargo + 2``: the clamp assigns
    1 train date, embargoes 1, and leaves 1 test date — never an empty test fold.
    """
    dates = pd.Series(
        pd.to_datetime(["2026-01-05", "2026-01-05", "2026-01-06", "2026-01-06", "2026-01-07"])
    )
    train_idx, test_idx = quote_date_group_split(dates, train_frac=0.7, embargo=1)
    arr = dates.to_numpy()
    assert train_idx.size > 0 and test_idx.size > 0
    assert arr[train_idx].max() < arr[test_idx].min()


@pytest.mark.unit
def test_quote_date_split_embargo_exceeds_date_budget_raises() -> None:
    """An embargo that leaves no room for both folds raises InsufficientDataError."""
    # 3 unique dates but embargo=2 => need embargo + 2 = 4 dates; only 3 present.
    dates = pd.Series(pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"]))
    with pytest.raises(InsufficientDataError):
        quote_date_group_split(dates, train_frac=0.5, embargo=2)


@pytest.mark.unit
def test_realized_vol_rejects_non_finite_returns() -> None:
    """Non-finite returns are rejected."""
    with pytest.raises(ValidationError):
        _realized_vol_from_returns(np.array([0.01, np.inf, 0.0]))


@pytest.mark.unit
def test_realized_vol_is_annualized_std() -> None:
    """Realized vol is the sample std times sqrt(periods_per_year)."""
    returns = np.array([0.01, -0.02, 0.005, 0.0, 0.012], dtype="float64")
    rv = _realized_vol_from_returns(returns, periods_per_year=252)
    expected = float(np.std(returns, ddof=1) * np.sqrt(252))
    assert rv == pytest.approx(expected)


@pytest.mark.unit
def test_realized_vol_rejects_empty_and_bad_period() -> None:
    """Empty returns and a non-positive annualization factor are validation errors."""
    with pytest.raises(ValidationError):
        _realized_vol_from_returns(np.array([], dtype="float64"))
    with pytest.raises(ValidationError):
        _realized_vol_from_returns(np.array([0.01]), periods_per_year=0)


@pytest.mark.property
@settings(max_examples=50, deadline=None)
@given(
    n_dates=st.integers(min_value=3, max_value=12),
    train_frac=st.floats(min_value=0.2, max_value=0.8),
    embargo=st.integers(min_value=0, max_value=1),
)
def test_quote_date_split_future_invariant_property(
    n_dates: int, train_frac: float, embargo: int
) -> None:
    """For any valid grid the test fold is strictly in the future of the train fold."""
    dates_index = pd.bdate_range("2026-01-05", periods=n_dates)
    rows = []
    for qd in dates_index:
        for _ in range(3):  # several near-duplicate contracts per quote date
            rows.append(qd)
    quote_dates = pd.Series(rows)
    try:
        train_idx, test_idx = quote_date_group_split(
            quote_dates, train_frac=train_frac, embargo=embargo
        )
    except InsufficientDataError:
        return  # not enough dates for this (frac, embargo) combination — vacuously fine
    arr = quote_dates.to_numpy()
    assert arr[train_idx].max() < arr[test_idx].min()
