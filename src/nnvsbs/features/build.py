"""Non-circular feature construction and the leakage / split guards.

Builds the neural-net feature matrix from the canonical option panel and enforces
the project's two correctness invariants:

1. **No target-in-features.** The label is the option PRICE. Implied volatility is
   a one-to-one Black-Scholes inversion of that price, so any IV-derived column is
   the label in disguise and must NEVER reach the model. The allowed features are
   moneyness ``K/S``, time-to-expiry ``T``, the rate ``r``, the dividend yield
   ``q``, and a *realized/historical* volatility (estimated from the underlying's
   own past returns, NOT from option prices). :func:`assert_no_leakage` is a hard
   guard called before fitting.

2. **No future-in-train.** Real chains are split by QUOTE DATE with an embargo
   (a group split), never randomly — adjacent strikes/expiries on the same day are
   near-duplicates, so a random split would leak. :func:`quote_date_group_split`
   returns index masks whose test fold is strictly in the future of its train fold.

The ``StandardScaler`` that standardizes these features is fit on the TRAIN fold
only; that lives in the model Pipeline (:mod:`nnvsbs.models.mlp`), not here.

``numpy`` is a hard dependency; ``pandas`` (the ``[data]`` extra) is imported
lazily. Importing this module has no side effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from nnvsbs._typing import FloatArray

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

#: The ordered, allowed NN feature columns. NOTE: ``sigma`` here is a
#: *realized/historical* volatility from the underlying's own returns — it is NOT
#: the option-implied vol and is NOT a function of the target price.
FEATURE_COLUMNS: tuple[str, ...] = (
    "moneyness",  # K / S
    "T",  # time-to-expiry, years
    "r",  # risk-free rate
    "q",  # dividend yield
    "realized_vol",  # historical vol of the underlying (NOT implied vol)
)

#: Columns that MUST NOT appear in the feature matrix when the label is price.
#: Any of these reaching the model is a leak (IV inverts the target price).
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {"iv", "implied_vol", "implied_volatility", "sigma_implied", "price"}
)


def build_features(
    chain: pd.DataFrame,
    *,
    realized_vol: float | None = None,
) -> pd.DataFrame:
    """Build the non-circular NN feature matrix from an option panel.

    Derives moneyness ``K/S`` and carries ``T``, ``r``, ``q`` and a realized vol
    of the underlying into the ordered :data:`FEATURE_COLUMNS`. On synthetic data
    the realized vol defaults to the chain's constant ``sigma`` (it is the
    underlying's vol, not an option inversion); on real data it is estimated
    upstream from the underlying's return history and passed in.

    Parameters
    ----------
    chain:
        The canonical option panel (:data:`nnvsbs.data.synthetic.CHAIN_COLUMNS`).
    realized_vol:
        Optional realized/historical volatility of the underlying. ``None`` =>
        derive it from the chain's own (constant) ``sigma`` column on synthetic
        data.

    Returns
    -------
    pandas.DataFrame
        A frame with exactly :data:`FEATURE_COLUMNS`, one row per contract, in the
        same row order as ``chain``.

    Raises
    ------
    ValidationError
        If required input columns are missing or contain non-finite values.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def assert_no_leakage(features: pd.DataFrame) -> None:
    """Assert the feature matrix contains no target-derived (IV/price) column.

    The hard guard for invariant (1): raises if any column name in ``features``
    matches :data:`FORBIDDEN_FEATURE_COLUMNS` (case-insensitively) — i.e. an
    implied-vol or raw-price column has leaked into the model inputs. Called
    immediately before fitting / serving.

    Parameters
    ----------
    features:
        The candidate NN feature matrix.

    Raises
    ------
    LeakageError
        If a forbidden (target-derived) column is present.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def quote_date_group_split(
    quote_dates: pd.Series,
    *,
    train_frac: float = 0.7,
    embargo: int = 1,
) -> tuple[FloatArray, FloatArray]:
    """Split contract indices by QUOTE DATE with an embargo (no future-in-train).

    Implements invariant (2): sorts the unique quote dates, assigns the earliest
    ``train_frac`` of *dates* to train and the rest to test, drops ``embargo``
    quote dates straddling the boundary, and returns the corresponding row-index
    masks. The test fold is therefore strictly later than the train fold — never a
    random split, since same-day strikes/expiries are near-duplicates.

    Parameters
    ----------
    quote_dates:
        The per-contract ``quote_date`` column (one entry per row of the chain).
    train_frac:
        Fraction of *unique quote dates* assigned to train (default ``0.7``).
    embargo:
        Number of quote dates to drop at the train/test boundary (default ``1``).

    Returns
    -------
    tuple[FloatArray, FloatArray]
        ``(train_idx, test_idx)`` integer index arrays into the chain's rows, with
        ``max(quote_date[train_idx]) < min(quote_date[test_idx])``.

    Raises
    ------
    ValidationError
        If ``train_frac`` is not in ``(0, 1)``, ``embargo`` is negative, or there
        are too few unique quote dates to form both folds.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def _realized_vol_from_returns(returns: FloatArray, *, periods_per_year: int = 252) -> float:
    """Annualized realized volatility from a series of underlying log-returns.

    A helper for the real-chain path: ``std(returns) * sqrt(periods_per_year)``.
    This is a function of the UNDERLYING's history only — never of option prices —
    so it is leakage-safe as a feature.

    Parameters
    ----------
    returns:
        The underlying's periodic (log-)returns.
    periods_per_year:
        Annualization factor (default ``252`` trading days).

    Returns
    -------
    float
        The annualized realized volatility.

    Raises
    ------
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
