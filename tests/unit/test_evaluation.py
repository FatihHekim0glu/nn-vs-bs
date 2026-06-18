"""Tests for the honest evaluation group: reprice, Diebold-Mariano, verdict.

These pin the only legitimate metrics in the project - REPRICE ERROR (RMSE/MAE),
the Diebold-Mariano significance test on the paired error series, and the pure
verdict truth table - and guard the honest framing: there is NO Sharpe / DSR /
P&L anywhere (no strategy exists, so any such statistic would be fabricated).
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from nnvsbs._exceptions import ValidationError
from nnvsbs.evaluation.dm import DieboldMarianoResult, diebold_mariano
from nnvsbs.evaluation.reprice import (
    RepriceErrors,
    reprice_errors,
    reprice_errors_by_moneyness,
)
from nnvsbs.evaluation.verdict import (
    RepriceVerdict,
    RepriceVerdictResult,
    derive_verdict,
)

# --------------------------------------------------------------------------- #
# reprice: RMSE / MAE correctness                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_reprice_errors_zero_for_perfect_pricer() -> None:
    """A pricer that matches the target exactly has zero RMSE and MAE."""
    target = np.array([1.0, 5.0, 12.5, 0.25])
    out = reprice_errors(target, target.copy(), label="bs")
    assert out.rmse == 0.0
    assert out.mae == 0.0
    assert out.n_quotes == 4
    assert out.label == "bs"


@pytest.mark.unit
def test_reprice_errors_matches_manual_rmse_mae() -> None:
    """RMSE/MAE equal the textbook formulas over a known error series."""
    target = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([1.1, 1.9, 3.2, 3.8])
    err = predicted - target
    expected_rmse = float(np.sqrt(np.mean(err**2)))
    expected_mae = float(np.mean(np.abs(err)))

    out = reprice_errors(target, predicted, label="nn")
    assert out.rmse == pytest.approx(expected_rmse, abs=1e-12)
    assert out.mae == pytest.approx(expected_mae, abs=1e-12)
    assert isinstance(out, RepriceErrors)


@pytest.mark.unit
def test_reprice_errors_rmse_geq_mae() -> None:
    """RMSE >= MAE always holds (Jensen) - a sanity invariant on real errors."""
    rng = np.random.default_rng(0)
    target = rng.normal(10.0, 2.0, size=200)
    predicted = target + rng.normal(0.0, 0.5, size=200)
    out = reprice_errors(target, predicted)
    assert out.rmse >= out.mae - 1e-12


@pytest.mark.unit
def test_reprice_errors_default_label() -> None:
    """The default label is ``'model'`` when not supplied."""
    out = reprice_errors(np.array([1.0, 2.0]), np.array([1.0, 2.5]))
    assert out.label == "model"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("target", "predicted", "match"),
    [
        (np.array([]), np.array([]), "non-empty"),
        (np.array([1.0, 2.0]), np.array([1.0]), "same length"),
        (np.array([1.0, np.nan]), np.array([1.0, 2.0]), "non-finite"),
        (np.array([1.0, 2.0]), np.array([1.0, np.inf]), "non-finite"),
    ],
)
def test_reprice_errors_validation(target: np.ndarray, predicted: np.ndarray, match: str) -> None:
    """Empty, mismatched, or non-finite inputs raise ``ValidationError``."""
    with pytest.raises(ValidationError, match=match):
        reprice_errors(target, predicted)


@pytest.mark.unit
def test_reprice_errors_rejects_2d() -> None:
    """A 2-D input is rejected (these are 1-D price vectors)."""
    with pytest.raises(ValidationError, match="1-dimensional"):
        reprice_errors(np.ones((2, 2)), np.ones(4))


# --------------------------------------------------------------------------- #
# reprice: slicing by moneyness                                               #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_reprice_errors_by_moneyness_shape_and_counts() -> None:
    """The per-bin table has the documented columns and the counts sum to n."""
    target = np.linspace(1.0, 10.0, 30)
    predicted = target + 0.1
    moneyness = np.linspace(0.8, 1.2, 30)

    frame = reprice_errors_by_moneyness(target, predicted, moneyness, n_bins=5, label="bs")
    assert list(frame.columns) == ["moneyness_mid", "rmse", "mae", "n"]
    assert len(frame) == 5
    assert int(frame["n"].sum()) == 30
    assert frame["n"].dtype == np.int64
    assert frame.attrs["label"] == "bs"


@pytest.mark.unit
def test_reprice_errors_by_moneyness_per_bin_values() -> None:
    """Each bin's RMSE/MAE equal the manual error metrics over that bin's rows."""
    target = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([1.1, 1.9, 3.2, 3.8])
    moneyness = np.array([0.80, 0.85, 1.15, 1.20])

    frame = reprice_errors_by_moneyness(target, predicted, moneyness, n_bins=2)
    # Lower bin holds the first two contracts (errors +0.1, -0.1), upper the last
    # two (errors +0.2, -0.2).
    low = frame.iloc[0]
    high = frame.iloc[1]
    assert int(low["n"]) == 2
    assert int(high["n"]) == 2
    assert low["rmse"] == pytest.approx(0.1, abs=1e-12)
    assert low["mae"] == pytest.approx(0.1, abs=1e-12)
    assert high["rmse"] == pytest.approx(0.2, abs=1e-12)
    assert high["mae"] == pytest.approx(0.2, abs=1e-12)


@pytest.mark.unit
def test_reprice_errors_by_moneyness_single_bin() -> None:
    """``n_bins=1`` collapses to one bin spanning the whole sample."""
    target = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.5, 2.5, 3.5])
    moneyness = np.array([0.9, 1.0, 1.1])
    frame = reprice_errors_by_moneyness(target, predicted, moneyness, n_bins=1)
    assert len(frame) == 1
    assert int(frame.iloc[0]["n"]) == 3
    assert frame.iloc[0]["rmse"] == pytest.approx(0.5, abs=1e-12)


@pytest.mark.unit
def test_reprice_errors_by_moneyness_degenerate_constant_moneyness() -> None:
    """All-equal moneyness collapses to a single bin without dividing by zero."""
    target = np.array([1.0, 2.0, 3.0])
    predicted = np.array([1.2, 2.2, 2.8])
    moneyness = np.full(3, 1.0)
    frame = reprice_errors_by_moneyness(target, predicted, moneyness, n_bins=4)
    assert len(frame) == 1
    assert int(frame.iloc[0]["n"]) == 3


@pytest.mark.unit
def test_reprice_errors_by_moneyness_empty_bin_is_nan() -> None:
    """A bin with no contracts reports NaN errors and zero count (not a crash)."""
    # Two tight clusters at the extremes leave the middle bins empty.
    target = np.array([1.0, 1.0, 9.0, 9.0])
    predicted = np.array([1.1, 0.9, 9.2, 8.8])
    moneyness = np.array([0.80, 0.80, 1.20, 1.20])
    frame = reprice_errors_by_moneyness(target, predicted, moneyness, n_bins=4)
    assert len(frame) == 4
    assert int(frame["n"].sum()) == 4
    empty = frame[frame["n"] == 0]
    assert len(empty) >= 1
    assert empty["rmse"].isna().all()
    assert empty["mae"].isna().all()


@pytest.mark.unit
def test_reprice_errors_by_moneyness_rejects_bad_n_bins() -> None:
    """``n_bins < 1`` raises ``ValidationError``."""
    with pytest.raises(ValidationError, match="n_bins"):
        reprice_errors_by_moneyness(np.array([1.0]), np.array([1.0]), np.array([1.0]), n_bins=0)


@pytest.mark.unit
def test_reprice_errors_by_moneyness_misaligned_moneyness() -> None:
    """Moneyness that does not align with the target raises ``ValidationError``."""
    with pytest.raises(ValidationError, match="moneyness"):
        reprice_errors_by_moneyness(
            np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0]), n_bins=2
        )


# --------------------------------------------------------------------------- #
# Diebold-Mariano                                                             #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_dm_identical_error_series_raises() -> None:
    """Identical BS and NN errors give a zero-variance differential (undefined)."""
    err = np.array([0.1, -0.2, 0.3, -0.05, 0.15])
    with pytest.raises(ValidationError, match="variance"):
        diebold_mariano(err, err.copy())


@pytest.mark.unit
def test_dm_constant_offset_is_zero_variance() -> None:
    """Errors that differ by a constant under squared loss can still degenerate.

    A constant additive shift to *both* legs leaves the loss differential constant,
    so the variance is zero and the statistic is undefined - the test must flag it
    rather than divide by zero.
    """
    err = np.array([0.2, 0.2, 0.2, 0.2])
    with pytest.raises(ValidationError, match="variance"):
        diebold_mariano(err, err.copy(), loss="absolute")


@pytest.mark.unit
def test_dm_nn_lower_loss_gives_positive_stat() -> None:
    """When the NN has uniformly smaller errors, the DM statistic is positive.

    Sign convention is ``d = L(e_bs) - L(e_nn)``: a positive statistic means the NN
    reprices better. This is a reprice-accuracy statement only.
    """
    error_bs = np.array([0.5, 0.4, 0.6, 0.55, 0.45, 0.5])
    error_nn = np.array([0.1, 0.05, 0.12, 0.08, 0.06, 0.09])
    res = diebold_mariano(error_bs, error_nn, loss="squared")
    assert isinstance(res, DieboldMarianoResult)
    assert res.dm_stat > 0.0
    assert res.n_quotes == 6
    assert res.loss == "squared"


@pytest.mark.unit
def test_dm_sign_flips_when_bs_better() -> None:
    """Swapping the legs flips the statistic's sign (antisymmetry)."""
    error_bs = np.array([0.5, 0.4, 0.6, 0.55, 0.45, 0.5])
    error_nn = np.array([0.1, 0.05, 0.12, 0.08, 0.06, 0.09])
    res_nn_better = diebold_mariano(error_bs, error_nn)
    res_bs_better = diebold_mariano(error_nn, error_bs)
    assert res_nn_better.dm_stat == pytest.approx(-res_bs_better.dm_stat, rel=1e-12)
    assert res_nn_better.p_value == pytest.approx(res_bs_better.p_value, rel=1e-12)


@pytest.mark.unit
def test_dm_statistic_matches_manual_formula_iid_at_lag_zero() -> None:
    """With ``max_lag=0`` the HAC variance collapses to the iid sample variance.

    The DM statistic and p-value then match a hand-computed iid reference (scipy t).
    This pins the long-run-variance estimator's lag-0 special case.
    """
    from scipy import stats

    error_bs = np.array([0.5, -0.4, 0.6, -0.55, 0.45, -0.5, 0.3, -0.35])
    error_nn = np.array([0.1, -0.05, 0.12, -0.08, 0.06, -0.09, 0.04, -0.06])
    diff = error_bs**2 - error_nn**2
    n = diff.size
    expected_stat = float(np.mean(diff) / np.sqrt(np.var(diff, ddof=1) / n))
    expected_p = float(2.0 * stats.t.sf(abs(expected_stat), df=n - 1))

    res = diebold_mariano(error_bs, error_nn, loss="squared", max_lag=0)
    assert res.hac_lag == 0
    assert res.dm_stat == pytest.approx(expected_stat, rel=1e-10)
    assert res.p_value == pytest.approx(expected_p, rel=1e-10)


@pytest.mark.unit
def test_dm_uses_hac_variance_by_default() -> None:
    """The default DM uses a positive Newey-West lag and the HAC long-run variance.

    For a positively autocorrelated loss differential the HAC variance EXCEEDS the
    iid sample variance, so the default (HAC) DM statistic is strictly smaller in
    magnitude than the lag-0 (iid) statistic - the serial-correlation correction the
    iid sample variance was missing. The default lag matches the Newey-West rule.
    """
    rng = np.random.default_rng(11)
    # Build a positively autocorrelated differential: an AR(1)-driven NN-vs-BS gap.
    n = 400
    shock = rng.normal(0.0, 0.1, size=n)
    ar = np.empty(n)
    ar[0] = shock[0]
    for i in range(1, n):
        ar[i] = 0.7 * ar[i - 1] + shock[i]
    base = 0.05 + ar  # positive mean gap with strong serial correlation
    error_bs = np.sqrt(np.clip(base + 0.5, 1e-6, None))
    error_nn = np.full(n, np.sqrt(0.5))

    res_hac = diebold_mariano(error_bs, error_nn, loss="squared")
    res_iid = diebold_mariano(error_bs, error_nn, loss="squared", max_lag=0)

    expected_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    assert res_hac.hac_lag == expected_lag
    assert res_hac.hac_lag > 0
    assert res_iid.hac_lag == 0
    # Same point estimate (mean differential), different standard error.
    assert abs(res_hac.dm_stat) < abs(res_iid.dm_stat)
    # The HAC p-value is (weakly) larger - it does not over-reject.
    assert res_hac.p_value > res_iid.p_value


@pytest.mark.unit
def test_dm_single_observation_is_undefined() -> None:
    """A single paired observation has no (long-run) variance => undefined DM.

    Exercises the ``n <= 1`` guards in the lag rule and the HAC variance: with one
    pair there is no dispersion to estimate, so the statistic is undefined and the
    test must flag it rather than divide by zero.
    """
    with pytest.raises(ValidationError, match="variance"):
        diebold_mariano(np.array([0.5]), np.array([0.1]))


@pytest.mark.unit
def test_dm_rejects_negative_max_lag() -> None:
    """A negative ``max_lag`` is a ValidationError."""
    err_bs = np.array([0.5, 0.4, 0.6, 0.55])
    err_nn = np.array([0.1, 0.05, 0.12, 0.08])
    with pytest.raises(ValidationError, match="max_lag"):
        diebold_mariano(err_bs, err_nn, max_lag=-1)


@pytest.mark.unit
def test_dm_absolute_loss_differs_from_squared() -> None:
    """The absolute-loss DM differential is computed on |e|, not e**2 (lag 0)."""
    from scipy import stats

    error_bs = np.array([0.5, -0.4, 0.6, -0.55, 0.45, -0.5])
    error_nn = np.array([0.1, -0.05, 0.12, -0.08, 0.06, -0.09])
    diff = np.abs(error_bs) - np.abs(error_nn)
    n = diff.size
    expected_stat = float(np.mean(diff) / np.sqrt(np.var(diff, ddof=1) / n))
    expected_p = float(2.0 * stats.t.sf(abs(expected_stat), df=n - 1))

    res = diebold_mariano(error_bs, error_nn, loss="absolute", max_lag=0)
    assert res.loss == "absolute"
    assert res.dm_stat == pytest.approx(expected_stat, rel=1e-10)
    assert res.p_value == pytest.approx(expected_p, rel=1e-10)


@pytest.mark.unit
def test_dm_pvalue_in_unit_interval() -> None:
    """The two-sided p-value is always within [0, 1]."""
    rng = np.random.default_rng(7)
    error_bs = rng.normal(0.0, 0.3, size=50)
    error_nn = rng.normal(0.0, 0.2, size=50)
    res = diebold_mariano(error_bs, error_nn)
    assert 0.0 <= res.p_value <= 1.0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error_bs", "error_nn", "match"),
    [
        (np.array([]), np.array([]), "non-empty"),
        (np.array([0.1, 0.2]), np.array([0.1]), "same length"),
        (np.array([0.1, np.nan]), np.array([0.1, 0.2]), "non-finite"),
        (np.array([0.1, 0.2]), np.array([np.inf, 0.2]), "non-finite"),
    ],
)
def test_dm_validation(error_bs: np.ndarray, error_nn: np.ndarray, match: str) -> None:
    """Empty, mismatched, or non-finite error series raise ``ValidationError``."""
    with pytest.raises(ValidationError, match=match):
        diebold_mariano(error_bs, error_nn)


@pytest.mark.unit
def test_dm_rejects_2d_inputs() -> None:
    """A 2-D error series is rejected (these are 1-D per-quote error vectors)."""
    with pytest.raises(ValidationError, match="1-dimensional"):
        diebold_mariano(np.ones((2, 2)), np.ones(4))


# --------------------------------------------------------------------------- #
# verdict truth table (pure function)                                         #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_verdict_synthetic_recovers_within_band_and_nonsignificant() -> None:
    """Synthetic + within band + DM not significant => NN_RECOVERS_BS, flag True."""
    res = derive_verdict(bs_rmse=0.009, nn_rmse=0.008, dm_pvalue=0.60, data_source="synthetic")
    assert isinstance(res, RepriceVerdictResult)
    assert res.verdict is RepriceVerdict.NN_RECOVERS_BS
    assert res.nn_recovers_bs is True


@pytest.mark.unit
def test_verdict_synthetic_outside_band_fails_to_recover() -> None:
    """Synthetic + RMSE outside the sanity band => NN_FAILED_TO_RECOVER."""
    res = derive_verdict(bs_rmse=0.009, nn_rmse=0.5, dm_pvalue=0.60, data_source="synthetic")
    assert res.verdict is RepriceVerdict.NN_FAILED_TO_RECOVER
    assert res.nn_recovers_bs is False


@pytest.mark.unit
def test_verdict_synthetic_band_met_but_significant_is_not_a_beats_claim() -> None:
    """Synthetic + within band + significant DM => RECOVERS (never a 'beats' claim).

    Recovery on synthetic data is keyed on the SANITY BAND, not the DM sign: the
    synthetic target IS the Black-Scholes price, so BS reprices its own labels with
    ~zero error and any nonzero NN error makes the DM gap trivially "significant"
    against that perfect baseline. A band-met NN has RECOVERED the surface - a
    convergence statement, NOT a 'beats' claim (beating the data-generating process
    is impossible). Crucially the verdict is never a tradable-edge value.
    """
    res = derive_verdict(bs_rmse=0.0, nn_rmse=0.008, dm_pvalue=0.001, data_source="synthetic")
    assert res.verdict is RepriceVerdict.NN_RECOVERS_BS
    assert res.nn_recovers_bs is True
    # The no-"beats" invariant: no synthetic verdict value claims a tradable edge.
    assert res.verdict is not RepriceVerdict.NN_PRICES_SMILE_BETTER
    assert "beat" not in res.rationale.lower()


@pytest.mark.unit
def test_verdict_real_smile_better_only_when_significant() -> None:
    """Real + NN lower RMSE + significant DM => NN_PRICES_SMILE_BETTER."""
    res = derive_verdict(bs_rmse=0.50, nn_rmse=0.30, dm_pvalue=0.001, data_source="yfinance")
    assert res.verdict is RepriceVerdict.NN_PRICES_SMILE_BETTER
    assert res.nn_recovers_bs is False


@pytest.mark.unit
def test_verdict_real_not_significant_is_bs_at_least_as_good() -> None:
    """Real + NN lower RMSE but DM not significant => BS_AT_LEAST_AS_GOOD."""
    res = derive_verdict(bs_rmse=0.50, nn_rmse=0.49, dm_pvalue=0.40, data_source="yfinance")
    assert res.verdict is RepriceVerdict.BS_AT_LEAST_AS_GOOD
    assert res.nn_recovers_bs is False


@pytest.mark.unit
def test_verdict_real_bs_lower_rmse_is_bs_at_least_as_good() -> None:
    """Real + BS lower RMSE (even if DM significant) => BS_AT_LEAST_AS_GOOD."""
    res = derive_verdict(bs_rmse=0.30, nn_rmse=0.50, dm_pvalue=0.001, data_source="yfinance")
    assert res.verdict is RepriceVerdict.BS_AT_LEAST_AS_GOOD
    assert res.nn_recovers_bs is False


@pytest.mark.unit
def test_verdict_no_value_is_a_tradable_edge_claim() -> None:
    """No reachable verdict value implies a Sharpe / P&L / 'beats market' edge."""
    sources = [
        ("synthetic", 0.008, 0.60),
        ("synthetic", 0.5, 0.60),
        ("synthetic", 0.008, 0.001),
        ("yfinance", 0.30, 0.001),
        ("yfinance", 0.49, 0.40),
    ]
    for data_source, nn_rmse, p in sources:
        res = derive_verdict(bs_rmse=0.50, nn_rmse=nn_rmse, dm_pvalue=p, data_source=data_source)
        v = res.verdict.value
        assert not any(tok in v for tok in ("sharpe", "dsr", "pnl", "beats_market"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"bs_rmse": -0.1, "nn_rmse": 0.1, "dm_pvalue": 0.5}, "bs_rmse"),
        ({"bs_rmse": 0.1, "nn_rmse": float("nan"), "dm_pvalue": 0.5}, "nn_rmse"),
        ({"bs_rmse": 0.1, "nn_rmse": 0.1, "dm_pvalue": 1.5}, "dm_pvalue"),
        ({"bs_rmse": 0.1, "nn_rmse": 0.1, "dm_pvalue": -0.1}, "dm_pvalue"),
    ],
)
def test_verdict_validation(kwargs: dict[str, float], match: str) -> None:
    """Out-of-range RMSEs or p-values raise ``ValidationError``."""
    with pytest.raises(ValidationError, match=match):
        derive_verdict(data_source="synthetic", **kwargs)


@pytest.mark.unit
def test_verdict_rejects_bad_alpha_and_band() -> None:
    """A non-positive sanity band or an alpha outside (0, 1) is rejected."""
    with pytest.raises(ValidationError, match="sanity_band"):
        derive_verdict(
            bs_rmse=0.1, nn_rmse=0.1, dm_pvalue=0.5, data_source="synthetic", sanity_band=0.0
        )
    with pytest.raises(ValidationError, match="alpha"):
        derive_verdict(bs_rmse=0.1, nn_rmse=0.1, dm_pvalue=0.5, data_source="synthetic", alpha=1.0)


@pytest.mark.unit
def test_verdict_to_dict_is_json_safe() -> None:
    """``to_dict`` serializes the enum to its string value and the flag to bool."""
    res = derive_verdict(bs_rmse=0.009, nn_rmse=0.008, dm_pvalue=0.60, data_source="synthetic")
    out = res.to_dict()
    assert out["verdict"] == "nn_recovers_bs"
    assert out["nn_recovers_bs"] is True
    assert isinstance(out["rationale"], str)


# --------------------------------------------------------------------------- #
# Honest-framing guard: NO Sharpe / DSR / P&L anywhere in the evaluation group #
# --------------------------------------------------------------------------- #


@pytest.mark.unit
def test_no_strategy_statistic_in_evaluation_source() -> None:
    """No evaluation module computes a Sharpe / DSR / P&L (no strategy exists).

    Scans the source of every evaluation module for forbidden identifiers. The
    only honest metrics here are reprice error and the DM significance test; a
    Sharpe ratio would be a fabricated statistic for a strategy that does not
    exist.
    """
    pkg_root = Path(__file__).resolve().parents[2] / "src"
    eval_pkg = pkg_root / "nnvsbs" / "evaluation"
    assert eval_pkg.is_dir(), eval_pkg

    forbidden = (
        "sharpe",
        "dsr",
        "deflated_sharpe",
        "pnl",
        "profit",
        "equity_curve",
        "backtest",
        "drawdown",
    )
    for path in sorted(eval_pkg.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        # Strip docstrings/comments would be ideal, but the honest-framing docstrings
        # never use these tokens, so a plain lowercase scan over identifiers is safe.
        # Parse to identifier names to avoid matching the word inside prose.
        tree = ast.parse(text)
        names = (
            {node.id.lower() for node in ast.walk(tree) if isinstance(node, ast.Name)}
            | {node.attr.lower() for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            | {
                node.name.lower()
                for node in ast.walk(tree)
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            }
        )
        for token in forbidden:
            offenders = {n for n in names if token in n}
            assert not offenders, f"{path.name}: forbidden identifier(s) {offenders}"
