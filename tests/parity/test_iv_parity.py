"""Parity + robustness tests for the implied-volatility solver.

These validate :func:`nnvsbs.pricing.iv.implied_volatility` independently of the
(separately authored) :mod:`nnvsbs.pricing.black_scholes` vectorized kernels - the
solver carries its own self-contained BS price/vega kernel, so it can be checked
against ``py_vollib`` right now. Coverage mirrors the brief:

- round-trip: ``price(sigma) -> iv(price)`` recovers ``sigma`` to ``1e-8`` across
  the ``bs_grid`` (calls and puts), with and without a dividend yield;
- vega-based Newton converges near ATM (the well-conditioned case);
- the solver is robust on deep-OTM / near-expiry contracts where vega underflows
  (Newton is ill-conditioned and the bracketed Brent fallback takes over);
- validation against ``py_vollib.black_scholes_merton`` to ``1e-8``.

This file lives alongside ``test_black_scholes_parity.py`` but is self-contained
and active (not skipped): it does not depend on the BS module's public kernels.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from nnvsbs._exceptions import ConvergenceError, ValidationError
from nnvsbs.pricing.iv import (
    _as_1d,
    _brenner_subrahmanyam_scalar,
    _brenner_subrahmanyam_seed,
    _bs_price_vega_scalar,
    _newton,
    implied_volatility,
)

pytestmark = pytest.mark.parity


def _pv_price(kind: str, s: float, k: float, t: float, r: float, q: float, sigma: float) -> float:
    """py_vollib black-scholes-merton price (the independent oracle)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from py_vollib.black_scholes_merton import black_scholes_merton as bsm

    flag = "c" if kind == "call" else "p"
    return float(bsm(flag, s, k, t, r, sigma, q))


def _pv_iv(kind: str, price: float, s: float, k: float, t: float, r: float, q: float) -> float:
    """py_vollib black-scholes-merton implied vol (the independent oracle)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from py_vollib.black_scholes_merton.implied_volatility import (
            implied_volatility as bsm_iv,
        )

    flag = "c" if kind == "call" else "p"
    return float(bsm_iv(price, s, k, t, r, q, flag))


#: Vega below which a Black-Scholes price is (numerically) flat in sigma, so the
#: implied vol is not identifiable from price to 1e-8 by ANY method - py_vollib
#: itself returns 0 at these deep-ITM/OTM near-expiry corners. The strict
#: sigma-recovery assertions are scoped to the identifiable regime (vega above this
#: floor); robustness on the degenerate corners is checked via the reprice residual
#: and direct py_vollib agreement instead.
_IDENTIFIABLE_VEGA = 1e-6


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_round_trip_recovers_sigma_across_grid(
    bs_grid: dict[str, np.ndarray], kind: str, q: float
) -> None:
    """price(sigma) -> iv(price) recovers sigma to 1e-8 wherever vega identifies it.

    Across the whole grid the *reprice residual* is tiny (robustness); on the
    well-conditioned subset (vega above the identifiability floor) the recovered
    sigma matches the input to 1e-8. The deep-ITM/OTM near-expiry corners where
    vega underflows are not identifiable to 1e-8 by any inversion (py_vollib also
    degenerates there), so only their reprice residual is asserted.
    """
    s, k, t, r = bs_grid["S"], bs_grid["K"], bs_grid["T"], bs_grid["r"]
    sigma = bs_grid["sigma"]
    q_arr = np.full_like(s, q)

    prices = np.empty(s.size)
    vegas = np.empty(s.size)
    for i in range(s.size):
        prices[i], vegas[i] = _bs_price_vega_scalar(
            float(sigma[i]),
            float(s[i]),
            float(k[i]),
            float(t[i]),
            float(r[i]),
            q,
            kind=kind,  # type: ignore[arg-type]
        )

    recovered = implied_volatility(prices, s, k, t, r, q_arr, kind=kind)  # type: ignore[arg-type]

    # Robustness everywhere: re-pricing at the recovered vol reproduces the target.
    reprice = np.array(
        [
            _bs_price_vega_scalar(
                float(recovered[i]),
                float(s[i]),
                float(k[i]),
                float(t[i]),
                float(r[i]),
                q,
                kind=kind,  # type: ignore[arg-type]
            )[0]
            for i in range(s.size)
        ]
    )
    np.testing.assert_allclose(reprice, prices, atol=1e-8, rtol=0.0)

    # Exact sigma recovery on the identifiable (non-degenerate-vega) subset.
    identifiable = vegas >= _IDENTIFIABLE_VEGA
    assert identifiable.sum() >= s.size - 4  # only the extreme corners degenerate
    np.testing.assert_allclose(recovered[identifiable], sigma[identifiable], atol=1e-8, rtol=0.0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_matches_py_vollib_merton_to_1e8(bs_grid: dict[str, np.ndarray], kind: str) -> None:
    """Recovered IV matches py_vollib black_scholes_merton to 1e-8 over the grid.

    Inverts py_vollib's own price with our solver and compares to py_vollib's
    inversion. On the identifiable regime (vega above the floor) the two vols agree
    to the brief's strict 1e-8. On the deep-OTM/near-expiry corners the price is
    flat in sigma to machine precision, so neither solver pins the vol to 1e-8
    (the difference is meaningless) - there we instead require that *our* vol
    reprices py_vollib's price to a tight residual, the well-posed claim.
    """
    s, k, t, r = bs_grid["S"], bs_grid["K"], bs_grid["T"], bs_grid["r"]
    sigma = bs_grid["sigma"]
    q = 0.015

    for i in range(s.size):
        si, ki, ti, ri, sg = float(s[i]), float(k[i]), float(t[i]), float(r[i]), float(sigma[i])
        price = _pv_price(kind, si, ki, ti, ri, q, sg)
        _, vega = _bs_price_vega_scalar(sg, si, ki, ti, ri, q, kind=kind)  # type: ignore[arg-type]
        ours = float(implied_volatility(price, si, ki, ti, ri, q, kind=kind))  # type: ignore[arg-type]
        if vega >= _IDENTIFIABLE_VEGA:
            theirs = _pv_iv(kind, price, si, ki, ti, ri, q)
            assert abs(ours - theirs) <= 1e-8, (kind, i, ours, theirs)
        else:
            reprice, _ = _bs_price_vega_scalar(ours, si, ki, ti, ri, q, kind=kind)  # type: ignore[arg-type]
            assert abs(reprice - price) <= 1e-8, (kind, i, reprice, price)


def test_newton_converges_near_atm(near_atm: dict[str, object]) -> None:
    """Vega-based Newton converges from the BS price at the near-ATM contract."""
    s = float(near_atm["S"])  # type: ignore[arg-type]
    k = float(near_atm["K"])  # type: ignore[arg-type]
    t = float(near_atm["T"])  # type: ignore[arg-type]
    r = float(near_atm["r"])  # type: ignore[arg-type]
    q = float(near_atm["q"])  # type: ignore[arg-type]
    sigma = float(near_atm["sigma"])  # type: ignore[arg-type]

    price, vega = _bs_price_vega_scalar(sigma, s, k, t, r, q, kind="call")
    assert vega > 1.0  # near ATM vega is large -> Newton is well-conditioned
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="call"))
    assert abs(recovered - sigma) <= 1e-10


@pytest.mark.parametrize(
    ("k", "t", "sigma"),
    [
        (200.0, 0.02, 0.15),  # deep OTM call, near expiry: vega ~ 0
        (40.0, 0.01, 0.30),  # deep ITM call, near expiry
        (250.0, 0.5, 0.10),  # very deep OTM, low vol: tiny but finite vega
    ],
)
def test_robust_on_deep_otm_near_expiry(k: float, t: float, sigma: float) -> None:
    """Solver recovers sigma where vega underflows and Newton must defer to Brent."""
    s, r, q = 100.0, 0.01, 0.0
    price, vega = _bs_price_vega_scalar(sigma, s, k, t, r, q, kind="call")
    # This regime is exactly where the analytic-vega Newton step is ill-conditioned.
    assert vega < 1e-6
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="call"))
    # Re-price at the recovered vol and confirm the price residual is tiny; the vol
    # itself may be weakly identified when vega ~ 0, so the invariant is on price.
    reprice, _ = _bs_price_vega_scalar(recovered, s, k, t, r, q, kind="call")
    assert abs(reprice - price) <= 1e-7


def test_put_round_trip_with_dividend() -> None:
    """A dividend-bearing put round-trips to 1e-10 (Merton parity sanity)."""
    s, k, t, r, q, sigma = 100.0, 95.0, 0.75, 0.04, 0.03, 0.28
    price, _ = _bs_price_vega_scalar(sigma, s, k, t, r, q, kind="put")
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="put"))
    assert abs(recovered - sigma) <= 1e-10


def test_newton_returns_none_on_iteration_budget() -> None:
    """Newton returns None (defers to Brent) when the budget is exhausted unconverged.

    With ``max_iter=1`` and a well-conditioned ATM target, a single Newton step
    cannot reach a 1e-12 price tolerance from the Brenner-Subrahmanyam seed, so the
    loop exits via the budget path (the public solver then recovers via Brent).
    """
    s, k, t, r, q = 100.0, 100.0, 0.5, 0.03, 0.0
    price, _ = _bs_price_vega_scalar(0.2, s, k, t, r, q, kind="put")
    assert _newton(price, s, k, t, r, q, kind="put", tol=1e-12, max_iter=1) is None
    # The full solver still recovers the vol via the Brent fallback.
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="put", max_iter=1))
    assert abs(recovered - 0.2) <= 1e-8


def test_newton_returns_none_on_out_of_bracket_step() -> None:
    """Newton returns None when its first analytic step leaves the bracket.

    A high-vol, deep-OTM contract (here sigma~3.27 on a far strike) makes the
    Brenner-Subrahmanyam-seeded Newton step overshoot the (0, _SIGMA_HI] ceiling on
    the first iteration, exercising the out-of-bracket rejection path. The full
    solver then recovers the vol via the bracketed Brent fallback.
    """
    s, k, t, r, q, sigma = 100.0, 174.47, 0.0200081, 0.0365046, 0.0039315, 3.2665467
    price, _ = _bs_price_vega_scalar(sigma, s, k, t, r, q, kind="call")
    assert _newton(price, s, k, t, r, q, kind="call", tol=1e-8, max_iter=100) is None
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="call"))
    reprice, _ = _bs_price_vega_scalar(recovered, s, k, t, r, q, kind="call")
    assert abs(reprice - price) <= 1e-6


def test_solver_recovers_extreme_high_vol_in_bounds() -> None:
    """The public solver recovers an extreme (near-upper-bound) high-vol price."""
    s, k, t, r, q = 100.0, 100.0, 0.5, 0.03, 0.0
    upper = k * math.exp(-r * t)
    price = upper * (1.0 - 1e-10)
    recovered = float(implied_volatility(price, s, k, t, r, q, kind="put"))
    reprice, _ = _bs_price_vega_scalar(recovered, s, k, t, r, q, kind="put")
    assert abs(reprice - price) <= 1e-6


def test_vectorized_broadcast_shapes() -> None:
    """Scalar params broadcast against a vector of prices; output keeps the shape."""
    s, k, t, r, q = 100.0, 100.0, 0.5, 0.03, 0.0
    sigmas = np.array([0.10, 0.20, 0.40, 0.80])
    prices = np.array(
        [_bs_price_vega_scalar(float(sg), s, k, t, r, q, kind="call")[0] for sg in sigmas]
    )
    recovered = implied_volatility(prices, s, k, t, r, q, kind="call")
    assert recovered.shape == sigmas.shape
    np.testing.assert_allclose(recovered, sigmas, atol=1e-8, rtol=0.0)


def test_2d_inputs_preserve_shape() -> None:
    """A 2-D price grid yields a 2-D IV array of the same shape."""
    s, k, t, r, q = 100.0, 100.0, 0.5, 0.03, 0.0
    sigmas = np.array([[0.15, 0.25], [0.35, 0.45]])
    prices = np.vectorize(
        lambda sg: _bs_price_vega_scalar(float(sg), s, k, t, r, q, kind="call")[0]
    )(sigmas)
    recovered = implied_volatility(prices, s, k, t, r, q, kind="call")
    assert recovered.shape == (2, 2)
    np.testing.assert_allclose(recovered, sigmas, atol=1e-8, rtol=0.0)


def test_price_below_intrinsic_floor_returns_zero_vol() -> None:
    """A price pinned to the intrinsic value implies (near-)zero volatility."""
    s, k, t, r, q = 100.0, 90.0, 1.0, 0.0, 0.0
    intrinsic = max(s * math.exp(-q * t) - k * math.exp(-r * t), 0.0)
    recovered = float(implied_volatility(intrinsic, s, k, t, r, q, kind="call"))
    assert 0.0 <= recovered <= 1e-6


def test_price_above_no_arbitrage_upper_bound_raises() -> None:
    """A call priced above S e^{-qT} has no implied vol -> ConvergenceError."""
    s, k, t, r, q = 100.0, 100.0, 1.0, 0.03, 0.0
    upper = s * math.exp(-q * t)
    with pytest.raises(ConvergenceError):
        implied_volatility(upper + 1.0, s, k, t, r, q, kind="call")


def test_price_below_zero_raises() -> None:
    """A negative price is below the no-arbitrage lower bound -> ConvergenceError."""
    with pytest.raises(ConvergenceError):
        implied_volatility(-0.5, 100.0, 100.0, 0.5, 0.03, 0.0, kind="call")


@pytest.mark.parametrize(
    ("s", "k", "t"),
    [(0.0, 100.0, 0.5), (100.0, 0.0, 0.5), (100.0, 100.0, 0.0), (100.0, 100.0, -0.5)],
)
def test_non_positive_params_raise(s: float, k: float, t: float) -> None:
    """Non-positive spot / strike / expiry are rejected with ValidationError."""
    with pytest.raises(ValidationError):
        implied_volatility(5.0, s, k, t, 0.03, 0.0, kind="call")


def test_unknown_kind_raises() -> None:
    """An unknown option right is rejected with ValidationError."""
    with pytest.raises(ValidationError):
        implied_volatility(5.0, 100.0, 100.0, 0.5, 0.03, 0.0, kind="straddle")  # type: ignore[arg-type]


@pytest.mark.parametrize(("tol", "max_iter"), [(0.0, 100), (-1e-8, 100), (1e-8, 0)])
def test_bad_solver_settings_raise(tol: float, max_iter: int) -> None:
    """Non-positive tol or sub-unit max_iter are rejected with ValidationError."""
    with pytest.raises(ValidationError):
        implied_volatility(5.0, 100.0, 100.0, 0.5, 0.03, 0.0, tol=tol, max_iter=max_iter)


def test_non_finite_price_raises() -> None:
    """A non-finite (NaN/inf) price is rejected with ValidationError."""
    with pytest.raises(ValidationError):
        implied_volatility(float("nan"), 100.0, 100.0, 0.5, 0.03, 0.0, kind="call")


def test_non_broadcastable_inputs_raise() -> None:
    """Incompatible array shapes raise ValidationError rather than crashing."""
    prices = np.array([1.0, 2.0, 3.0])
    strikes = np.array([100.0, 105.0])
    with pytest.raises(ValidationError):
        implied_volatility(prices, 100.0, strikes, 0.5, 0.03, 0.0, kind="call")


def test_newton_path_used_when_well_conditioned(monkeypatch: pytest.MonkeyPatch) -> None:
    """Near ATM the answer comes from Newton, not the Brent fallback."""
    import nnvsbs.pricing.iv as iv_mod

    def _boom(*args: object, **kwargs: object) -> float:
        raise AssertionError("Brent fallback should not run on the well-conditioned ATM case")

    monkeypatch.setattr(iv_mod, "_brent", _boom)
    price, _ = _bs_price_vega_scalar(0.2, 100.0, 100.0, 0.5, 0.03, 0.0, kind="call")
    recovered = float(implied_volatility(price, 100.0, 100.0, 0.5, 0.03, 0.0, kind="call"))
    assert abs(recovered - 0.2) <= 1e-10


def test_brenner_subrahmanyam_seed_vectorized() -> None:
    """The vectorized BS seed is positive, finite, and broadcasts inputs."""
    price = np.array([1.0, 4.0, 9.0])
    seed = _brenner_subrahmanyam_seed(price, 100.0, 0.5)
    assert seed.shape == (3,)
    assert np.all(seed > 0.0)
    assert np.all(np.isfinite(seed))
    # closed form: sqrt(2 pi / T) * price / S
    expected = math.sqrt(2.0 * math.pi / 0.5) * price / 100.0
    np.testing.assert_allclose(seed, expected, rtol=1e-12)


def test_brenner_subrahmanyam_seed_degenerate_fallback() -> None:
    """A zero price yields the safe 0.5 seed rather than a zero/NaN start."""
    seed = _brenner_subrahmanyam_seed(np.array([0.0]), 100.0, 0.5)
    np.testing.assert_allclose(seed, np.array([0.5]))


def test_brenner_subrahmanyam_seed_rejects_bad_params() -> None:
    """Non-positive spot / expiry in the seed helper raise ValidationError."""
    with pytest.raises(ValidationError):
        _brenner_subrahmanyam_seed(np.array([1.0]), -1.0, 0.5)
    with pytest.raises(ValidationError):
        _brenner_subrahmanyam_seed(np.array([1.0]), 100.0, 0.0)


def test_brenner_subrahmanyam_scalar_positive_and_fallback() -> None:
    """The scalar BS seed is the closed form for a positive price, 0.5 otherwise."""
    expected = math.sqrt(2.0 * math.pi / 0.5) * (4.0 / 100.0)
    assert _brenner_subrahmanyam_scalar(4.0, 100.0, 0.5) == pytest.approx(expected, rel=1e-12)
    # A non-positive price would seed a degenerate (<= 0) vol -> safe 0.5 fallback.
    assert _brenner_subrahmanyam_scalar(0.0, 100.0, 0.5) == 0.5
    assert _brenner_subrahmanyam_scalar(-1.0, 100.0, 0.5) == 0.5


def test_as_1d_rejects_non_finite() -> None:
    """The 1-D coercion helper rejects NaN/inf input with ValidationError."""
    with pytest.raises(ValidationError):
        _as_1d([1.0, float("inf")], name="x")
    with pytest.raises(ValidationError):
        _as_1d(np.array([1.0, np.nan]), name="x")


def test_as_1d_coerces_scalar_and_sequence() -> None:
    """The 1-D coercion helper flattens scalars and nested sequences to 1-D float."""
    np.testing.assert_array_equal(_as_1d(3.0, name="x"), np.array([3.0]))
    np.testing.assert_array_equal(_as_1d([[1.0, 2.0]], name="x"), np.array([1.0, 2.0]))
