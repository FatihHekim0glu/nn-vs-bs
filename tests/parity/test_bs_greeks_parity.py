"""Parity tests for the hand-rolled Black-Scholes Greeks vs py_vollib (Merton).

The hand-rolled kernel returns *raw* analytic Greeks (per unit move): vega per
1.00 of vol, theta per year, rho per 1.00 of rate. ``py_vollib`` reports the
trader-scaled conventions (vega per 1%% vol, theta per calendar day, rho per 1%%
rate), so the references are rescaled by the documented factors before the
``1e-8`` comparison. Delta and gamma share the same (raw) convention in both.

These tests own the deep Greek coverage for the ``pricing/black_scholes`` module;
the shared ``tests/parity/test_black_scholes_parity.py`` covers the price grid.
"""

from __future__ import annotations

import numpy as np
import pytest

from nnvsbs.pricing.black_scholes import (
    BlackScholesGreeks,
    OptionKind,
    bs_delta,
    bs_gamma,
    bs_price,
    bs_rho,
    bs_theta,
    bs_vega,
)

# Trader-scaling factors py_vollib applies to the raw analytic Greeks.
_VEGA_SCALE = 0.01  # per 1% of vol
_THETA_SCALE = 1.0 / 365.0  # per calendar day
_RHO_SCALE = 0.01  # per 1% of rate


def _a(value: float) -> np.ndarray:
    """Wrap a scalar as a 0-D float64 array (the kernels' ``FloatArray`` input)."""
    return np.asarray(value, dtype="float64")


@pytest.mark.parity
@pytest.mark.parametrize(("kind", "flag"), [("call", "c"), ("put", "p")])
def test_bs_greeks_match_py_vollib(
    bs_grid: dict[str, np.ndarray], kind: OptionKind, flag: str
) -> None:
    """Delta/gamma/vega/theta/rho match py_vollib (rescaled) over the grid to 1e-8."""
    pytest.importorskip("py_vollib")
    from py_vollib.black_scholes_merton.greeks import analytical as g

    s, k, t = bs_grid["S"], bs_grid["K"], bs_grid["T"]
    r, q, sigma = bs_grid["r"], bs_grid["q"], bs_grid["sigma"]
    rows = list(zip(s, k, t, r, q, sigma, strict=True))

    def ref(func: object) -> np.ndarray:
        fn = func  # py_vollib analytical greek: (flag, S, K, t, r, sigma, q)
        return np.array(
            [
                fn(flag, float(si), float(ki), float(ti), float(ri), float(vi), float(qi))  # type: ignore[operator]
                for si, ki, ti, ri, qi, vi in rows
            ],
            dtype="float64",
        )

    def close(actual: np.ndarray, expected: np.ndarray) -> None:
        np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=1e-8, rtol=0.0)

    close(bs_delta(s, k, t, r, q, sigma, kind=kind), ref(g.delta))
    close(bs_gamma(s, k, t, r, q, sigma), ref(g.gamma))
    close(bs_vega(s, k, t, r, q, sigma) * _VEGA_SCALE, ref(g.vega))
    close(bs_theta(s, k, t, r, q, sigma, kind=kind) * _THETA_SCALE, ref(g.theta))
    close(bs_rho(s, k, t, r, q, sigma, kind=kind) * _RHO_SCALE, ref(g.rho))


@pytest.mark.parity
def test_greeks_bundle_matches_scalar_functions(near_atm: dict[str, object]) -> None:
    """BlackScholesGreeks.compute agrees with the individual scalar bs_* functions."""
    s = float(near_atm["S"])  # type: ignore[arg-type]
    k = float(near_atm["K"])  # type: ignore[arg-type]
    t = float(near_atm["T"])  # type: ignore[arg-type]
    r = float(near_atm["r"])  # type: ignore[arg-type]
    q = float(near_atm["q"])  # type: ignore[arg-type]
    sigma = float(near_atm["sigma"])  # type: ignore[arg-type]
    sa, ka, ta, ra, qa, va = _a(s), _a(k), _a(t), _a(r), _a(q), _a(sigma)

    bundle = BlackScholesGreeks.compute(s, k, t, r, q, sigma, kind="call")
    assert bundle.price == pytest.approx(
        float(bs_price(sa, ka, ta, ra, qa, va, kind="call")), abs=1e-12
    )
    assert bundle.delta == pytest.approx(
        float(bs_delta(sa, ka, ta, ra, qa, va, kind="call")), abs=1e-12
    )
    assert bundle.gamma == pytest.approx(float(bs_gamma(sa, ka, ta, ra, qa, va)), abs=1e-12)
    assert bundle.vega == pytest.approx(float(bs_vega(sa, ka, ta, ra, qa, va)), abs=1e-12)
    assert bundle.theta == pytest.approx(
        float(bs_theta(sa, ka, ta, ra, qa, va, kind="call")), abs=1e-12
    )
    assert bundle.rho == pytest.approx(
        float(bs_rho(sa, ka, ta, ra, qa, va, kind="call")), abs=1e-12
    )
    assert bundle.kind == "call"
    assert bundle.to_dict()["kind"] == "call"


@pytest.mark.parity
def test_boundary_deep_itm_otm_and_short_expiry() -> None:
    """Boundary behaviour: deep ITM/OTM no-arb bounds and tiny-T intrinsic limit."""
    r, q, sigma = _a(0.03), _a(0.0), _a(0.20)
    # Deep ITM call lies between discounted intrinsic and the no-arb upper bound
    # S e^{-qT}; deep OTM call is essentially worthless.
    deep_itm = float(bs_price(_a(500.0), _a(100.0), _a(1.0), r, q, sigma, kind="call"))
    deep_otm = float(bs_price(_a(20.0), _a(100.0), _a(1.0), r, q, sigma, kind="call"))
    disc_intrinsic = 500.0 * np.exp(-0.0) - 100.0 * np.exp(-0.03)
    upper_bound = 500.0 * np.exp(-0.0)
    assert disc_intrinsic <= deep_itm <= upper_bound + 1e-9
    assert deep_itm == pytest.approx(disc_intrinsic, abs=1e-6)
    assert 0.0 <= deep_otm < 1e-6
    # As T -> 0 the price collapses to the (undiscounted) intrinsic value.
    near_zero_itm = float(bs_price(_a(120.0), _a(100.0), _a(1e-8), r, q, sigma, kind="call"))
    assert near_zero_itm == pytest.approx(20.0, abs=1e-4)
    short = float(bs_price(_a(100.0), _a(100.0), _a(1e-6), r, q, sigma, kind="call"))
    assert np.isfinite(short)
    assert short >= 0.0


@pytest.mark.parity
def test_put_and_call_prices_are_nonnegative(bs_grid: dict[str, np.ndarray]) -> None:
    """No-arbitrage: every BS call/put price over the grid is non-negative."""
    s, k, t = bs_grid["S"], bs_grid["K"], bs_grid["T"]
    r, q, sigma = bs_grid["r"], bs_grid["q"], bs_grid["sigma"]
    assert bool((bs_price(s, k, t, r, q, sigma, kind="call") >= 0.0).all())
    assert bool((bs_price(s, k, t, r, q, sigma, kind="put") >= 0.0).all())
