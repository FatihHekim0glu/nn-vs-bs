"""Implied-volatility solver (Newton with a bracketed Brent fallback).

Inverts the Black-Scholes price for the volatility that reproduces an observed
option price. The primary path is Newton-Raphson seeded with the Brenner-Subrahmanyam
at-the-money approximation and accelerated by the analytic vega; if Newton leaves
the no-arbitrage bracket or stalls, the solver falls back to a robust bracketed
Brent root find (``scipy.optimize.brentq``). Validated to ``1e-8`` against
``py_vollib`` in the parity tests.

IMPLIED VOLATILITY IS AN ANALYSIS OUTPUT ONLY. It is a deterministic Black-Scholes
inversion of the *target price*, so it must NEVER enter the neural-net feature
matrix when the label is price — doing so would leak the label (see
:mod:`nnvsbs.features.build`). This module exists to *compute* the smile for
plotting and diagnostics, not to feed the model.

``scipy`` (the ``[data]`` extra) is imported lazily inside the solver. Importing
this module has no side effects.
"""

from __future__ import annotations

from nnvsbs._typing import FloatArray
from nnvsbs.pricing.black_scholes import OptionKind


def implied_volatility(
    price: FloatArray,
    s: FloatArray,
    k: FloatArray,
    t: FloatArray,
    r: FloatArray,
    q: FloatArray,
    *,
    kind: OptionKind = "call",
    tol: float = 1e-8,
    max_iter: int = 100,
) -> FloatArray:
    """Solve for the Black-Scholes implied volatility of an observed price.

    Vectorized over broadcastable inputs. Each element is solved by Newton-Raphson
    (analytic-vega Newton step from a Brenner-Subrahmanyam seed) with a bracketed
    Brent fallback, to a price tolerance of ``tol``.

    ANALYSIS OUTPUT ONLY: the returned IV must never be used as a model feature
    when the label is price (it is a one-to-one inversion of that price).

    Parameters
    ----------
    price:
        Observed option price(s) to invert (must be within the no-arbitrage
        bounds for the given parameters).
    s, k, t, r, q:
        Spot, strike, time-to-expiry (years), risk-free rate, and continuous
        dividend yield.
    kind:
        ``"call"`` (default) or ``"put"``.
    tol:
        Absolute price tolerance for convergence (default ``1e-8``).
    max_iter:
        Maximum Newton iterations before falling back to Brent (default ``100``).

    Returns
    -------
    FloatArray
        The implied volatility(ies), same broadcast shape as the inputs.

    Raises
    ------
    ValidationError
        If any of ``s, k, t`` is non-positive or ``kind`` is unknown.
    ConvergenceError
        If a price lies outside the no-arbitrage bounds (no implied vol exists)
        or neither Newton nor Brent reaches ``tol`` within the iteration budget.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def _brenner_subrahmanyam_seed(
    price: FloatArray,
    s: FloatArray,
    t: FloatArray,
) -> FloatArray:
    """Return the Brenner-Subrahmanyam at-the-money implied-vol seed.

    The closed-form ATM approximation ``sigma_0 ~ sqrt(2 pi / T) * price / S``
    gives a fast, stable starting point for the Newton iteration.

    Parameters
    ----------
    price:
        Observed option price(s).
    s, t:
        Spot and time-to-expiry (years).

    Returns
    -------
    FloatArray
        The seed volatility(ies).

    Raises
    ------
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
