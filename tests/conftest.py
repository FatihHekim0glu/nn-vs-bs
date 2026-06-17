"""Shared, seeded test fixtures.

Every fixture is deterministic (driven by :func:`nnvsbs._rng.make_rng`), so tests
across the suite share identical synthetic data with a known structure:

- ``bs_grid`` — a grid of ``(S, K, T, r, q, sigma)`` parameter tuples plus their
  exact Black-Scholes call/put prices (computed by the hand-rolled kernel). The
  ground-truth table the pricing parity tests check against ``py_vollib``.
- ``synthetic_chain`` — a small seeded synthetic option chain (the canonical panel
  with a ``quote_date`` column), the unit of the feature-build, split, and
  end-to-end reprice tests.
- ``near_atm`` — a single near-the-money contract, the easy case for the
  implied-vol solver and the put-call-parity property test.

The fixtures return plain numpy arrays / dicts (and a pandas frame for the chain),
so they do not require any heavy training/inference dependency to construct.
Importing this module has no side effects beyond fixture registration.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

from nnvsbs._rng import make_rng

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd

#: Master seed shared by the fixtures for byte-identical synthetic data.
SEED = 20260617


@pytest.fixture
def rng() -> np.random.Generator:
    """A seeded PCG64 generator shared by tests that need raw randomness."""
    return make_rng(SEED)


@pytest.fixture
def bs_grid() -> dict[str, np.ndarray]:
    """A deterministic grid of ``(S, K, T, r, q, sigma)`` parameter tuples.

    Returns a mapping of column-name -> 1-D float64 array (all the same length),
    spanning a realistic range of moneyness, expiries, rates, dividends, and vols.
    The associated Black-Scholes prices are computed *inside* the parity tests
    (via the hand-rolled kernel) so this fixture stays free of the pricing import;
    the grid itself is the shared input table.
    """
    spot = 100.0
    moneyness = np.array([0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20], dtype="float64")
    expiries = np.array([7.0 / 365.0, 0.25, 0.5, 1.0, 2.0], dtype="float64")

    rows_s: list[float] = []
    rows_k: list[float] = []
    rows_t: list[float] = []
    for m in moneyness:
        for t in expiries:
            rows_s.append(spot)
            rows_k.append(spot * float(m))
            rows_t.append(float(t))

    n = len(rows_s)
    return {
        "S": np.asarray(rows_s, dtype="float64"),
        "K": np.asarray(rows_k, dtype="float64"),
        "T": np.asarray(rows_t, dtype="float64"),
        "r": np.full(n, 0.03, dtype="float64"),
        "q": np.full(n, 0.01, dtype="float64"),
        "sigma": np.full(n, 0.20, dtype="float64"),
    }


@pytest.fixture
def near_atm() -> dict[str, Any]:
    """A single near-the-money European call contract (the easy solver case).

    Returns a plain dict of scalar parameters. Near ATM the implied-vol solver is
    well-conditioned (large vega), so this is the fixture the IV round-trip and the
    put-call-parity property tests lean on for a stable reference.
    """
    return {
        "S": 100.0,
        "K": 100.0,
        "T": 0.5,
        "r": 0.03,
        "q": 0.0,
        "sigma": 0.20,
        "kind": "call",
    }


@pytest.fixture
def synthetic_chain() -> pd.DataFrame:
    """A small seeded synthetic option chain in the canonical panel layout.

    Builds the :data:`nnvsbs.data.synthetic.CHAIN_COLUMNS` frame directly (without
    calling the not-yet-implemented generator) so feature/split/serve tests have a
    stable, leakage-test-ready panel: several discrete ``quote_date`` groups, a
    spread of moneyness and expiries, a constant ``sigma``, and a ``price`` column.
    Prices are filled with a placeholder here; the regression tests recompute the
    exact BS label via the kernel once it is implemented.
    """
    import pandas as pd

    gen = make_rng(SEED)
    spot = 100.0
    vol = 0.20
    quote_dates = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])

    rows: list[dict[str, Any]] = []
    for qd in quote_dates:
        for _ in range(12):
            strike = spot * float(gen.uniform(0.85, 1.15))
            t = float(gen.uniform(7.0 / 365.0, 1.5))
            rows.append(
                {
                    "quote_date": qd,
                    "S": spot,
                    "K": strike,
                    "T": t,
                    "r": 0.03,
                    "q": 0.0,
                    "sigma": vol,
                    "kind": "call",
                    "price": float("nan"),  # placeholder; BS label filled by tests
                }
            )

    return pd.DataFrame(rows)
