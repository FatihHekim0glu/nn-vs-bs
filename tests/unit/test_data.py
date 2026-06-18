"""Unit tests for the option-data sources (``nnvsbs.data``).

Covers the two data-group deliverables:

- :mod:`nnvsbs.data.synthetic` - the seeded Black-Scholes-labeled grid generator.
  Tests assert *determinism* (a given seed reproduces a byte-identical chain),
  *BS-consistency* (every label is the exact Black-Scholes price of its row), the
  canonical panel schema, the discrete quote-date groups the leakage-free split
  needs, and the input-validation guardrails.
- :mod:`nnvsbs.data.chains` - the live yfinance loader. Tests assert it *degrades
  to a synthetic chain offline* (yfinance absent / empty fetch), threads the
  requested rate/dividend through, honors the point-in-time (PIT) spot hook, and
  builds the canonical panel from a faked yfinance chain - plus the bid/ask mid
  fallback logic.

To stay decoupled from the (separately-implemented) Black-Scholes kernel, the
numeric tests monkeypatch :func:`nnvsbs.pricing.black_scholes.bs_price` with a
self-contained reference Black-Scholes; one extra test exercises the *real* kernel
when it is implemented and skips while it is still a stub.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from nnvsbs._exceptions import InsufficientDataError, ValidationError
from nnvsbs.data.chains import (
    _mid_price,
    _normalize_leg,
    _resolve_spot,
    _synthetic_fallback,
    load_option_chain,
)
from nnvsbs.data.synthetic import (
    CHAIN_COLUMNS,
    SyntheticChain,
    generate_synthetic_chain,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections.abc import Iterator


# --------------------------------------------------------------------------- #
# Reference Black-Scholes (test oracle only - NOT the shipped kernel)          #
# --------------------------------------------------------------------------- #
def _reference_bs(
    s: object,
    k: object,
    t: object,
    r: object,
    q: object,
    sigma: object,
    *,
    kind: str = "call",
) -> np.ndarray:
    """A self-contained vectorized Black-Scholes price used to label/verify rows."""
    s_ = np.asarray(s, dtype="float64")
    k_ = np.asarray(k, dtype="float64")
    t_ = np.asarray(t, dtype="float64")
    r_ = np.asarray(r, dtype="float64")
    q_ = np.asarray(q, dtype="float64")
    v_ = np.asarray(sigma, dtype="float64")
    d1 = (np.log(s_ / k_) + (r_ - q_ + 0.5 * v_**2) * t_) / (v_ * np.sqrt(t_))
    d2 = d1 - v_ * np.sqrt(t_)
    if kind == "call":
        return s_ * np.exp(-q_ * t_) * norm.cdf(d1) - k_ * np.exp(-r_ * t_) * norm.cdf(d2)
    return k_ * np.exp(-r_ * t_) * norm.cdf(-d2) - s_ * np.exp(-q_ * t_) * norm.cdf(-d1)


@pytest.fixture
def patched_bs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the project BS kernel with the reference pricer for numeric tests."""
    monkeypatch.setattr("nnvsbs.pricing.black_scholes.bs_price", _reference_bs)


# --------------------------------------------------------------------------- #
# Synthetic generator - determinism, schema, BS-consistency, groups            #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_generate_returns_synthetic_chain_with_canonical_schema(patched_bs: None) -> None:
    """The generator returns a ``SyntheticChain`` with the canonical panel layout."""
    chain = generate_synthetic_chain(n_quotes=200, seed=7)

    assert isinstance(chain, SyntheticChain)
    assert chain.data_source == "synthetic"
    assert chain.n_quotes == 200
    assert chain.frame.shape == (200, len(CHAIN_COLUMNS))
    assert list(chain.frame.columns) == list(CHAIN_COLUMNS)


@pytest.mark.unit
def test_generate_is_deterministic_for_a_fixed_seed(patched_bs: None) -> None:
    """The same seed reproduces a byte-identical chain; a new seed differs."""
    a = generate_synthetic_chain(n_quotes=300, seed=7).frame
    b = generate_synthetic_chain(n_quotes=300, seed=7).frame
    c = generate_synthetic_chain(n_quotes=300, seed=8).frame

    assert a.equals(b)
    # A different seed moves the sampled strikes/expiries (not a no-op reshuffle).
    assert not a["K"].equals(c["K"])
    assert not a["T"].equals(c["T"])


@pytest.mark.unit
def test_labels_are_exact_black_scholes_prices(patched_bs: None) -> None:
    """Every ``price`` label equals the Black-Scholes price of its own row."""
    frame = generate_synthetic_chain(n_quotes=400, seed=7).frame

    expected = np.empty(len(frame), dtype="float64")
    for kind in ("call", "put"):
        mask = (frame["kind"] == kind).to_numpy()
        expected[mask] = _reference_bs(
            frame.loc[mask, "S"].to_numpy(),
            frame.loc[mask, "K"].to_numpy(),
            frame.loc[mask, "T"].to_numpy(),
            frame.loc[mask, "r"].to_numpy(),
            frame.loc[mask, "q"].to_numpy(),
            frame.loc[mask, "sigma"].to_numpy(),
            kind=kind,
        )
    np.testing.assert_allclose(frame["price"].to_numpy(), expected, atol=1e-12)
    # Black-Scholes prices for in-grid strikes are strictly positive and finite.
    assert bool(np.isfinite(frame["price"]).all())
    assert bool((frame["price"] > 0.0).all())


@pytest.mark.unit
def test_chain_has_multiple_quote_date_groups(patched_bs: None) -> None:
    """The panel carries several discrete quote dates so the group split has folds."""
    frame = generate_synthetic_chain(n_quotes=500, seed=7).frame

    assert frame["quote_date"].nunique() >= 2
    # Every group is non-empty (round-robin assignment over the discrete dates).
    assert bool((frame.groupby("quote_date").size() > 0).all())
    assert set(frame["kind"].unique()) <= {"call", "put"}


@pytest.mark.unit
def test_grid_parameters_are_honored(patched_bs: None) -> None:
    """Sampled strikes/expiries fall inside the requested moneyness/expiry ranges."""
    frame = generate_synthetic_chain(
        n_quotes=250,
        spot=100.0,
        moneyness_range=(0.9, 1.1),
        expiry_range=(0.1, 1.0),
        seed=7,
    ).frame

    moneyness = frame["K"] / frame["S"]
    assert moneyness.min() >= 0.9 - 1e-9
    assert moneyness.max() <= 1.1 + 1e-9
    assert frame["T"].min() >= 0.1 - 1e-9
    assert frame["T"].max() <= 1.0 + 1e-9
    assert bool((frame["S"] == 100.0).all())


@pytest.mark.unit
def test_metadata_to_dict_is_json_safe(patched_bs: None) -> None:
    """``SyntheticChain.to_dict`` emits plain JSON-serializable scalars (no frame)."""
    meta = generate_synthetic_chain(n_quotes=50, spot=120.0, vol=0.25, seed=3).to_dict()

    assert meta == {
        "n_quotes": 50,
        "seed": 3,
        "spot": 120.0,
        "vol": 0.25,
        "data_source": "synthetic",
        "extra": {},
    }
    assert isinstance(meta["spot"], float)
    assert isinstance(meta["n_quotes"], int)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"n_quotes": 0}, ValidationError),
        ({"n_quotes": -5}, ValidationError),
        ({"n_quotes": 3}, InsufficientDataError),
        ({"spot": 0.0}, ValidationError),
        ({"spot": -10.0}, ValidationError),
        ({"vol": 0.0}, ValidationError),
        ({"vol": -0.2}, ValidationError),
        ({"r": float("nan")}, ValidationError),
        ({"q": float("inf")}, ValidationError),
        ({"moneyness_range": (1.2, 0.8)}, ValidationError),
        ({"moneyness_range": (0.0, 1.2)}, ValidationError),
        ({"moneyness_range": (0.8, float("inf"))}, ValidationError),
        ({"expiry_range": (-0.1, 1.0)}, ValidationError),
        ({"expiry_range": (1.0, 1.0)}, ValidationError),
        ({"expiry_range": (float("nan"), 1.0)}, ValidationError),
    ],
)
def test_generate_rejects_bad_inputs(kwargs: dict[str, object], exc: type[Exception]) -> None:
    """Out-of-domain grid parameters raise before any sampling/pricing happens."""
    with pytest.raises(exc):
        generate_synthetic_chain(**kwargs)  # type: ignore[arg-type]


@pytest.mark.unit
def test_real_kernel_labels_consistently_when_implemented() -> None:
    """When the shipped BS kernel exists, its labels are self-consistent.

    Skips while ``bs_price`` is still the typed stub (raises ``NotImplementedError``),
    so this test starts passing automatically once the pricing group lands the kernel.
    """
    from nnvsbs.pricing.black_scholes import bs_price

    try:
        bs_price(100.0, 100.0, 0.5, 0.03, 0.0, 0.2, kind="call")
    except NotImplementedError:
        pytest.skip("bs_price kernel not yet implemented")

    frame = generate_synthetic_chain(n_quotes=120, seed=7).frame
    for kind in ("call", "put"):
        sub = frame[frame["kind"] == kind]
        if sub.empty:
            continue
        expected = np.asarray(
            bs_price(
                sub["S"].to_numpy(),
                sub["K"].to_numpy(),
                sub["T"].to_numpy(),
                sub["r"].to_numpy(),
                sub["q"].to_numpy(),
                sub["sigma"].to_numpy(),
                kind=kind,
            ),
            dtype="float64",
        )
        np.testing.assert_allclose(sub["price"].to_numpy(), expected, atol=1e-10)


# --------------------------------------------------------------------------- #
# Mid-price helper                                                             #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_mid_price_uses_bid_ask_then_falls_back_to_last() -> None:
    """A two-sided quote averages bid/ask; one-sided/NaN quotes use the last trade."""
    bid = pd.Series([1.0, 0.0, 2.0, np.nan])
    ask = pd.Series([1.2, 3.0, 0.0, np.nan])
    last = pd.Series([1.05, 2.90, 1.90, 5.00])

    mid = _mid_price(bid, ask, last)

    np.testing.assert_allclose(mid.to_numpy(), [1.10, 2.90, 1.90, 5.00], atol=1e-12)


# --------------------------------------------------------------------------- #
# Live loader - offline degradation, PIT hook, validation                      #
# --------------------------------------------------------------------------- #
@pytest.mark.unit
def test_loader_degrades_to_synthetic_offline(patched_bs: None) -> None:
    """With yfinance unavailable the loader returns a synthetic canonical panel."""
    frame, source = load_option_chain("SPY")

    assert source == "synthetic"
    assert list(frame.columns) == list(CHAIN_COLUMNS)
    assert not frame.empty


@pytest.mark.unit
def test_loader_threads_rate_and_dividend_into_fallback(patched_bs: None) -> None:
    """The requested ``r``/``q`` are carried into the offline synthetic fallback."""
    frame, source = load_option_chain("AAPL", r=0.05, q=0.02)

    assert source == "synthetic"
    assert frame["r"].eq(0.05).all()
    assert frame["q"].eq(0.02).all()


@pytest.mark.unit
def test_synthetic_fallback_returns_canonical_frame(patched_bs: None) -> None:
    """``_synthetic_fallback`` yields just the canonical panel (not the wrapper)."""
    frame = _synthetic_fallback(r=0.03, q=0.0)

    assert isinstance(frame, pd.DataFrame)
    assert list(frame.columns) == list(CHAIN_COLUMNS)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"ticker": ""}, ValidationError),
        ({"ticker": "   "}, ValidationError),
        ({"max_expiries": 0}, ValidationError),
        ({"max_expiries": -3}, ValidationError),
    ],
)
def test_loader_rejects_bad_inputs(kwargs: dict[str, object], exc: type[Exception]) -> None:
    """An empty ticker or non-positive expiry cap raises before any fetch."""
    with pytest.raises(exc):
        load_option_chain(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- #
# Live fetch internals via a faked yfinance module                             #
# --------------------------------------------------------------------------- #
def _fake_leg(strikes: list[float], *, with_iv: bool = True) -> pd.DataFrame:
    """Build a raw yfinance-style option leg frame for the fetch-path tests."""
    n = len(strikes)
    data = {
        "strike": strikes,
        "bid": [1.0] * n,
        "ask": [1.4] * n,
        "lastPrice": [1.2] * n,
    }
    if with_iv:
        data["impliedVolatility"] = [0.2] * n
    return pd.DataFrame(data)


class _FakeTicker:
    """A minimal stand-in for ``yfinance.Ticker`` exposing the fetched surface."""

    def __init__(self, _symbol: str) -> None:
        self.options = ("2026-07-17", "2026-08-21")
        self.fast_info = SimpleNamespace(last_price=123.45)

    def option_chain(self, _expiry: str) -> SimpleNamespace:
        return SimpleNamespace(
            calls=_fake_leg([110.0, 120.0, 130.0]),
            puts=_fake_leg([110.0, 120.0, 130.0]),
        )


@pytest.fixture
def fake_yfinance(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Install a fake ``yfinance`` module so the live-fetch path is exercisable."""
    fake = SimpleNamespace(Ticker=_FakeTicker)
    monkeypatch.setitem(sys.modules, "yfinance", fake)
    yield
    # monkeypatch.setitem auto-restores sys.modules on teardown.


@pytest.mark.unit
def test_loader_builds_canonical_panel_from_live_chain(fake_yfinance: None) -> None:
    """A successful (faked) fetch yields the canonical panel tagged ``yfinance``."""
    frame, source = load_option_chain("SPY", r=0.04, q=0.01, max_expiries=2)

    assert source == "yfinance"
    assert list(frame.columns) == list(CHAIN_COLUMNS)
    # 2 expiries * (3 calls + 3 puts) = 12 contracts, all mids = (1.0+1.4)/2 = 1.2.
    assert len(frame) == 12
    assert set(frame["kind"].unique()) == {"call", "put"}
    assert frame["S"].eq(123.45).all()
    assert frame["r"].eq(0.04).all()
    assert frame["q"].eq(0.01).all()
    np.testing.assert_allclose(frame["price"].to_numpy(), 1.2, atol=1e-12)
    assert (frame["T"] > 0.0).all()


@pytest.mark.unit
def test_pit_spot_overrides_live_underlying(fake_yfinance: None) -> None:
    """The PIT hook replaces the live spot with the supplied as-of underlying."""
    frame, source = load_option_chain("SPY", pit_spot=200.0, max_expiries=1)

    assert source == "yfinance"
    assert frame["S"].eq(200.0).all()


@pytest.mark.unit
def test_loader_skips_unfetchable_expiry(monkeypatch: pytest.MonkeyPatch) -> None:
    """An expiry whose ``option_chain`` raises is skipped; the rest still load."""

    class _FlakyTicker:
        def __init__(self, _symbol: str) -> None:
            self.options = ("2026-07-17", "2026-08-21")
            self.fast_info = SimpleNamespace(last_price=100.0)

        def option_chain(self, expiry: str) -> SimpleNamespace:
            if expiry == "2026-07-17":
                raise RuntimeError("transient fetch error")
            return SimpleNamespace(
                calls=_fake_leg([100.0, 110.0]),
                puts=_fake_leg([100.0, 110.0]),
            )

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=_FlakyTicker))

    frame, source = load_option_chain("SPY", max_expiries=2)
    assert source == "yfinance"
    # Only the second expiry's 4 contracts (2 calls + 2 puts) survive.
    assert len(frame) == 4


@pytest.mark.unit
def test_loader_degrades_when_all_legs_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """When every expiry yields only empty legs the loader degrades to synthetic."""
    monkeypatch.setattr("nnvsbs.pricing.black_scholes.bs_price", _reference_bs)

    empty_leg = pd.DataFrame({"strike": [], "bid": [], "ask": [], "lastPrice": []})

    class _EmptyLegTicker:
        def __init__(self, _symbol: str) -> None:
            self.options = ("2026-07-17",)
            self.fast_info = SimpleNamespace(last_price=100.0)

        def option_chain(self, _expiry: str) -> SimpleNamespace:
            return SimpleNamespace(calls=empty_leg, puts=empty_leg)

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=_EmptyLegTicker))

    _frame, source = load_option_chain("SPY")
    assert source == "synthetic"


@pytest.mark.unit
def test_loader_degrades_when_no_expiries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ticker with no listed expiries degrades to the synthetic fallback."""
    monkeypatch.setattr("nnvsbs.pricing.black_scholes.bs_price", _reference_bs)

    class _NoExpiryTicker:
        def __init__(self, _symbol: str) -> None:
            self.options = ()

    monkeypatch.setitem(sys.modules, "yfinance", SimpleNamespace(Ticker=_NoExpiryTicker))

    _frame, source = load_option_chain("ZZZZ")
    assert source == "synthetic"


@pytest.mark.unit
def test_resolve_spot_prefers_pit_then_validates() -> None:
    """``_resolve_spot`` honors a positive PIT spot and rejects a non-positive one."""
    assert _resolve_spot(object(), pit_spot=150.0) == 150.0
    with pytest.raises(ValidationError):
        _resolve_spot(object(), pit_spot=0.0)


@pytest.mark.unit
def test_resolve_spot_reads_fast_info_then_info() -> None:
    """Without a PIT spot, the live spot is read from fast_info, else ``info``."""
    fast = SimpleNamespace(fast_info=SimpleNamespace(last_price=99.5))
    assert _resolve_spot(fast, pit_spot=None) == 99.5

    info_only = SimpleNamespace(fast_info=None, info={"regularMarketPrice": 88.0})
    assert _resolve_spot(info_only, pit_spot=None) == 88.0

    missing = SimpleNamespace(fast_info=None, info={})
    with pytest.raises(ValidationError):
        _resolve_spot(missing, pit_spot=None)


@pytest.mark.unit
def test_resolve_spot_uses_mapping_fast_info_and_previous_close() -> None:
    """A mapping-style ``fast_info`` and the ``previousClose`` fallback are honored."""

    class _MappingFastInfo:
        """A ``fast_info`` lacking ``last_price`` but supporting ``["lastPrice"]``."""

        def __getitem__(self, key: str) -> float:
            return {"lastPrice": 77.25}[key]

    mapping = SimpleNamespace(fast_info=_MappingFastInfo())
    assert _resolve_spot(mapping, pit_spot=None) == 77.25

    prev_close = SimpleNamespace(fast_info=None, info={"previousClose": 66.5})
    assert _resolve_spot(prev_close, pit_spot=None) == 66.5


@pytest.mark.unit
def test_resolve_spot_rejects_non_numeric_and_mapping_failure() -> None:
    """A non-numeric live spot, or a ``fast_info`` that raises on access, is rejected."""

    class _RaisingFastInfo:
        """A ``fast_info`` without ``last_price`` whose ``[...]`` access raises."""

        def __getitem__(self, key: str) -> float:
            raise KeyError(key)

    # fast_info has no usable last_price and mapping access raises -> falls to info
    # (empty) -> no candidate -> ValidationError.
    raises = SimpleNamespace(fast_info=_RaisingFastInfo(), info={})
    with pytest.raises(ValidationError):
        _resolve_spot(raises, pit_spot=None)

    # A non-numeric candidate from info cannot be coerced -> ValidationError.
    non_numeric = SimpleNamespace(fast_info=None, info={"regularMarketPrice": "n/a"})
    with pytest.raises(ValidationError):
        _resolve_spot(non_numeric, pit_spot=None)


@pytest.mark.unit
def test_normalize_leg_drops_dead_quotes_and_carries_context() -> None:
    """Rows with a non-positive mid or strike are dropped; shared context stamped."""
    raw = pd.DataFrame(
        {
            "strike": [100.0, 110.0, -5.0],
            "bid": [1.0, 0.0, 1.0],
            "ask": [1.2, 0.0, 1.2],
            "lastPrice": [1.1, 0.0, 1.1],  # row 1 has no usable price -> dropped
            "impliedVolatility": [0.2, 0.2, 0.2],
        }
    )
    block = _normalize_leg(
        raw,
        spot=120.0,
        t_years=0.5,
        r=0.03,
        q=0.0,
        kind="call",
        quote_date=pd.Timestamp("2026-01-05"),
    )
    assert block is not None
    # Only the first row survives (row 1 has a 0 price, row 2 a negative strike).
    assert len(block) == 1
    assert list(block.columns) == list(CHAIN_COLUMNS)
    assert block["S"].iloc[0] == 120.0
    assert block["kind"].iloc[0] == "call"
    assert block["price"].iloc[0] == pytest.approx(1.1)


@pytest.mark.unit
def test_normalize_leg_handles_empty_and_missing_strike() -> None:
    """An empty leg or one lacking a strike column returns ``None`` (skipped)."""
    assert (
        _normalize_leg(
            pd.DataFrame({"strike": []}),
            spot=100.0,
            t_years=0.5,
            r=0.03,
            q=0.0,
            kind="put",
            quote_date=pd.Timestamp("2026-01-05"),
        )
        is None
    )
    assert (
        _normalize_leg(
            pd.DataFrame({"bid": [1.0]}),
            spot=100.0,
            t_years=0.5,
            r=0.03,
            q=0.0,
            kind="put",
            quote_date=pd.Timestamp("2026-01-05"),
        )
        is None
    )
