"""Unit tests for the Plotly figure builders (:mod:`nnvsbs.plots`).

The builders return plain ``{"data": [...], "layout": {...}}`` mappings built from
native Python types - no Plotly object ever crosses the boundary - so these tests
assert the JSON shape, finiteness, JSON-serializability, the smile ordering, and
the grouped-bar layout, plus the :class:`ValidationError` guards. Importing the
module pulls in no Plotly (verified in the import-purity suite).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from nnvsbs._exceptions import ValidationError
from nnvsbs.plots import error_by_moneyness_figure, smile_figure


def _assert_figure_dict(fig: object) -> None:
    """Assert ``fig`` is a valid ``{data, layout}`` figure with finite, JSON-safe data."""
    assert isinstance(fig, dict)
    assert set(fig) == {"data", "layout"}
    assert isinstance(fig["data"], list) and len(fig["data"]) >= 1
    assert isinstance(fig["layout"], dict)
    # Every y/x array on every trace must be finite and contain plain numbers.
    for trace in fig["data"]:
        for axis in ("x", "y"):
            for v in trace.get(axis, []):
                if isinstance(v, int | float):
                    assert np.isfinite(v)
    # The whole thing must serialize as JSON (no numpy/pandas scalars leaking).
    json.dumps(fig)


@pytest.mark.unit
def test_smile_figure_shape_and_traces() -> None:
    """``smile_figure`` returns a valid figure with BS, NN, and market traces."""
    moneyness = np.array([1.10, 0.90, 1.00], dtype="float64")
    bs = np.array([2.0, 8.0, 5.0], dtype="float64")
    nn = np.array([2.1, 7.9, 5.0], dtype="float64")
    market = np.array([2.2, 8.1, 5.1], dtype="float64")

    fig = smile_figure(moneyness, bs, nn, market_values=market, y_label="price")
    _assert_figure_dict(fig)

    names = [t["name"] for t in fig["data"]]
    assert names == ["Black-Scholes", "Neural net", "Market"]
    assert "price" in fig["layout"]["yaxis"]["title"]["text"]


@pytest.mark.unit
def test_smile_figure_is_sorted_by_moneyness() -> None:
    """The smile lines are sorted left-to-right by moneyness (so they read as a smile)."""
    moneyness = np.array([1.10, 0.90, 1.00], dtype="float64")
    bs = np.array([2.0, 8.0, 5.0], dtype="float64")
    nn = np.array([2.1, 7.9, 5.0], dtype="float64")

    fig = smile_figure(moneyness, bs, nn)
    bs_trace = fig["data"][0]
    assert bs_trace["x"] == [0.90, 1.00, 1.10]
    # y values follow the sort permutation, not the input order.
    assert bs_trace["y"] == [8.0, 5.0, 2.0]


@pytest.mark.unit
def test_smile_figure_without_market_has_two_traces() -> None:
    """Omitting ``market_values`` yields exactly the BS and NN traces."""
    moneyness = np.array([0.95, 1.05], dtype="float64")
    fig = smile_figure(
        moneyness,
        np.array([4.0, 1.0], dtype="float64"),
        np.array([4.1, 1.1], dtype="float64"),
        y_label="implied_vol",
    )
    _assert_figure_dict(fig)
    assert [t["name"] for t in fig["data"]] == ["Black-Scholes", "Neural net"]
    assert fig["layout"]["yaxis"]["title"]["text"] == "implied_vol"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("bs", "nn", "mkt"),
    [
        (np.array([1.0, 2.0]), np.array([1.0]), None),  # nn mismatch
        (np.array([1.0]), np.array([1.0, 2.0]), None),  # bs mismatch
        (np.array([1.0, 2.0]), np.array([1.0, 2.0]), np.array([1.0])),  # market mismatch
    ],
)
def test_smile_figure_rejects_misaligned_inputs(
    bs: np.ndarray, nn: np.ndarray, mkt: np.ndarray | None
) -> None:
    """Mismatched series lengths raise :class:`ValidationError`."""
    moneyness = np.array([0.9, 1.1], dtype="float64")
    with pytest.raises(ValidationError):
        smile_figure(moneyness, bs, nn, market_values=mkt)


@pytest.mark.unit
def test_smile_figure_rejects_non_finite_and_empty() -> None:
    """Non-finite or empty inputs raise :class:`ValidationError`."""
    with pytest.raises(ValidationError):
        smile_figure(
            np.array([0.9, np.nan]),
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0]),
        )
    with pytest.raises(ValidationError):
        smile_figure(
            np.array([], dtype="float64"),
            np.array([], dtype="float64"),
            np.array([], dtype="float64"),
        )


def _error_bins(rmse: list[float], mae: list[float]) -> pd.DataFrame:
    mids = [0.90, 0.95, 1.00, 1.05, 1.10]
    return pd.DataFrame(
        {
            "moneyness_mid": mids[: len(rmse)],
            "rmse": rmse,
            "mae": mae,
            "n": [10] * len(rmse),
        }
    )


@pytest.mark.unit
def test_error_by_moneyness_figure_grouped_bars() -> None:
    """``error_by_moneyness_figure`` builds grouped BS-vs-NN bars over the bins."""
    bs_bins = _error_bins([0.5, 0.3, 0.1, 0.3, 0.5], [0.4, 0.2, 0.08, 0.2, 0.4])
    nn_bins = _error_bins([0.2, 0.15, 0.1, 0.14, 0.18], [0.15, 0.1, 0.08, 0.1, 0.14])

    fig = error_by_moneyness_figure(bs_bins, nn_bins, metric="rmse")
    _assert_figure_dict(fig)

    assert fig["layout"]["barmode"] == "group"
    assert [t["name"] for t in fig["data"]] == ["Black-Scholes", "Neural net"]
    # One bar category per moneyness bin, aligned across the two pricers.
    assert fig["data"][0]["x"] == fig["data"][1]["x"]
    assert len(fig["data"][0]["x"]) == bs_bins.shape[0]
    assert fig["data"][0]["y"] == [0.5, 0.3, 0.1, 0.3, 0.5]


@pytest.mark.unit
def test_error_by_moneyness_figure_mae_metric() -> None:
    """The ``mae`` metric selects the MAE column and labels the axis."""
    bs_bins = _error_bins([0.5, 0.1], [0.4, 0.08])
    nn_bins = _error_bins([0.2, 0.1], [0.15, 0.08])
    fig = error_by_moneyness_figure(bs_bins, nn_bins, metric="mae")
    _assert_figure_dict(fig)
    assert fig["data"][0]["y"] == [0.4, 0.08]
    assert "mae" in fig["layout"]["yaxis"]["title"]["text"]


@pytest.mark.unit
def test_error_by_moneyness_figure_rejects_unknown_metric() -> None:
    """An unknown ``metric`` raises :class:`ValidationError`."""
    bs_bins = _error_bins([0.5, 0.1], [0.4, 0.08])
    nn_bins = _error_bins([0.2, 0.1], [0.15, 0.08])
    with pytest.raises(ValidationError):
        error_by_moneyness_figure(bs_bins, nn_bins, metric="sharpe")


@pytest.mark.unit
def test_error_by_moneyness_figure_rejects_misaligned_and_empty() -> None:
    """Misaligned bin counts, empty tables, or missing columns raise ValidationError."""
    bs_bins = _error_bins([0.5, 0.1, 0.3], [0.4, 0.08, 0.2])
    nn_bins = _error_bins([0.2, 0.1], [0.15, 0.08])
    with pytest.raises(ValidationError):
        error_by_moneyness_figure(bs_bins, nn_bins, metric="rmse")

    empty = pd.DataFrame({"moneyness_mid": [], "rmse": [], "mae": [], "n": []})
    with pytest.raises(ValidationError):
        error_by_moneyness_figure(empty, empty, metric="rmse")

    missing_col = pd.DataFrame({"moneyness_mid": [0.9, 1.0], "mae": [0.1, 0.2]})
    with pytest.raises(ValidationError):
        error_by_moneyness_figure(missing_col, missing_col, metric="rmse")
