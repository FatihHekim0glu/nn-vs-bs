"""Plotly figure builders (no Plotly dependency; the ``viz`` extra is for render).

Each builder returns a plain ``dict`` shaped ``{"data": [...], "layout": {...}}`` —
the same Plotly-schema JSON the FastAPI layer serializes and the Next.js
``PlotlyChart`` component renders — built directly from native Python types, so no
Plotly object ever crosses the API boundary and the builders do not import Plotly
at all. Plotly/kaleido (the OPTIONAL ``viz`` extra) are only needed downstream to
*render* these dicts to an image; importing this module has no side effects.

The two figures back the honest story:

- :func:`smile_figure` — IV (or price) vs moneyness for Black-Scholes, the NN, and
  (on real chains) the market — the picture of the volatility smile and whether the
  NN tracks it.
- :func:`error_by_moneyness_figure` — reprice error sliced by moneyness for BS vs
  the NN — where constant-vol BS's smile mispricing shows up as a non-flat error.

Importing this module has no side effects.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nnvsbs._typing import FloatArray

# quantcore-candidate: mirrors lstm-forecast / hrp plots.py ({data, layout} shape).

#: A Plotly figure serialized as a plain mapping with ``data`` and ``layout`` keys.
FigureDict = dict[str, Any]


def _jsonify(value: Any) -> Any:
    """Recursively convert numpy/pandas scalars and arrays to native Python types."""
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonify(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, pd.Timestamp | pd.Period):
        return value.isoformat() if hasattr(value, "isoformat") else str(value)
    return value


def _coerce_1d(value: Any, *, name: str) -> FloatArray:
    """Coerce ``value`` to a finite, non-empty 1-D float64 array.

    Raises :class:`nnvsbs._exceptions.ValidationError` (not a bare ``ValueError``)
    so the FastAPI layer can map a malformed figure request to a 422, consistent
    with the rest of the library's boundary discipline.

    Raises
    ------
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def smile_figure(
    moneyness: FloatArray,
    bs_values: FloatArray,
    nn_values: FloatArray,
    *,
    market_values: FloatArray | None = None,
    y_label: str = "price",
) -> FigureDict:
    """Build the smile figure: BS vs NN (vs market) across moneyness.

    Plots ``bs_values`` and ``nn_values`` (and, on real chains, ``market_values``)
    against moneyness ``K/S``, sorted by moneyness so the lines read as a smile.
    ``y_label`` selects whether the y-axis is price or implied vol.

    Parameters
    ----------
    moneyness:
        Per-contract ``K/S``.
    bs_values, nn_values:
        Black-Scholes and neural-net values (price or IV) aligned with ``moneyness``.
    market_values:
        Optional observed market values (real chains only).
    y_label:
        The y-axis quantity label (``"price"`` or ``"implied_vol"``).

    Returns
    -------
    FigureDict
        A ``{"data": [...], "layout": {...}}`` mapping.

    Raises
    ------
    ValidationError
        If the inputs are empty, mismatched, or non-finite.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def error_by_moneyness_figure(
    bins: pd.DataFrame,
    nn_bins: pd.DataFrame,
    *,
    metric: str = "rmse",
) -> FigureDict:
    """Build the reprice-error-by-moneyness bar chart (BS vs NN).

    Takes the per-moneyness-bin error tables from
    :func:`nnvsbs.evaluation.reprice.reprice_errors_by_moneyness` for BS and the NN
    and draws grouped bars of the chosen ``metric`` per bin — the visual of where
    constant-vol BS's smile mispricing lives.

    Parameters
    ----------
    bins:
        The Black-Scholes per-bin error table (``[moneyness_mid, rmse, mae, n]``).
    nn_bins:
        The neural-net per-bin error table, bin-aligned with ``bins``.
    metric:
        Which error column to plot (``"rmse"`` default, or ``"mae"``).

    Returns
    -------
    FigureDict
        A ``{"data": [...], "layout": {...}}`` mapping.

    Raises
    ------
    ValidationError
        If the tables are empty, misaligned, or ``metric`` is unknown.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
