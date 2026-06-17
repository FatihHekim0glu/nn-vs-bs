"""Serve entrypoint the FastAPI backend calls (onnxruntime ONLY — NEVER torch).

This is the inference surface the hosted tool router invokes. It runs the whole
honest NN-vs-BS comparison WITHOUT torch / scikit-learn:

- build (or load) the option chain (synthetic BS grid by default, or a real
  yfinance chain when ``mode="real"``),
- build the non-circular feature matrix (IV never enters),
- price every contract two ways — the hand-rolled Black-Scholes kernel and the
  committed ONNX MLP via onnxruntime,
- compute per-quote REPRICE error (RMSE/MAE) overall and by moneyness, run the
  Diebold-Mariano test on the paired errors, derive the honest verdict, and
  assemble the smile and error-by-moneyness Plotly figures.

The served NN price comes from the committed ONNX artifact via onnxruntime
(:mod:`nnvsbs.models.onnx_runtime`); if the artifact is missing/corrupt an
:class:`nnvsbs._exceptions.ArtifactError` is raised (a blocker) rather than
silently degrading. There is NO P&L / Sharpe / DSR anywhere — only reprice error.

Importing this module has no side effects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:  # pragma: no cover - typing only
    from pathlib import Path

    from nnvsbs.plots import FigureDict

#: The comparison mode: a seeded synthetic BS grid, or a real yfinance chain.
CompareMode = Literal["synthetic", "real"]


@dataclass(frozen=True, slots=True)
class CompareSummary:
    """JSON-safe summary of a compare run (the backend response ``summary`` block).

    Mirrors the backend contract's ``summary`` exactly so the router forwards it
    untouched. Every field is a REPRICE statistic — there is deliberately no
    Sharpe / P&L / DSR field (no strategy exists).

    Attributes
    ----------
    bs_rmse, nn_rmse:
        Out-of-sample reprice RMSE of Black-Scholes and the NN against the target.
    mae_bs, mae_nn:
        The corresponding mean absolute reprice errors.
    dm_stat, dm_pvalue:
        The Diebold-Mariano statistic and two-sided p-value on the paired errors.
    nn_recovers_bs:
        Whether the NN recovered the BS surface within the sanity band (the
        synthetic sanity-check boolean the frontend badge renders).
    verdict:
        The derived :class:`nnvsbs.evaluation.verdict.RepriceVerdict` value.
    n_quotes:
        The number of contracts the comparison was computed over.
    data_source:
        Where the chain came from (``"synthetic"`` or ``"yfinance"``).
    """

    bs_rmse: float
    nn_rmse: float
    mae_bs: float
    mae_nn: float
    dm_stat: float
    dm_pvalue: float
    nn_recovers_bs: bool
    verdict: str
    n_quotes: int
    data_source: str
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable ``dict`` of the summary."""
        return {
            "bs_rmse": float(self.bs_rmse),
            "nn_rmse": float(self.nn_rmse),
            "mae_bs": float(self.mae_bs),
            "mae_nn": float(self.mae_nn),
            "dm_stat": float(self.dm_stat),
            "dm_pvalue": float(self.dm_pvalue),
            "nn_recovers_bs": bool(self.nn_recovers_bs),
            "verdict": str(self.verdict),
            "n_quotes": int(self.n_quotes),
            "data_source": str(self.data_source),
            "rationale": str(self.rationale),
        }


@dataclass(frozen=True, slots=True)
class CompareRun:
    """A full compare-run result: the summary plus the two Plotly figures.

    Attributes
    ----------
    summary:
        The JSON-safe :class:`CompareSummary`.
    smile_figure:
        IV/price vs moneyness — BS vs NN vs (real) market (``{data, layout}``).
    error_by_moneyness_figure:
        Reprice error sliced by moneyness — BS vs NN (``{data, layout}``).
    """

    summary: CompareSummary
    smile_figure: FigureDict
    error_by_moneyness_figure: FigureDict
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable ``dict`` of the full run."""
        return {
            "summary": self.summary.to_dict(),
            "smile_figure": dict(self.smile_figure),
            "error_by_moneyness_figure": dict(self.error_by_moneyness_figure),
            "meta": dict(self.meta),
        }


def run_compare(
    *,
    mode: CompareMode = "synthetic",
    ticker: str = "SPY",
    n_quotes: int = 500,
    contract: dict[str, float] | None = None,
    seed: int = 7,
    artifact_path: str | Path | None = None,
) -> CompareRun:
    """Backend entrypoint: compare the ONNX MLP pricer against Black-Scholes.

    Builds/loads the chain, prices every contract with the hand-rolled BS kernel and
    the committed ONNX MLP (via onnxruntime), computes reprice RMSE/MAE overall and
    by moneyness, runs the Diebold-Mariano test on the paired errors, derives the
    honest verdict, and assembles the smile and error-by-moneyness figures. Serves
    via onnxruntime ONLY — torch / scikit-learn are never imported. There is NO
    P&L / Sharpe / DSR anywhere; the only metric is reprice error.

    On synthetic data the NN can at best RECOVER the BS surface (the DM test should
    find no significant difference — the convergence check). On real chains the NN
    may price the smile better out-of-sample; that is a reprice-accuracy statement
    only, never a tradable edge.

    Parameters
    ----------
    mode:
        ``"synthetic"`` (default, a seeded BS grid) or ``"real"`` (a yfinance chain).
    ticker:
        Underlying symbol for ``mode="real"`` (default ``"SPY"``).
    n_quotes:
        Synthetic grid size for ``mode="synthetic"`` (default ``500``).
    contract:
        Optional single explicit contract ``{S, K, T, r, q}`` to price/compare in
        addition to the grid; ``None`` => grid only.
    seed:
        Master RNG seed for the synthetic grid (default ``7``).
    artifact_path:
        Optional override for the served ONNX artifact path.

    Returns
    -------
    CompareRun
        The JSON-safe summary and the two figures.

    Raises
    ------
    ArtifactError
        If the committed ONNX artifact is missing or cannot be loaded — surfaced as
        a blocker so the served NN price is never silently replaced by BS.
    ValidationError
        If the request parameters or the chain are malformed.
    InsufficientDataError
        If the chain is too small to form the quote-date split.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
