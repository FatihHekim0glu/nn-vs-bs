"""Per-quote reprice error: NN vs Black-Scholes against the target price.

The ONLY honest metric in this project is REPRICE ERROR — how far each pricer's
output sits from the target price (the Black-Scholes label on synthetic data; the
market mid on real chains) — reported as RMSE and MAE, both overall and sliced by
moneyness and expiry. There is NO strategy here, so there is NO P&L, NO Sharpe, NO
DSR: a Sharpe would be a fabricated statistic for a strategy that does not exist.

On synthetic Black-Scholes data the NN can only RECOVER the BS surface (its reprice
RMSE bottoms out near the BS label, not below it). On real chains the constant-vol
BS systematically misprices the smile, so the per-moneyness slice is where a
non-circular NN can show lower out-of-sample reprice error.

``numpy`` is a hard dependency; ``pandas`` (the ``[data]`` extra) is imported
lazily. Importing this module has no side effects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from nnvsbs._typing import FloatArray

if TYPE_CHECKING:  # pragma: no cover - typing only
    import pandas as pd


@dataclass(frozen=True, slots=True)
class RepriceErrors:
    """Overall reprice-error summary for one pricer against the target price.

    Attributes
    ----------
    rmse:
        Root-mean-square reprice error against the target price.
    mae:
        Mean absolute reprice error against the target price.
    n_quotes:
        The number of contracts the errors were computed over.
    label:
        A short tag for the pricer (``"bs"`` or ``"nn"``).
    """

    rmse: float
    mae: float
    n_quotes: int
    label: str

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable ``dict`` of the summary."""
        d = asdict(self)
        d["rmse"] = float(self.rmse)
        d["mae"] = float(self.mae)
        d["n_quotes"] = int(self.n_quotes)
        d["label"] = str(self.label)
        return d


def reprice_errors(
    target: FloatArray,
    predicted: FloatArray,
    *,
    label: str = "model",
) -> RepriceErrors:
    """Compute overall RMSE/MAE of ``predicted`` against ``target`` prices.

    Parameters
    ----------
    target:
        The target prices (BS label on synthetic data, market mid on real chains).
    predicted:
        A pricer's predicted prices, aligned row-for-row with ``target``.
    label:
        A short tag identifying the pricer (default ``"model"``).

    Returns
    -------
    RepriceErrors
        The overall RMSE/MAE summary.

    Raises
    ------
    ValidationError
        If the inputs are empty, mismatched in length, or non-finite.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def reprice_errors_by_moneyness(
    target: FloatArray,
    predicted: FloatArray,
    moneyness: FloatArray,
    *,
    n_bins: int = 7,
    label: str = "model",
) -> pd.DataFrame:
    """Slice reprice RMSE/MAE by moneyness bin (where the smile shows up).

    Bins contracts by ``K/S`` and reports per-bin RMSE/MAE and count. This is the
    diagnostic that exposes constant-vol BS's smile mispricing: the error is not
    flat across moneyness for BS, whereas a non-circular NN can flatten it on real
    data.

    Parameters
    ----------
    target:
        The target prices.
    predicted:
        A pricer's predicted prices, aligned with ``target``.
    moneyness:
        Per-contract ``K/S``, aligned with ``target``.
    n_bins:
        Number of moneyness bins (default ``7``).
    label:
        A short tag identifying the pricer (default ``"model"``).

    Returns
    -------
    pandas.DataFrame
        One row per moneyness bin with columns ``[moneyness_mid, rmse, mae, n]``.

    Raises
    ------
    ValidationError
        If the inputs are empty, mismatched, or non-finite, or ``n_bins < 1``.
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
