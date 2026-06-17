"""Diebold-Mariano test on the paired NN-vs-BS reprice-error series.

Tests whether the difference in reprice accuracy between the neural net and
Black-Scholes is statistically significant, using the Diebold-Mariano (1995)
statistic on the paired per-quote loss differential ``d_i = L(e^BS_i) - L(e^NN_i)``
(squared-error loss by default). A small two-sided p-value means the two pricers
have genuinely different reprice accuracy; a large p-value means they are
statistically indistinguishable.

HONEST FRAMING: on synthetic Black-Scholes data we EXPECT no significant difference
(the NN is recovering the same surface BS generated) — a non-significant DM is the
convergence check, not a failure. The DM test compares REPRICE ERROR only; it is
never a test of any tradable edge (none exists).

``scipy`` (the ``[data]`` extra) is imported lazily inside the function. Importing
this module has no side effects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

from nnvsbs._typing import FloatArray

#: The loss applied to each pricer's reprice error before differencing.
DMLoss = Literal["squared", "absolute"]


@dataclass(frozen=True, slots=True)
class DieboldMarianoResult:
    """The Diebold-Mariano statistic and its two-sided p-value.

    Attributes
    ----------
    dm_stat:
        The Diebold-Mariano test statistic (positive => NN has lower loss, i.e.
        the NN reprices better; the sign convention is ``BS_loss - NN_loss``).
    p_value:
        The two-sided p-value (Student-``t`` reference with ``n - 1`` df).
    n_quotes:
        The number of paired observations.
    loss:
        The loss function applied to the reprice errors before differencing.
    """

    dm_stat: float
    p_value: float
    n_quotes: int
    loss: DMLoss = "squared"

    def to_dict(self) -> dict[str, Any]:
        """Return a plain, JSON-serializable ``dict`` of the result."""
        d = asdict(self)
        d["dm_stat"] = float(self.dm_stat)
        d["p_value"] = float(self.p_value)
        d["n_quotes"] = int(self.n_quotes)
        d["loss"] = str(self.loss)
        return d


def diebold_mariano(
    error_bs: FloatArray,
    error_nn: FloatArray,
    *,
    loss: DMLoss = "squared",
) -> DieboldMarianoResult:
    """Diebold-Mariano test on paired BS-vs-NN reprice errors.

    Forms the per-quote loss differential ``d_i = L(error_bs_i) - L(error_nn_i)``
    under the chosen ``loss``, computes the DM statistic
    ``mean(d) / sqrt(Var(d) / n)`` (small-sample ``t`` reference), and returns the
    two-sided p-value. A positive statistic means the NN has the lower loss (it
    reprices better); the test says whether that gap is significant.

    Parameters
    ----------
    error_bs:
        Black-Scholes per-quote reprice errors (target minus BS price).
    error_nn:
        Neural-net per-quote reprice errors, aligned with ``error_bs``.
    loss:
        ``"squared"`` (default) or ``"absolute"`` loss on the errors.

    Returns
    -------
    DieboldMarianoResult
        The DM statistic, two-sided p-value, sample size, and loss.

    Raises
    ------
    ValidationError
        If the inputs are empty, mismatched in length, non-finite, or the loss
        differential has zero variance (the test is undefined).
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
