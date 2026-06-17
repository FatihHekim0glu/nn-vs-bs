"""Command-line interface (Typer): train / price / compare.

A thin orchestration layer over the compute library. Typer (and scikit-learn /
skl2onnx, on the train path) are imported LAZILY inside :func:`build_app` / the
command bodies, so importing :mod:`nnvsbs.cli` registers no commands and does no
I/O. The module-level entry point :func:`main` builds the app lazily and runs it,
backing the ``nn-vs-bs`` console script.

The three commands map to the honest workflow:

- ``train``   — run the offline synthetic-BS training pipeline and export the ONNX
  artifact (:func:`nnvsbs.train.train_synthetic_mlp`). The only command that may
  touch scikit-learn / skl2onnx, via the lazy ``[data]`` / ``[nn]`` path.
- ``price``   — price a single explicit contract ``{S, K, T, r, q, sigma}`` with the
  hand-rolled Black-Scholes kernel (and its Greeks), WITHOUT any training engine.
- ``compare`` — run the NN-vs-BS reprice comparison (:func:`nnvsbs.serve.run_compare`)
  on a synthetic grid (or a real chain), printing the reprice RMSE/MAE, the
  Diebold-Mariano result, and the honest verdict. NO P&L / Sharpe anywhere.

Importing this module has no side effects.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    import typer


def build_app() -> typer.Typer:
    """Construct and return the Typer application.

    Registers ``train``, ``price``, and ``compare`` on a fresh ``typer.Typer``.
    Typer is imported lazily inside this function so importing :mod:`nnvsbs.cli`
    does not import Typer or register any commands. A fresh instance is returned on
    every call (no shared mutable state).

    Returns
    -------
    typer.Typer
        The configured Typer application.

    Raises
    ------
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError


def main() -> None:
    """Console-script entry point: build the Typer app lazily and run it.

    Backs the ``nn-vs-bs`` script declared in ``pyproject.toml``. Importing this
    module does not call this function, so import stays side-effect-free.

    Raises
    ------
    NotImplementedError
        This is a typed stub.
    """
    raise NotImplementedError
