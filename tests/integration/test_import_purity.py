"""Import-purity guard: ``import nnvsbs`` pulls in no heavy inference/training engine.

The hard constraint of this project is that the top-level package has ZERO
import-time side effects and imports NO torch / onnxruntime / onnx / skl2onnx /
scikit-learn / tensorflow at module load — those live behind lazy imports inside
the training and serve functions. These tests run with only the base (numpy)
dependency required and verify the public API is importable and the heavy engines
stay out of ``sys.modules``.
"""

from __future__ import annotations

import sys

import pytest


@pytest.mark.integration
def test_import_nnvsbs_succeeds() -> None:
    """``import nnvsbs`` succeeds and exposes the curated public API."""
    import nnvsbs

    assert nnvsbs.__version__ == "0.1.0"
    # A representative slice of the curated public surface.
    for name in (
        "bs_price",
        "implied_volatility",
        "generate_synthetic_chain",
        "build_features",
        "assert_no_leakage",
        "quote_date_group_split",
        "OnnxPricer",
        "diebold_mariano",
        "derive_verdict",
        "run_compare",
        "train_synthetic_mlp",
    ):
        assert name in nnvsbs.__all__, f"{name} missing from public API"
        assert hasattr(nnvsbs, name), f"{name} not importable from nnvsbs"


@pytest.mark.integration
def test_no_heavy_engine_imported_at_module_load() -> None:
    """No training/inference engine is imported merely by importing the package.

    Importing ``nnvsbs`` (and every submodule) must not drag in torch, onnxruntime,
    onnx, skl2onnx, scikit-learn, or tensorflow — they are lazily imported inside
    the train/serve/export functions only.

    This runs in a CLEAN SUBPROCESS so the check is immune to other tests that have
    already imported the heavy engines into this process's ``sys.modules`` (the slow
    train/serve tests do). A fresh interpreter is the only honest way to observe what
    ``import nnvsbs`` alone pulls in.
    """
    import subprocess

    forbidden = ("torch", "onnxruntime", "onnx", "skl2onnx", "sklearn", "tensorflow")
    probe = (
        "import sys; import nnvsbs; "
        f"bad=[m for m in {forbidden!r} if m in sys.modules]; "
        "print(','.join(bad)); "
        "sys.exit(1 if bad else 0)"
    )
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"heavy engine(s) imported at nnvsbs import time: {result.stdout.strip()!r} "
        f"(must be lazy-only).\nstderr: {result.stderr}"
    )


@pytest.mark.integration
def test_all_submodules_import_pure() -> None:
    """Every nnvsbs submodule imports without raising and without side effects."""
    import importlib

    for submodule in (
        "nnvsbs.pricing.black_scholes",
        "nnvsbs.pricing.iv",
        "nnvsbs.data.synthetic",
        "nnvsbs.data.chains",
        "nnvsbs.features.build",
        "nnvsbs.models.mlp",
        "nnvsbs.models.onnx_runtime",
        "nnvsbs.evaluation.reprice",
        "nnvsbs.evaluation.dm",
        "nnvsbs.evaluation.verdict",
        "nnvsbs.train",
        "nnvsbs.serve",
        "nnvsbs.plots",
        "nnvsbs.cli",
    ):
        assert importlib.import_module(submodule) is not None
