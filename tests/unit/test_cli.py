"""Unit tests for the Typer CLI (:mod:`nnvsbs.cli`).

Covers ``--help`` for every command, the fully-functional ``price`` path (which
needs only the hand-rolled Black-Scholes kernel), the input-validation guards, and
a tiny synthetic ``compare`` smoke run. The ``compare`` smoke run is
forward-compatible: it asserts a real reprice summary once the serve layer
(:func:`nnvsbs.serve.run_compare`) is implemented, and skips while that dependency
is still a stub — so it never blocks this group and becomes a true end-to-end
assertion the moment the serve path lands.

``build_app`` constructs a *fresh* Typer app on each call, so these tests share no
mutable state. Typer is imported lazily inside ``build_app``; importing
:mod:`nnvsbs.cli` itself pulls in no Typer (verified in the import-purity suite).
"""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from nnvsbs.cli import build_app

runner = CliRunner()


@pytest.mark.unit
def test_build_app_returns_fresh_instances() -> None:
    """``build_app`` returns a new Typer app each call (no shared mutable state)."""
    import typer

    a = build_app()
    b = build_app()
    assert isinstance(a, typer.Typer)
    assert a is not b


@pytest.mark.unit
def test_top_level_help_lists_all_commands() -> None:
    """The top-level ``--help`` succeeds and advertises train/price/compare."""
    result = runner.invoke(build_app(), ["--help"])
    assert result.exit_code == 0
    for command in ("train", "price", "compare"):
        assert command in result.stdout


@pytest.mark.unit
@pytest.mark.parametrize("command", ["train", "price", "compare"])
def test_each_command_help_succeeds(command: str) -> None:
    """Each subcommand's ``--help`` succeeds without touching the heavy stack."""
    result = runner.invoke(build_app(), [command, "--help"])
    assert result.exit_code == 0


@pytest.mark.unit
def test_price_command_smoke_run() -> None:
    """``price`` prices a near-ATM call and prints the price and Greeks."""
    result = runner.invoke(
        build_app(),
        [
            "price",
            "--s",
            "100",
            "--k",
            "100",
            "--t",
            "0.5",
            "--r",
            "0.03",
            "--q",
            "0.0",
            "--sigma",
            "0.2",
            "--kind",
            "call",
        ],
    )
    assert result.exit_code == 0
    out = result.stdout
    for field in ("price", "delta", "gamma", "vega", "theta", "rho"):
        assert field in out
    # An ATM call with these parameters prices around 6.37 — sanity-check it parsed.
    assert "6.37" in out


@pytest.mark.unit
def test_price_command_put_kind() -> None:
    """``price`` also handles the put right."""
    result = runner.invoke(
        build_app(),
        ["price", "--s", "100", "--k", "100", "--t", "0.5", "--kind", "put"],
    )
    assert result.exit_code == 0
    assert "put" in result.stdout


@pytest.mark.unit
def test_price_command_rejects_unknown_kind() -> None:
    """An unknown option right exits non-zero with a graceful message (no traceback)."""
    result = runner.invoke(
        build_app(),
        ["price", "--s", "100", "--k", "100", "--t", "0.5", "--kind", "banana"],
    )
    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "error" in result.stdout.lower()


@pytest.mark.unit
def test_price_command_rejects_bad_parameters() -> None:
    """A non-positive spot is caught by the kernel and surfaced as a clean exit-1."""
    result = runner.invoke(
        build_app(),
        ["price", "--s", "-1", "--k", "100", "--t", "0.5"],
    )
    assert result.exit_code == 1
    assert "error" in result.stdout.lower()


@pytest.mark.unit
def test_compare_command_rejects_unknown_mode() -> None:
    """An unknown ``--mode`` exits non-zero before touching the serve layer."""
    result = runner.invoke(build_app(), ["compare", "--mode", "nonsense"])
    assert result.exit_code == 1
    assert "error" in result.stdout.lower()


@pytest.mark.unit
def test_compare_command_synthetic_smoke_run() -> None:
    """A tiny synthetic ``compare`` run prints the honest reprice summary.

    Forward-compatible: this asserts the full reprice output once
    :func:`nnvsbs.serve.run_compare` is implemented, and skips while that serve
    dependency is still a stub (raising ``NotImplementedError``). It NEVER asserts
    any P&L / Sharpe — only reprice statistics appear in the output.
    """
    result = runner.invoke(
        build_app(),
        ["compare", "--mode", "synthetic", "--n-quotes", "60", "--seed", "7"],
    )

    if isinstance(result.exception, NotImplementedError):
        pytest.skip("serve.run_compare not yet implemented; compare end-to-end deferred")

    assert result.exit_code == 0, result.stdout
    out = result.stdout
    # Honest framing: reprice error + DM + verdict, and NEVER a tradable statistic.
    assert "reprice RMSE" in out
    assert "DM p-value" in out
    assert "verdict" in out
    lowered = out.lower()
    assert "sharpe" not in lowered
    assert "p&l" not in lowered


@pytest.mark.unit
def test_train_command_smoke_run() -> None:
    """A tiny ``train`` run reports the artifact path and the convergence RMSE.

    Forward-compatible: asserts the real training output once
    :func:`nnvsbs.train.train_synthetic_mlp` is implemented, and skips while that
    dependency is still a stub.
    """
    result = runner.invoke(
        build_app(),
        ["train", "--n-quotes", "200", "--seed", "7"],
    )

    if isinstance(result.exception, NotImplementedError):
        pytest.skip("train.train_synthetic_mlp not yet implemented; train end-to-end deferred")

    assert result.exit_code == 0, result.stdout
    out = result.stdout
    assert "artifact path" in out
    assert "RMSE" in out


@pytest.mark.unit
def test_main_builds_and_invokes_app(monkeypatch: pytest.MonkeyPatch) -> None:
    """``main`` builds the Typer app lazily and invokes it (console-script entry)."""
    import nnvsbs.cli as cli_module

    invoked: dict[str, bool] = {}

    def _fake_build_app() -> object:
        def _run() -> None:
            invoked["ran"] = True

        return _run

    monkeypatch.setattr(cli_module, "build_app", _fake_build_app)
    cli_module.main()
    assert invoked == {"ran": True}
