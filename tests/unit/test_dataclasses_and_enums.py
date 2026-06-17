"""Unit tests for the implemented frozen dataclasses and the verdict enum.

These exercise the parts of the package that are already concrete in the scaffold
(the JSON-safe ``to_dict`` serializers and the ``RepriceVerdict`` enum values), so
the suite has real green tests before the compute kernels are filled in. The
behavioural tests (pricing, features, models, evaluation) live in the other
partitions and are added as their stubs are implemented.
"""

from __future__ import annotations

import pytest

from nnvsbs.evaluation.dm import DieboldMarianoResult
from nnvsbs.evaluation.reprice import RepriceErrors
from nnvsbs.evaluation.verdict import RepriceVerdict, RepriceVerdictResult
from nnvsbs.models.mlp import MLPConfig
from nnvsbs.pricing.black_scholes import BlackScholesGreeks
from nnvsbs.serve import CompareSummary


@pytest.mark.unit
def test_reprice_errors_to_dict_is_json_safe() -> None:
    """``RepriceErrors.to_dict`` returns plain JSON-safe scalars."""
    out = RepriceErrors(rmse=0.01, mae=0.008, n_quotes=500, label="nn").to_dict()
    assert out == {"rmse": 0.01, "mae": 0.008, "n_quotes": 500, "label": "nn"}
    assert isinstance(out["rmse"], float)
    assert isinstance(out["n_quotes"], int)


@pytest.mark.unit
def test_diebold_mariano_result_to_dict() -> None:
    """``DieboldMarianoResult.to_dict`` round-trips its fields as plain types."""
    out = DieboldMarianoResult(dm_stat=0.4, p_value=0.7, n_quotes=320, hac_lag=3).to_dict()
    assert out["loss"] == "squared"
    assert out["n_quotes"] == 320
    assert isinstance(out["p_value"], float)
    assert out["hac_lag"] == 3
    assert isinstance(out["hac_lag"], int)


@pytest.mark.unit
def test_mlp_config_to_dict_lists_hidden_layers() -> None:
    """``MLPConfig.to_dict`` serializes the hidden-layer tuple as a JSON-safe list."""
    out = MLPConfig().to_dict()
    # The serialization contract: the tuple becomes a plain list of ints (JSON-safe).
    assert isinstance(out["hidden_layer_sizes"], list)
    assert out["hidden_layer_sizes"] == [128, 64, 32]
    assert all(isinstance(width, int) for width in out["hidden_layer_sizes"])
    assert out["target"] == "price"
    assert out["seed"] == 7
    # An explicit override round-trips as a list too.
    custom = MLPConfig(hidden_layer_sizes=(8, 4)).to_dict()
    assert custom["hidden_layer_sizes"] == [8, 4]


@pytest.mark.unit
def test_black_scholes_greeks_to_dict() -> None:
    """``BlackScholesGreeks.to_dict`` emits floats for every Greek."""
    greeks = BlackScholesGreeks(
        price=5.0, delta=0.5, gamma=0.02, vega=0.2, theta=-0.01, rho=0.1, kind="call"
    )
    out = greeks.to_dict()
    assert out["kind"] == "call"
    assert all(isinstance(out[k], float) for k in ("price", "delta", "gamma", "vega"))


@pytest.mark.unit
def test_reprice_verdict_values_are_not_tradable_claims() -> None:
    """The verdict enum carries reprice-only values — never a 'beats' P&L claim."""
    values = {v.value for v in RepriceVerdict}
    assert values == {
        "nn_recovers_bs",
        "nn_prices_smile_better",
        "bs_at_least_as_good",
        "nn_failed_to_recover",
    }
    # Honest framing: no value implies a tradable edge / Sharpe.
    assert not any("sharpe" in v or "pnl" in v or "beats_market" in v for v in values)


@pytest.mark.unit
def test_compare_summary_has_no_sharpe_or_pnl_field() -> None:
    """The serve summary exposes reprice stats only — no Sharpe / P&L / DSR field."""
    out = CompareSummary(
        bs_rmse=0.01,
        nn_rmse=0.011,
        mae_bs=0.008,
        mae_nn=0.009,
        dm_stat=0.3,
        dm_pvalue=0.76,
        nn_recovers_bs=True,
        verdict="nn_recovers_bs",
        n_quotes=500,
        data_source="synthetic",
    ).to_dict()
    for forbidden in ("sharpe", "dsr", "pnl", "pln", "return", "equity"):
        assert not any(forbidden in key for key in out), f"forbidden key matching {forbidden}"


@pytest.mark.unit
def test_reprice_verdict_result_to_dict() -> None:
    """``RepriceVerdictResult.to_dict`` serializes the enum to its string value."""
    res = RepriceVerdictResult(
        verdict=RepriceVerdict.NN_RECOVERS_BS,
        nn_recovers_bs=True,
        rationale="recovered within sanity band; DM not significant",
    )
    out = res.to_dict()
    assert out["verdict"] == "nn_recovers_bs"
    assert out["nn_recovers_bs"] is True
