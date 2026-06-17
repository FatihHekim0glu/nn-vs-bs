# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-18

Initial release: a from-scratch Black-Scholes pricer benchmarked honestly against a
small neural net, on reprice error only.

### Added

- **Foundation.** Import-pure typed src-layout package (`nnvsbs`, `py.typed`) with
  core helpers copied from the HRP infra: `_constants`, `_typing`, `_exceptions`
  (`NnVsBsError` base + `ValidationError` / `InsufficientDataError` / `LeakageError`
  / `ConvergenceError` / `ArtifactError`), `_validation`, `_manifest`
  (`RunManifest` with BLAKE2b config-hash), and `_rng` (seeded PCG64 generator +
  substream spawning). Curated top-level `__init__.py` imports no torch / onnx /
  skl2onnx / onnxruntime / scikit-learn at module load.
- **Pricing.** Hand-rolled European Black-Scholes-Merton price plus the five Greeks
  (delta, gamma, vega, theta, rho) and a Newton/Brent implied-vol solver
  (`pricing.black_scholes`, `pricing.iv`), validated to `1e-8` against `py_vollib`;
  put-call parity holds to `1e-10`.
- **Data.** Seeded synthetic Black-Scholes chain generator (`data.synthetic`, labels
  are BS prices) and a lazy yfinance live-chain loader with a point-in-time
  underlying hook (`data.chains`).
- **Features & leakage guards.** Non-circular feature matrix — moneyness, `T`, `r`,
  `q`, realized vol — with `assert_no_leakage` (implied vol / price never enter,
  ADR-0001) and `quote_date_group_split` (test fold strictly future of train,
  ADR-0002) (`features.build`).
- **Model.** Small sklearn `MLPRegressor` in a fit-on-train-only `StandardScaler`
  Pipeline (`models.mlp`), exported to ONNX via `skl2onnx` (no torch, ADR-0003) and
  served by `onnxruntime` (`models.onnx_runtime`); ONNX forward matches the sklearn
  Pipeline to `1e-5`. Committed artifact `artifacts/nn_vs_bs_mlp.onnx`.
- **Evaluation.** Per-quote reprice RMSE/MAE overall and by moneyness
  (`evaluation.reprice`), the Diebold-Mariano (1995) test on the paired error series
  (`evaluation.dm`), and a pure-function honest verdict deriver — "NN recovers BS"
  on synthetic data, never "NN beats BS" (`evaluation.verdict`, ADR-0004); reprice
  error only, no Sharpe/P&L/DSR anywhere (ADR-0005).
- **Entrypoints.** Offline `train.train_synthetic_mlp` (synthetic → MLP → ONNX +
  `RunManifest`), the `serve.run_compare` backend entrypoint, lazy Plotly figures
  (`plots`), and a Typer CLI (`nn-vs-bs train | price | compare`).
- **Tests & CI.** Seeded fixtures (`bs_grid`, `synthetic_chain`, `near_atm`) and a
  partitioned suite (unit / parity / property / regression / integration) — 214
  tests, 91% coverage. CI runs `ruff` + strict `mypy` + `pytest --cov-fail-under=85`
  on 3.11/3.12/3.13, plus the `no-ai-attribution` commit guard.
- **Docs.** README with honest framing + actual synthetic metrics + Validation table
  + Reproduce block + Limitations + references; `docs/DESIGN.md` and ADRs 0001-0005;
  `CITATION.cff`.

[Unreleased]: https://github.com/FatihHekim0glu/nn-vs-bs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FatihHekim0glu/nn-vs-bs/releases/tag/v0.1.0
