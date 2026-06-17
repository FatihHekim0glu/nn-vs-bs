# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-06-17

### Added

- Initial package skeleton (src-layout, import name `nnvsbs`, `py.typed`).
- Core helpers copied from the HRP infra: `_constants`, `_typing`, `_exceptions`
  (`NnVsBsError` base + `ValidationError` / `InsufficientDataError` / `LeakageError`
  / `ConvergenceError` / `ArtifactError`), `_validation`, `_manifest`
  (`RunManifest` with BLAKE2b config-hash), and `_rng` (seeded PCG64 generator +
  substream spawning).
- Typed stub signatures with full contracts for: pricing (`black_scholes`,
  `iv`), data (`synthetic`, `chains`), features (`build` — leakage + quote-date
  group-split guards), models (`mlp` sklearn->ONNX export, `onnx_runtime` serve),
  evaluation (`reprice`, `dm` Diebold-Mariano, `verdict`), plus `train`, `serve`,
  `plots`, and the Typer `cli`.
- Curated import-pure top-level `__init__.py` (no torch / onnx / skl2onnx /
  onnxruntime / scikit-learn at module load).
- Seeded test fixtures (`bs_grid`, `synthetic_chain`, `near_atm`) and partitioned
  `tests/` (unit / parity / property / regression / integration).
- CI (`ruff` + strict `mypy` + `pytest --cov=nnvsbs --cov-fail-under=85` on
  3.11/3.12/3.13) and the `no-ai-attribution` commit guard.

[Unreleased]: https://github.com/FatihHekim0glu/nn-vs-bs/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/FatihHekim0glu/nn-vs-bs/releases/tag/v0.1.0
