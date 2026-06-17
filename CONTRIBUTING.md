# Contributing

Thanks for your interest in `nn-vs-bs`. This project uses
[uv](https://docs.astral.sh/uv/) for environment and dependency management.

## Dev setup

```bash
# 1. Install uv (https://docs.astral.sh/uv/getting-started/installation/)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Create the env and install the project with the test/lint/type extras.
uv venv
uv pip install -e '.[data,serve,nn,viz,dev]'
```

`uv venv` creates `.venv/`; `uv pip install -e '.[data,serve,nn,viz,dev]'` installs
the editable package plus the data, serve (onnxruntime), nn (skl2onnx/onnx export),
viz, and dev extras. **No torch is ever installed** — the neural net is a small
`scikit-learn` MLP exported to ONNX via `skl2onnx` and served by `onnxruntime`.

## Quality gates

These are exactly what CI runs (see `.github/workflows/ci.yml`). Run them locally
before opening a pull request:

```bash
uv run ruff check src                                              # lint
uv run mypy src                                                    # types (strict)
uv run pytest -q --cov=nnvsbs --cov-report=term --cov-fail-under=85  # tests + coverage
```

- **Lint** (`ruff`) must pass.
- **Types** (`mypy --strict`) is run on every PR. It is currently non-blocking in
  CI while residual strict-mode issues are burned down, but new code should not
  add type errors.
- **Tests** (`pytest`) must pass with **coverage ≥ 85%** (the gate also lives in
  `[tool.coverage.report] fail_under` in `pyproject.toml`).

CI runs the full matrix on Python 3.11, 3.12, and 3.13.

## Honesty bar (read before adding any metric)

This project reports **reprice error only** (RMSE / MAE) and a **Diebold-Mariano**
test. There is **no strategy**, so there must be **no Sharpe / DSR / P&L** anywhere
— such a statistic would be fabricated. On synthetic Black-Scholes data the NN can
only **recover** the BS surface (a convergence check, not an edge); do not add code,
copy, or tests that frame the synthetic result as "the NN beats Black-Scholes".

## Leakage discipline

- Implied volatility is a Black-Scholes inversion of the target price — it is
  **never** a NN feature when the label is price (see `nnvsbs.features.build`).
- Real chains are split by **quote date** with an embargo (a group split), never
  randomly. The `StandardScaler` is fit on the **train fold only**.

## Commit hygiene

- Use clear, present-tense commit messages.
- **Do not** add AI-attribution trailers — no `Co-Authored-By: Claude`,
  no "Generated with Claude", no robot-emoji attribution lines. The
  `.github/workflows/no-ai-attribution.yml` guard fails any PR that contains them.

## Pull requests

- Branch off `main`; keep PRs focused.
- Make sure the three quality gates above are green locally.
- Update `CHANGELOG.md` (under `[Unreleased]`) when behaviour changes.
