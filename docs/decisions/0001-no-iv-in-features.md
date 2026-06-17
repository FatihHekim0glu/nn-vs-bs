# ADR-0001: Implied volatility is never a neural-net feature

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** nn-vs-bs maintainers
- **Related:** [ADR-0004](0004-nn-recovers-bs-not-beats.md) (what "recovery" means),
  [ADR-0005](0005-no-sharpe-reprice-only.md) (reprice error is the only metric)

## Context

The neural net's label is the option **price**. Implied volatility is, by
definition, the volatility that makes the Black-Scholes price equal that same
observed price — a one-to-one, deterministic inversion of the target. Feeding IV to
the model as an input therefore hands it the label in a thin disguise. The net would
post a spectacular reprice RMSE, the comparison would look like a triumph, and the
entire result would be **circular and worthless**: a model that "predicts" a number
it was already told.

This is the single biggest way an "ML beats Black-Scholes" option-pricing demo is
silently rigged. It is subtle because IV *feels* like a natural feature — it is the
quantity quants think in — but its provenance is the target price, so it leaks.

## Decision

The allowed feature columns are fixed and small:
`moneyness = K/S`, time-to-expiry `T`, the risk-free rate `r`, the dividend yield
`q`, and a **realized/historical** volatility estimated from the *underlying's own
return history* (never from option prices). These live in
`features.build.FEATURE_COLUMNS`.

A hard guard, `assert_no_leakage`, runs immediately before fitting and before
serving. It raises a `LeakageError` if any column whose name matches
`FORBIDDEN_FEATURE_COLUMNS` (`iv`, `implied_vol`, `implied_volatility`,
`sigma_implied`, `price`) appears in the feature matrix. Implied vol may be computed
and plotted — it is an **analysis output** (the smile figure) — but it is
structurally excluded from the model inputs.

The distinction matters: the `realized_vol` feature is a function of the underlying's
*past returns*, so it carries genuine information about the underlying without being
a function of the option's target price.

## Consequences

- **Positive.** The comparison is non-circular by construction. Any reprice
  improvement the NN shows on real chains reflects the *smile shape it learned from
  non-leaking inputs*, not the label leaking back in.
- **Positive.** The guard is a single code path exercised on both the train and the
  serve sides, and is property-tested (a synthetic feature frame containing an `iv`
  column must raise).
- **Cost.** The model is denied the most directly predictive variable. That is the
  whole point — the result would be meaningless otherwise.
- **Risk addressed.** "Target-in-features leakage via implied vol" is removed by
  construction and enforced by `assert_no_leakage`.
