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
serving. It is a **positive allowlist**, not a name-only blocklist: it raises a
`LeakageError` if the feature matrix contains *any* column that is not one of the
permitted `ALLOWED_FEATURE_COLUMNS` (equal to `FEATURE_COLUMNS`), and also if any
allowed column is missing. A blocklist of forbidden names is theatre — an implied-vol
column relabeled `realized_vol` (or any arbitrary extra column) would sail straight
through it — so the guard enforces the *exact* permitted set instead, and a leak
cannot slip in by renaming. (`KNOWN_LEAKY_COLUMNS` is retained only to produce a
clearer diagnostic when a classic `iv`/`price`/`sigma` name is the offender.) Implied
vol may be computed and plotted — it is an **analysis output** (the smile figure and
the constant-vol Black-Scholes reference) — but it is structurally excluded from the
model inputs.

The distinction matters: the `realized_vol` feature is a single scalar computed by
`realized_vol_for_chain` from the *underlying's own return history* — on real chains
the underlying's historical price returns; on synthetic chains a seeded
geometric-Brownian-motion path at the chain's constant volatility level. It is never
the per-contract chain `sigma` (the option implied vol / smile, which inverts the
target price), so it carries genuine information about the underlying without being a
function of the option's target.

## Consequences

- **Positive.** The comparison is non-circular by construction. Any reprice
  improvement the NN shows on real chains reflects the *smile shape it learned from
  non-leaking inputs*, not the label leaking back in.
- **Positive.** The guard is a single code path exercised on both the train and the
  serve sides, and is property-tested: a feature frame containing an `iv`/`price`
  column — OR an implied-vol column renamed to a plausible-but-non-allowlisted name,
  OR any arbitrary extra column — must raise.
- **Cost.** The model is denied the most directly predictive variable. That is the
  whole point — the result would be meaningless otherwise.
- **Risk addressed.** "Target-in-features leakage via implied vol" is removed by
  construction and enforced by `assert_no_leakage`.
