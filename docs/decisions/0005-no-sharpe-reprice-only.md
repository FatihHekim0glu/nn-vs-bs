# ADR-0005: Reprice error only — no Sharpe, no P&L, no DSR, anywhere

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** nn-vs-bs maintainers
- **Related:** [ADR-0004](0004-nn-recovers-bs-not-beats.md) (recovery, not edge)

## Context

It is tempting, in any quant project, to translate a modeling result into a
performance number: a Sharpe ratio, a cumulative P&L curve, a Deflated Sharpe Ratio.
Those numbers are persuasive and they are what readers expect from "a finance ML
project."

But `nn-vs-bs` **has no strategy**. It does not take positions, does not choose which
options to buy or sell, does not size or hedge anything, and assumes no execution,
borrow, or margin. It only measures how accurately two pricers *reproduce* observed
option prices. A reprice-accuracy improvement is **not** a trading edge: knowing a
contract is "mispriced" by a constant-vol model says nothing about whether you can
capture that gap after spreads, hedging error, and transaction costs.

Any Sharpe, P&L, or DSR computed here would therefore be a **fabricated statistic** —
a number with the form of a performance metric but no underlying strategy to back it.
Publishing one would be exactly the kind of over-claim this project is built to
avoid.

## Decision

The comparison reports **reprice error only**:

- Out-of-sample reprice **RMSE** and **MAE** for each pricer, overall and sliced by
  moneyness.
- The **Diebold-Mariano (1995)** test on the paired per-quote reprice-error series.

The response `summary` dataclass (`serve.CompareSummary`) contains *only* reprice
fields — `bs_rmse`, `nn_rmse`, `mae_bs`, `mae_nn`, `dm_stat`, `dm_pvalue`,
`nn_recovers_bs`, `verdict`, `n_quotes`, `data_source`. There is deliberately **no**
Sharpe / P&L / DSR field, no returns series, and no position. The README, the
verdict rationales, and the frontend caption all state plainly that no tradable edge
is claimed.

## Consequences

- **Positive.** The project cannot present a fabricated performance number, because
  there is no field to put one in and no strategy to compute one from.
- **Positive.** The honest framing is consistent end-to-end: docstrings, the verdict
  enum, the API contract, and the UI all say "reprice accuracy only."
- **Cost.** The headline is less flashy than a Sharpe would be. That is the correct
  trade — a real reprice finding beats a fake performance number.
- **Risk addressed.** "Dressing a pricing-accuracy result up as a trading edge" is
  removed by construction.
