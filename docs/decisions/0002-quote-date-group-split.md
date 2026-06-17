# ADR-0002: Split real chains by quote date with an embargo, never randomly

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** nn-vs-bs maintainers
- **Related:** [ADR-0001](0001-no-iv-in-features.md) (the other leakage guard)

## Context

An option chain on a single quote date contains many contracts that are
**near-duplicates** of one another: adjacent strikes and adjacent expiries on the
same underlying, on the same day, priced off the same volatility surface, differ by
a smooth, near-deterministic amount. A naive `train_test_split` that shuffles
contracts randomly would scatter these near-duplicates across the train and test
folds. The model would then "predict" a test contract that is essentially a copy of
a contract it trained on — a look-ahead leak that inflates out-of-sample accuracy
and would make even a trivial model look excellent.

The correct out-of-sample question is: *given the surface up to some date, how well
does each pricer reprice contracts on later dates it has never seen?*

## Decision

Real chains are split by **quote date as the group key**, with an **embargo**.
`features.build.quote_date_group_split`:

1. Sorts the unique quote dates.
2. Assigns the earliest `train_frac` (default `0.7`) of *dates* (not rows) to train.
3. Drops `embargo` (default `1`) quote dates straddling the boundary, so no test
   date sits immediately adjacent to a train date.
4. Returns positional index arrays with the guarantee
   `max(quote_date[train_idx]) < min(quote_date[test_idx])`.

The test fold is therefore strictly **in the future** of the train fold, and every
contract from a given quote date lands entirely in one fold — never split across the
boundary.

## Consequences

- **Positive.** Out-of-sample reprice error answers the right temporal question and
  cannot be inflated by same-day near-duplicate contracts bleeding across the split.
- **Positive.** The guarantee is a property test: for any generated chain, the max
  train quote date is strictly less than the min test quote date.
- **Positive.** The same split is used offline (the train path's fitting window) and
  in the serve path (which reports error on the test fold only), so the two cannot
  drift apart.
- **Cost.** Fewer effective training points than a random split would yield, and the
  split needs enough distinct quote dates to form both folds after the embargo
  (raises `InsufficientDataError` otherwise). This is the honest cost of a
  no-lookahead evaluation.
- **Risk addressed.** "Look-ahead leakage via random split of near-duplicate
  strikes/expiries" is removed by construction.
