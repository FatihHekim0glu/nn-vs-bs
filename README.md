# nn-vs-bs — Options: a neural net vs Black-Scholes, compared honestly

A from-scratch Black-Scholes-Merton pricer (price + Greeks + an implied-vol solver)
benchmarked against a small `scikit-learn` MLP — exported to ONNX via `skl2onnx`
and served by `onnxruntime` (**no torch**). The comparison is **reprice error
only**.

## The honest headline

> On **synthetic** data generated *by* Black-Scholes, the neural net can at best
> **recover** the Black-Scholes surface (reprice RMSE ~`1e-2` of price) — a
> **sanity / convergence check, NOT an improvement**. Beating the data-generating
> process is impossible. The genuine finding is on **real chains**: constant-vol
> Black-Scholes systematically **misprices the volatility smile**
> (Dumas-Fleming-Whaley 1998), and a non-circular neural net **lowers out-of-sample
> reprice error across moneyness**. We report out-of-sample reprice **RMSE/MAE** and
> a **Diebold-Mariano** test — and **no tradable P&L / Sharpe / DSR is ever
> claimed** (there is no strategy here; a Sharpe would be a fabricated statistic).

The shipped default model is **synthetic-trained**, so its default run shows
**BS ≈ NN** with no significant Diebold-Mariano difference — captioned explicitly as
a convergence check, not an edge. The real-chain smile study runs via the yfinance
chain path (`mode="real"`) when chains are available.

## Why this is not circular (the leakage guards)

- **Implied vol is never a feature.** IV is a one-to-one Black-Scholes inversion of
  the *target price*; feeding it to the net would leak the label. The NN features
  are moneyness `K/S`, time-to-expiry `T`, the rate `r`, the dividend yield `q`, and
  a *realized/historical* vol of the underlying (not an option inversion). IV is an
  analysis **output** only.
- **No future-in-train.** Real chains are split by **quote date** with an embargo (a
  group split), never randomly — adjacent strikes/expiries on the same day are
  near-duplicates, so a random split would leak.
- **Scaler fit on train only.** The `StandardScaler` lives inside the model
  `Pipeline`, so it is fit on the train fold and merely applied to test.

## Install

```bash
uv venv
uv pip install -e '.[data,serve,nn,viz,dev]'   # no torch, ever
```

## Quickstart

```bash
nn-vs-bs train                       # synthetic BS chain -> sklearn MLP -> ONNX artifact
nn-vs-bs price --S 100 --K 105 --T 0.5 --r 0.03 --q 0 --sigma 0.2   # hand-rolled BS + Greeks
nn-vs-bs compare --mode synthetic    # reprice RMSE/MAE + Diebold-Mariano + honest verdict
```

```python
import nnvsbs   # import-pure: no torch / onnx / sklearn at module load

run = nnvsbs.run_compare(mode="synthetic", n_quotes=500, seed=7)
print(run.summary.to_dict())   # bs_rmse, nn_rmse, dm_stat, dm_pvalue, nn_recovers_bs, ...
```

## Validation

| Check | Reference | Tolerance |
| --- | --- | --- |
| Black-Scholes price + Greeks | `py_vollib` (or a hand-derived oracle) | `1e-8` |
| Implied-vol solver | `py_vollib` round-trip | `1e-8` |
| Put-call parity | analytic identity (property test) | `1e-10` |
| ONNX MLP forward | the in-process sklearn Pipeline | `1e-5` |
| Synthetic-NN convergence | reprice RMSE within the sanity band (recovers BS) | regression band |

## Limitations

- **Shipped model is synthetic-trained.** Its default run is a convergence check
  (BS ≈ NN), not evidence of an edge. The smile-mispricing finding requires real
  chains.
- **yfinance is current-chains-only.** There is no historical option-quote archive
  on the free path, so the real-chain study is a point-in-time snapshot, not a panel
  over quote dates. A point-in-time-underlying (PIT) hook is provided so a paid
  source (e.g. **Polygon.io Options**) can supply as-of underlyings and a true
  quote-date panel later.
- **No tradable claim.** This tool measures reprice accuracy only. It is not a
  trading strategy and reports no P&L, Sharpe, or DSR.

## References

- Black, F. & Scholes, M. (1973). *The Pricing of Options and Corporate
  Liabilities.* Journal of Political Economy.
- Dumas, B., Fleming, J. & Whaley, R. E. (1998). *Implied Volatility Functions:
  Empirical Tests.* Journal of Finance.
- Diebold, F. X. & Mariano, R. S. (1995). *Comparing Predictive Accuracy.* Journal
  of Business & Economic Statistics.

## License

MIT — see [LICENSE](LICENSE).
