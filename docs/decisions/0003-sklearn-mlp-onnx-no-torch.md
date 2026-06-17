# ADR-0003: A small sklearn MLP exported to ONNX — no torch in the container

- **Status:** Accepted
- **Date:** 2026-06-17
- **Deciders:** nn-vs-bs maintainers
- **Related:** [ADR-0004](0004-nn-recovers-bs-not-beats.md) (what the net is for)

## Context

The "neural net" side of the comparison must be a *genuine* neural net, must train
quickly on CPU (there is no GPU in this environment), and must serve inside a lean
container alongside the rest of the hosted tools. Two paths were available:

1. **PyTorch** (`torch.nn` → `torch.onnx.export`). A full deep-learning framework;
   the conventional choice. But in this build environment **torch hangs/stalls**
   during install and import (the same footgun that stalled an earlier project), and
   it drags a heavy wheel into the serve image.
2. **scikit-learn** (`MLPRegressor` → `skl2onnx`). A real multilayer perceptron with
   Adam, configurable hidden layers and activations, trained on CPU in seconds, and
   exported cleanly to ONNX with **no torch anywhere**.

Both paths ship the *same kind of artifact* — an ONNX graph served by
`onnxruntime` — so the serve path is identical regardless of which trained the model.

## Decision

The model is a `sklearn.neural_network.MLPRegressor` (default hidden layers
`(128, 64, 32)`, ReLU, Adam) wrapped in a `Pipeline` with a `StandardScaler` as the
first step. The scaler-inside-the-Pipeline placement is what makes standardization
**fit on the train fold only** — `pipeline.fit(X_train)` fits the scaler on train
statistics and `pipeline.predict(X_test)` merely applies them.

The fitted Pipeline is exported to ONNX via **`skl2onnx`** (the `[nn]` extra) into
`src/nnvsbs/artifacts/nn_vs_bs_mlp.onnx`, and served at inference time by
**`onnxruntime`** (the `[serve]` extra). The serve container installs **`[data]` +
`onnxruntime` only** — never torch, never `[all]`. `scikit-learn`, `skl2onnx`, and
`onnx` are imported **lazily** inside the train/export functions, so the package
imports cleanly with only numpy present.

## Consequences

- **Positive.** No torch hang: training and CI run fast and deterministically on
  CPU, and the serve image stays small.
- **Positive.** A single ONNX artifact is the contract between train and serve; the
  ONNX forward is parity-tested against the in-process sklearn Pipeline to `1e-5`, so
  the served model provably matches what was fitted.
- **Positive.** Import purity holds — `python -c "import nnvsbs"` needs only numpy.
- **Cost.** The MLP is small and CPU-bound; it is not a large deep net. For this
  task (recovering a smooth Black-Scholes surface) that is more than sufficient, and
  a bigger net would only invite over-claiming.
- **Note.** The PyTorch path is *acceptable in principle* if torch ever works in the
  env; the sklearn + skl2onnx path is the default precisely because it always does.
- **Risk addressed.** "torch hang in the build/serve environment" is avoided
  entirely; "served model silently differs from the trained model" is caught by the
  `1e-5` ONNX-vs-sklearn parity test.
