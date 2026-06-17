"""ONNX inference — the SERVE path (onnxruntime, NEVER torch / scikit-learn).

The container and the FastAPI router run the MLP pricer through this module ONLY.
It loads the committed ``artifacts/*.onnx`` graph with onnxruntime (the ``[serve]``
extra = numpy + onnxruntime) and runs a forward pass; neither torch, TensorFlow,
nor scikit-learn is imported here. onnxruntime is imported LAZILY inside the
methods so that ``import nnvsbs`` stays free of any inference engine.

:class:`OnnxPricer` is the low-level session wrapper: construct it cheaply at
import time, and the onnxruntime session is created lazily on first :meth:`predict`
(or via :meth:`load`).

Importing this module has no side effects.
"""

from __future__ import annotations

from pathlib import Path

from nnvsbs._typing import FeatureFrameLike, FloatArray

#: Directory holding the committed, shipped ONNX artifact(s).
ARTIFACTS_DIR: Path = Path(__file__).resolve().parent.parent / "artifacts"

#: Filename of the default shipped (synthetic-BS-trained) MLP pricer.
DEFAULT_ARTIFACT_NAME: str = "nn_vs_bs_mlp.onnx"


def default_artifact_path() -> Path:
    """Return the filesystem path of the shipped default ONNX artifact.

    Pure path arithmetic — does NOT check existence and imports nothing heavy, so
    it is safe to call at import-time of a caller.

    Returns
    -------
    pathlib.Path
        ``<package>/artifacts/nn_vs_bs_mlp.onnx``.
    """
    return ARTIFACTS_DIR / DEFAULT_ARTIFACT_NAME


class OnnxPricer:
    """A thin onnxruntime wrapper that serves the committed MLP-pricer artifact.

    The onnxruntime session is created LAZILY on first :meth:`predict` (or via
    :meth:`load`), so constructing this object is cheap and import-pure.
    """

    def __init__(self, artifact_path: str | Path | None = None) -> None:
        """Record the artifact path; defer session creation to :meth:`load`.

        Parameters
        ----------
        artifact_path:
            Path to the ``.onnx`` file. Defaults to the shipped artifact
            (:func:`default_artifact_path`).
        """
        self._artifact_path = Path(artifact_path) if artifact_path else default_artifact_path()
        self._session: object | None = None

    @property
    def artifact_path(self) -> Path:
        """Return the resolved artifact path this pricer will load."""
        return self._artifact_path

    def load(self) -> OnnxPricer:
        """Create the onnxruntime inference session (lazy, idempotent).

        LAZY IMPORT: ``onnxruntime`` is imported inside this method. NO torch /
        scikit-learn import occurs anywhere on this path.

        Returns
        -------
        OnnxPricer
            ``self``, with an initialized session.

        Raises
        ------
        ArtifactError
            If the artifact file is missing or the session fails to initialize.
        NotImplementedError
            This is a typed stub.
        """
        raise NotImplementedError

    def predict(self, features: FeatureFrameLike) -> FloatArray:
        """Run the ONNX forward pass on a feature matrix (serve path).

        Loads the session on first use, then returns one model output (price or BS
        residual, per how the artifact was trained) per input row. The graph bakes
        in the train-fold-fitted ``StandardScaler``, so the caller passes RAW
        (unscaled) :data:`nnvsbs.features.build.FEATURE_COLUMNS` features.

        Parameters
        ----------
        features:
            A ``(n_samples, n_features)`` feature matrix.

        Returns
        -------
        FloatArray
            A ``(n_samples,)`` model output vector.

        Raises
        ------
        ArtifactError
            If the session cannot be loaded or the input shape does not match the
            exported graph signature.
        NotImplementedError
            This is a typed stub.
        """
        raise NotImplementedError
