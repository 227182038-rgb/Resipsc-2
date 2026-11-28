"""Autoencoder embedding: TruncatedSVD projection + MLP autoencoder,
with optional PyTorch VAE encoder (Phase 1 V3.0).

Design (RAM-friendly):
  1. TruncatedSVD reduces the HVG matrix to ``n_components`` latent dims
     (linear "encoder" init).
  2. A small sklearn MLPRegressor autoencoder is trained to reconstruct the
     SVD latent space; the bottleneck activations form the embedding used by
     the downstream MLP classifier.
  3. (V3.0) If ``use_vae=True``, a compact PyTorch VAE replaces the SVD+MLP
     pipeline, producing a probabilistic latent embedding (μ from the
     reparameterization trick).

If the AE fails to converge within the iteration budget, we silently fall
back to the raw SVD projection (never crash a QC run over an embedding).
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.neural_network import MLPRegressor

from resipsc.utils.logging import get_logger

LOGGER = get_logger("features.embedding")


class AutoencoderEmbedder:
    """TruncatedSVD + MLP autoencoder feature embedder, with optional VAE."""

    def __init__(
        self,
        n_components: int = 32,
        ae_epochs: int = 10,
        hidden: tuple = (64, 32),
        random_state: int = 42,
        use_vae: bool = True,
    ) -> None:
        self.n_components = n_components
        self.ae_epochs = ae_epochs
        self.hidden = hidden
        self.random_state = random_state
        self.use_vae = use_vae
        self.svd: TruncatedSVD | None = None
        self.ae: MLPRegressor | None = None
        self._vae_encoder = None
        self._fitted = False

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray) -> "AutoencoderEmbedder":
        # Try VAE first if requested
        if self.use_vae:
            try:
                from resipsc.features.vae_encoder import VAEEncoder
                self._vae_encoder = VAEEncoder(
                    latent_dim=self.n_components,
                    epochs=self.ae_epochs,
                    batch_size=256,
                    random_state=self.random_state,
                )
                self._vae_encoder.fit(np.asarray(X, dtype=np.float32))
                self._fitted = True
                LOGGER.info("VAE encoder fitted successfully (latent_dim=%d)", self.n_components)
                return self
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("VAE training failed (%s); falling back to SVD+MLP", exc)
                self._vae_encoder = None

        # Fallback: SVD + MLP autoencoder
        n_comp = int(min(self.n_components, max(2, X.shape[1] - 1), X.shape[0]))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        Z = self.svd.fit_transform(X)

        # max_iter generous; early_stopping does the real stopping (PART 3.8)
        max_iter = max(2000, self.ae_epochs * 200)
        self.ae = MLPRegressor(
            hidden_layer_sizes=(self.hidden[0], n_comp, self.hidden[0]),
            activation="relu",
            max_iter=max_iter,
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.15,
            random_state=self.random_state,
        )
        try:
            self.ae.fit(Z, Z)
        except Exception as exc:  # noqa: BLE001 - fall back to raw SVD space
            LOGGER.warning("AE training failed (%s); using SVD space", exc)
            self.ae = None
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("AutoencoderEmbedder not fitted")

        # VAE path (getattr supports v2 pickled objects without _vae_encoder)
        vae = getattr(self, "_vae_encoder", None)
        if vae is not None:
            try:
                return vae.transform(np.asarray(X, dtype=np.float32))
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("VAE transform failed (%s); falling back to SVD", exc)

        # SVD path
        svd = getattr(self, "svd", None)
        ae = getattr(self, "ae", None)
        if svd is None:
            raise RuntimeError("AutoencoderEmbedder not fitted (no SVD or VAE)")
        Z = svd.transform(X)
        if ae is not None:
            try:
                Z = ae.predict(Z)
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("AE predict failed (%s); using SVD space", exc)
        return np.asarray(Z, dtype=np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)
