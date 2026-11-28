"""PyTorch Variational Autoencoder (VAE) Encoder — Phase 1 of V3.0.

Replaces the TruncatedSVD + MLPRegressor autoencoder with a compact
CPU-safe VAE for learning a smooth 32-dim probabilistic latent space.
Uses LayerNorm instead of BatchNorm1d so batch_size=1 never fails, and
restores the best validation checkpoint weights after early stopping.
"""

from __future__ import annotations

import copy
import numpy as np

from resipsc.utils.logging import get_logger
from resipsc.utils.memory import enforce_cpu_limits

LOGGER = get_logger("features.vae_encoder")

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False
    LOGGER.warning("PyTorch not available; VAEEncoder will be disabled")


if _HAS_TORCH:
    class _VAEModule(nn.Module):
        """Compact VAE: encoder -> (mu, logvar) -> reparameterize -> decoder."""

        def __init__(self, input_dim: int, latent_dim: int = 32) -> None:
            super().__init__()
            h_dim = min(192, max(64, input_dim // 4))
            h2_dim = max(latent_dim, h_dim // 2)
            self.encoder = nn.Sequential(
                nn.Linear(input_dim, h_dim),
                nn.LayerNorm(h_dim),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Linear(h_dim, h2_dim),
                nn.LayerNorm(h2_dim),
                nn.SiLU(),
            )
            self.fc_mu = nn.Linear(h2_dim, latent_dim)
            self.fc_logvar = nn.Linear(h2_dim, latent_dim)

            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, h2_dim),
                nn.LayerNorm(h2_dim),
                nn.SiLU(),
                nn.Linear(h2_dim, h_dim),
                nn.SiLU(),
                nn.Linear(h_dim, input_dim),
            )

        def encode(self, x: torch.Tensor):
            h = self.encoder(x)
            return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -10.0, 10.0)

        def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

        def forward(self, x: torch.Tensor):
            mu, logvar = self.encode(x)
            z = self.reparameterize(mu, logvar)
            x_recon = self.decode(z)
            return x_recon, mu, logvar


def _vae_loss(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = 0.05,
) -> torch.Tensor:
    """MSE reconstruction loss + beta-annealed KL divergence."""
    recon_loss = nn.functional.mse_loss(x_recon, x, reduction="mean")
    kl_loss = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_weight * kl_loss


class VAEEncoder:
    """CPU-only PyTorch VAE encoder for single-cell feature embedding."""

    def __init__(
        self,
        latent_dim: int = 32,
        epochs: int = 12,
        batch_size: int = 256,
        lr: float = 2e-3,
        kl_weight: float = 0.05,
        random_state: int = 42,
    ) -> None:
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.kl_weight = kl_weight
        self.random_state = random_state
        self._model = None
        self._fitted = False

    def fit(self, X: np.ndarray) -> "VAEEncoder":
        if not _HAS_TORCH:
            LOGGER.warning("PyTorch unavailable; VAEEncoder.fit() skipped")
            return self

        enforce_cpu_limits(4)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        n_samples, input_dim = X_arr.shape
        X_t = torch.from_numpy(X_arr)

        if n_samples < 8:
            self._model = _VAEModule(input_dim, min(self.latent_dim, max(2, input_dim)))
            self._model.eval()
            self._fitted = True
            return self

        n_val = max(1, int(0.15 * n_samples))
        n_train = max(1, n_samples - n_val)
        gen = torch.Generator().manual_seed(self.random_state)
        perm = torch.randperm(n_samples, generator=gen)
        train_idx, val_idx = perm[:n_train], perm[n_train:]

        bs = min(self.batch_size, n_train)
        train_dl = DataLoader(TensorDataset(X_t[train_idx]), batch_size=bs, shuffle=True)
        val_dl = DataLoader(TensorDataset(X_t[val_idx]), batch_size=max(bs, 512), shuffle=False)

        eff_latent = int(min(self.latent_dim, max(2, input_dim)))
        self._model = _VAEModule(input_dim, eff_latent)
        optimizer = torch.optim.AdamW(self._model.parameters(), lr=self.lr, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, self.epochs))

        best_val_loss = float("inf")
        best_state = copy.deepcopy(self._model.state_dict())
        patience_counter = 0
        patience = 4

        for epoch in range(max(1, self.epochs)):
            beta = self.kl_weight * min(1.0, float(epoch + 1) / max(1.0, 0.5 * self.epochs))
            self._model.train()
            train_loss_sum = 0.0
            train_batches = 0
            for (batch_x,) in train_dl:
                optimizer.zero_grad()
                x_recon, mu, logvar = self._model(batch_x)
                loss = _vae_loss(x_recon, batch_x, mu, logvar, beta)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), 1.0)
                optimizer.step()
                train_loss_sum += float(loss.item())
                train_batches += 1
            scheduler.step()

            self._model.eval()
            val_loss_sum = 0.0
            val_batches = 0
            with torch.no_grad():
                for (batch_x,) in val_dl:
                    x_recon, mu, logvar = self._model(batch_x)
                    loss = _vae_loss(x_recon, batch_x, mu, logvar, beta)
                    val_loss_sum += float(loss.item())
                    val_batches += 1

            avg_train = train_loss_sum / max(1, train_batches)
            avg_val = val_loss_sum / max(1, val_batches)

            if epoch % 3 == 0 or epoch == self.epochs - 1:
                LOGGER.info(
                    "VAE epoch %d/%d — train_loss=%.4f, val_loss=%.4f",
                    epoch + 1, self.epochs, avg_train, avg_val,
                )

            if avg_val < best_val_loss - 1e-4:
                best_val_loss = avg_val
                best_state = copy.deepcopy(self._model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    LOGGER.info("VAE early-stopping at epoch %d", epoch + 1)
                    break

        self._model.load_state_dict(best_state)
        self._model.eval()
        self._fitted = True
        LOGGER.info(
            "VAE training complete: input_dim=%d, latent_dim=%d, best_val_loss=%.4f",
            input_dim, eff_latent, best_val_loss,
        )
        return self

    def transform(self, X: np.ndarray, chunk_size: int = 2048) -> np.ndarray:
        """Encode input matrix into latent mean μ in memory-bounded chunks."""
        if not self._fitted or self._model is None:
            raise RuntimeError("VAEEncoder not fitted")

        self._model.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        if n == 0:
            return np.zeros((0, self.latent_dim), dtype=np.float32)
        parts = []
        with torch.no_grad():
            for i in range(0, n, chunk_size):
                xb = torch.from_numpy(X_arr[i : i + chunk_size])
                mu, _ = self._model.encode(xb)
                parts.append(mu.numpy().astype(np.float32))
        return np.vstack(parts)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)
