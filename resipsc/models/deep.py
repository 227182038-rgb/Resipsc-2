"""Deep model: VAE/Autoencoder embedding + Evidential Dirichlet MLP head (V3.0 Phase 2).

Outputs calibrated PSC probabilities along with principled Dirichlet uncertainty
decomposition (aleatoric ambiguity vs epistemic out-of-distribution vacuity).
Falls back cleanly to sklearn MLPClassifier if PyTorch is unavailable or disabled.
"""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from resipsc.features.embedding import AutoencoderEmbedder
from resipsc.utils.logging import get_logger
from resipsc.utils.memory import enforce_cpu_limits

LOGGER = get_logger("models.deep")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


if _HAS_TORCH:
    class _EvidentialMLPNet(nn.Module):
        """MLP mapping latent embeddings -> Dirichlet concentration alphas."""

        def __init__(self, in_dim: int, hidden: tuple = (64, 32)) -> None:
            super().__init__()
            h1 = int(hidden[0]) if len(hidden) >= 1 else 64
            h2 = int(hidden[1]) if len(hidden) >= 2 else 32
            self.net = nn.Sequential(
                nn.Linear(in_dim, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Dropout(0.15),
                nn.Linear(h1, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Dropout(0.10),
                nn.Linear(h2, 2),
            )

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            logits = torch.clamp(self.net(z), -15.0, 15.0)
            evidence = F.softplus(logits)
            return evidence + 1.0  # Dirichlet alphas >= 1.0


def _kl_uniform_dirichlet(alpha_tilde: "torch.Tensor") -> "torch.Tensor":
    """KL(Dir(alpha_tilde) || Dir([1, 1]))."""
    K = 2.0
    S_tilde = torch.sum(alpha_tilde, dim=1, keepdim=True)
    logB_alpha = torch.lgamma(S_tilde) - torch.sum(torch.lgamma(alpha_tilde), dim=1, keepdim=True)
    logB_unif = torch.lgamma(torch.tensor(K, device=alpha_tilde.device))
    digamma_S = torch.digamma(S_tilde)
    digamma_a = torch.digamma(alpha_tilde)
    kl = logB_alpha - logB_unif + torch.sum((alpha_tilde - 1.0) * (digamma_a - digamma_S), dim=1, keepdim=True)
    return torch.clamp(kl, min=0.0).squeeze(1)


def _evidential_loss(
    alphas: "torch.Tensor",
    y_idx: "torch.Tensor",
    epoch: int,
    anneal_epochs: int = 25,
    sample_weights: "torch.Tensor | None" = None,
) -> "torch.Tensor":
    """Evidential expected-MSE risk + annealed non-target KL regularization."""
    y_oh = F.one_hot(y_idx, num_classes=2).float()
    S = torch.sum(alphas, dim=1, keepdim=True)
    probs = alphas / S
    err = (y_oh - probs) ** 2
    var = probs * (1.0 - probs) / (S + 1.0)
    mse_loss = torch.sum(err + var, dim=1)

    alpha_tilde = y_oh + (1.0 - y_oh) * alphas
    kl = _kl_uniform_dirichlet(alpha_tilde)
    anneal = min(1.0, float(epoch + 1) / float(max(1, anneal_epochs))) * 0.20

    total = mse_loss + anneal * kl
    if sample_weights is not None:
        total = total * sample_weights
    return torch.mean(total)


class MLPClassifierModel:
    """VAE embedder + Evidential Dirichlet MLP head (with sklearn fallback)."""

    def __init__(
        self,
        n_components: int = 32,
        ae_epochs: int = 10,
        mlp_hidden: tuple = (64, 32),
        mlp_epochs: int = 60,
        random_state: int = 42,
        use_vae: bool = True,
        use_evidential: bool = True,
    ) -> None:
        self.n_components = n_components
        self.ae_epochs = ae_epochs
        self.mlp_hidden = mlp_hidden
        self.mlp_epochs = mlp_epochs
        self.random_state = random_state
        self.use_vae = use_vae
        self.use_evidential = use_evidential and _HAS_TORCH

        self.embedder = AutoencoderEmbedder(
            n_components=n_components,
            ae_epochs=ae_epochs,
            random_state=random_state,
            use_vae=use_vae,
        )
        self.z_scaler: StandardScaler | None = None
        self.edl_net = None
        self.clf: MLPClassifier | CalibratedClassifierCV | None = None
        self.classes_ = np.array([0, 1])
        self._fitted = False

    # ------------------------------------------------------------------
    def _fit_evidential(self, Z: np.ndarray, y: np.ndarray) -> None:
        enforce_cpu_limits(4)
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.z_scaler = StandardScaler()
        Zs = self.z_scaler.fit_transform(Z).astype(np.float32)

        n = Zs.shape[0]
        n_val = max(1, int(0.15 * n))
        n_tr = max(1, n - n_val)
        gen = torch.Generator().manual_seed(self.random_state)
        perm = torch.randperm(n, generator=gen)
        tr_i, va_i = perm[:n_tr], perm[n_tr:]

        # Mild balanced class weights (capped at 3x to prevent extreme sensitivity spike/FPs)
        n_pos = max(1, int((y == 1).sum()))
        n_neg = max(1, int((y == 0).sum()))
        w_pos = min(3.0, max(1.0, np.sqrt(n_neg / float(n_pos))))
        w_arr = np.where(y == 1, w_pos, 1.0).astype(np.float32)

        Z_t = torch.from_numpy(Zs)
        y_t = torch.from_numpy(y.astype(np.int64))
        w_t = torch.from_numpy(w_arr)

        bs = min(256, n_tr)
        tr_dl = DataLoader(TensorDataset(Z_t[tr_i], y_t[tr_i], w_t[tr_i]), batch_size=bs, shuffle=True)
        va_dl = DataLoader(TensorDataset(Z_t[va_i], y_t[va_i], w_t[va_i]), batch_size=max(bs, 512), shuffle=False)

        self.edl_net = _EvidentialMLPNet(Zs.shape[1], hidden=self.mlp_hidden)
        epochs = max(15, min(50, self.mlp_epochs))
        opt = torch.optim.AdamW(self.edl_net.parameters(), lr=2e-3, weight_decay=5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        best_val = float("inf")
        best_state = copy.deepcopy(self.edl_net.state_dict())
        patience = 0

        for ep in range(epochs):
            self.edl_net.train()
            for zb, yb, wb in tr_dl:
                opt.zero_grad()
                alphas = self.edl_net(zb)
                loss = _evidential_loss(alphas, yb, ep, anneal_epochs=max(10, epochs // 2), sample_weights=wb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.edl_net.parameters(), 1.0)
                opt.step()
            sched.step()

            self.edl_net.eval()
            val_loss = 0.0
            n_b = 0
            with torch.no_grad():
                for zb, yb, wb in va_dl:
                    alphas = self.edl_net(zb)
                    val_loss += float(_evidential_loss(alphas, yb, ep, anneal_epochs=max(10, epochs // 2)).item())
                    n_b += 1
            avg_val = val_loss / max(1, n_b)
            if avg_val < best_val - 1e-4:
                best_val = avg_val
                best_state = copy.deepcopy(self.edl_net.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= 6:
                    break

        self.edl_net.load_state_dict(best_state)
        self.edl_net.eval()
        LOGGER.info("Evidential Dirichlet MLP fitted (best_val=%.4f, epochs_max=%d)", best_val, epochs)

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MLPClassifierModel":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)

        Z = self.embedder.fit_transform(X)

        if self.use_evidential and _HAS_TORCH and len(self.classes_) >= 2 and len(y) >= 16:
            try:
                self._fit_evidential(Z, y)
                self._fitted = True
                return self
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("Evidential MLP fit failed (%s); falling back to sklearn MLP", exc)
                self.edl_net = None

        base = MLPClassifier(
            hidden_layer_sizes=self.mlp_hidden,
            activation="relu",
            max_iter=max(2000, self.mlp_epochs * 20),
            early_stopping=True,
            n_iter_no_change=10,
            validation_fraction=0.15,
            random_state=self.random_state,
        )
        try:
            n_splits = int(min(3, np.bincount(y).min()))
            if n_splits >= 2:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                     random_state=self.random_state)
                self.clf = CalibratedClassifierCV(base, method="sigmoid", cv=cv)
                self.clf.fit(Z, y)
            else:
                raise ValueError("too few samples for CV")
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("MLP calibration failed (%s); raw MLP", exc)
            self.clf = base.fit(Z, y)
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    def predict_evidential(self, X: np.ndarray, chunk_size: int = 2048) -> Dict[str, np.ndarray]:
        """Return probabilities, Dirichlet alphas, aleatoric and epistemic arrays."""
        if not self._fitted:
            raise RuntimeError("MLPClassifierModel not fitted")
        X_arr = np.asarray(X, dtype=np.float32)
        n = X_arr.shape[0]
        if n == 0:
            return {
                "prob": np.zeros(0, dtype=np.float32),
                "alphas": np.zeros((0, 2), dtype=np.float32),
                "aleatoric": np.zeros(0, dtype=np.float32),
                "epistemic": np.zeros(0, dtype=np.float32),
            }

        Z = self.embedder.transform(X_arr)
        edl_net = getattr(self, "edl_net", None)
        z_scaler = getattr(self, "z_scaler", None)
        if edl_net is not None and z_scaler is not None and _HAS_TORCH:
            Zs = z_scaler.transform(Z).astype(np.float32)
            edl_net.eval()
            alpha_parts = []
            with torch.no_grad():
                for i in range(0, n, chunk_size):
                    zb = torch.from_numpy(Zs[i : i + chunk_size])
                    alpha_parts.append(edl_net(zb).numpy().astype(np.float32))
            alphas = np.vstack(alpha_parts)
            S = np.sum(alphas, axis=1)
            prob = np.clip(alphas[:, 1] / np.maximum(S, 1e-6), 0.0, 1.0)
            aleatoric = (alphas[:, 1] * alphas[:, 0]) / np.maximum((S ** 2) * (S + 1.0), 1e-6)
            epistemic = np.clip(2.0 / np.maximum(S, 2.0), 0.0, 1.0)
            return {
                "prob": prob.astype(np.float32),
                "alphas": alphas,
                "aleatoric": aleatoric.astype(np.float32),
                "epistemic": epistemic.astype(np.float32),
            }

        # Fallback uncertainty heuristic for legacy sklearn MLP
        if self.clf is None:
            raise RuntimeError("MLPClassifierModel has neither EDL net nor sklearn classifier")
        p1 = np.clip(self.clf.predict_proba(Z)[:, 1], 0.0, 1.0).astype(np.float32)
        aleatoric = (p1 * (1.0 - p1)).astype(np.float32)
        epistemic = (1.0 - np.abs(2.0 * p1 - 1.0)) * 0.5
        alphas = np.stack([2.0 * (1.0 - p1) + 1.0, 2.0 * p1 + 1.0], axis=1).astype(np.float32)
        return {
            "prob": p1,
            "alphas": alphas,
            "aleatoric": aleatoric,
            "epistemic": epistemic.astype(np.float32),
        }

    # ------------------------------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        ev = self.predict_evidential(X)
        p1 = ev["prob"]
        return np.stack([1.0 - p1, p1], axis=1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
