"""Decomposition methods with one interface: ``fit(X, Y=None)``, ``transform(X)`` -> codes,
``inverse(codes)`` -> reconstructed vectors, and ``components`` (one direction in embedding space per
axis).
"""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import NMF, PCA, FactorAnalysis, FastICA, MiniBatchDictionaryLearning
from sklearn.linear_model import Lasso, LogisticRegression
from factor_pipeline.axes.data import normalize


class Method:
    """Base class: fits on mean-centred vectors and reconstructs as codes @ components + mean."""
    supervised = False
    named = False

    def fit(self, X, Y=None):
        """Fit on the rows of ``X`` (``Y`` is only used by supervised methods)."""
        self.mean = X.mean(axis=0)
        self.model.fit(X - self.mean)
        self.components = self.model.components_
        return self

    def transform(self, X):
        """Codes (one column per axis) for the rows of ``X``."""
        return self.model.transform(X - self.mean)

    def inverse(self, Z):
        """Vectors reconstructed from codes, or None if the method cannot reconstruct."""
        return Z @ self.components + self.mean


class Sklearn(Method):
    """Wrapper for a scikit-learn decomposition with ``components_``."""

    def __init__(self, model):
        self.model = model


class PCAMethod(Sklearn):
    """Principal components; records the explained-variance ratio."""

    def __init__(self, k, seed):
        super().__init__(PCA(n_components=k, random_state=seed))

    def fit(self, X, Y=None):
        super().fit(X)
        self.explained = self.model.explained_variance_ratio_
        return self


class FAVarimax(Sklearn):
    """Factor analysis with varimax rotation (classic interpretable factors)."""

    def __init__(self, k, seed):
        super().__init__(FactorAnalysis(n_components=k, rotation="varimax", max_iter=200, random_state=seed))


class ICA(Sklearn):
    """FastICA; axes are the mixing directions, i.e. where each independent source points in embedding
    space.
    """

    def __init__(self, k, seed):
        super().__init__(FastICA(n_components=k, whiten="unit-variance", max_iter=500, random_state=seed))

    def fit(self, X, Y=None):
        super().fit(X)
        self.components = self.model.mixing_.T
        return self

    def inverse(self, Z):
        return self.model.inverse_transform(Z) + self.mean


class SplitNMF(Sklearn):
    """NMF on the positive and negative parts of the centred vectors side by side (NMF needs non-negative
    input). Each axis direction is its positive part minus its negative part.
    """

    def __init__(self, k, seed):
        super().__init__(NMF(n_components=k, init="nndsvda", max_iter=400, random_state=seed))

    def _split(self, X):
        """[max(x - mean, 0), max(mean - x, 0)] for every row."""
        Xc = X - self.mean
        return np.hstack([np.maximum(Xc, 0), np.maximum(-Xc, 0)])

    def fit(self, X, Y=None):
        self.mean = X.mean(axis=0)
        self.model.fit(self._split(X))
        d = X.shape[1]
        self.components = self.model.components_[:, :d] - self.model.components_[:, d:]
        return self

    def transform(self, X):
        return self.model.transform(self._split(X))


class Dictionary(Sklearn):
    """Mini-batch dictionary learning with OMP codes: an overcomplete set of atoms, ``nonzero`` active per
    item.
    """

    def __init__(self, k, nonzero, seed):
        super().__init__(MiniBatchDictionaryLearning(n_components=k, transform_algorithm="omp", transform_n_nonzero_coefs=nonzero, batch_size=256, max_iter=20, random_state=seed))


class TopKSAE(Method):
    """TopK sparse autoencoder trained on the embeddings (PyTorch, GPU if available).

    ``min(d * expansion, max_latents)`` latents, of which the ``k`` largest positive ones are kept per
    item; decoder columns are kept at unit norm. ``dead`` is the share of latents that never fired in
    the last epoch.
    """

    def __init__(self, expansion, max_latents, k, epochs, batch, lr, seed):
        self.expansion, self.max_latents, self.k, self.epochs, self.batch, self.lr, self.seed = expansion, max_latents, k, epochs, batch, lr, seed
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def _topk(self, a):
        """Keep the k largest ReLU activations per row, zero the rest."""
        values, idx = torch.relu(a).topk(self.k, dim=1)
        return torch.zeros_like(a).scatter_(1, idx, values)

    def fit(self, X, Y=None):
        """Train with Adam on reconstruction error."""
        torch.manual_seed(self.seed)
        self.mean = X.mean(axis=0)
        d = X.shape[1]
        m = min(d * self.expansion, self.max_latents)
        Xt = torch.tensor(X - self.mean, device=self.device)
        self.enc, self.dec = torch.nn.Linear(d, m).to(self.device), torch.nn.Linear(m, d, bias=False).to(self.device)
        with torch.no_grad():
            self.dec.weight.copy_(F.normalize(torch.randn(d, m, device=self.device), dim=0))
            self.enc.weight.copy_(self.dec.weight.T)
            self.enc.bias.zero_()
        opt = torch.optim.Adam([*self.enc.parameters(), *self.dec.parameters()], lr=self.lr)
        fired = torch.zeros(m, dtype=torch.bool, device=self.device)
        for epoch in range(self.epochs):
            for idx in torch.randperm(len(Xt), device=self.device).split(self.batch):
                z = self._topk(self.enc(Xt[idx]))
                loss = ((self.dec(z) - Xt[idx]) ** 2).sum(dim=1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    self.dec.weight.copy_(F.normalize(self.dec.weight, dim=0))
                    if epoch == self.epochs - 1:
                        fired |= (z > 0).any(dim=0)
        self.dead = float(1 - fired.float().mean())
        self.components = self.dec.weight.detach().T.cpu().numpy()
        return self

    def transform(self, X):
        """Sparse codes, computed in batches."""
        with torch.no_grad():
            return np.vstack([self._topk(self.enc(torch.tensor(b - self.mean, device=self.device))).cpu().numpy() for b in np.array_split(X, max(1, len(X) // 4096))])


class Splice(Method):
    """SpLiCE: express each image vector as a sparse non-negative combination of concept text vectors.

    Image vectors and concept vectors are each centred (closing the modality gap) and normalised, then a
    non-negative Lasso picks a few concepts per image. With ``alpha=None`` the penalty is tuned on 200
    items to give about ``target_active`` concepts per image. Axes are concept words.
    """
    named = True

    def __init__(self, concepts, words, alpha, target_active):
        self.concepts, self.words, self.alpha, self.target_active = concepts, list(words), alpha, target_active

    def fit(self, X, Y=None):
        """Centre and normalise the concepts and, if needed, tune ``alpha``."""
        self.mean = X.mean(axis=0)
        self.components = normalize(self.concepts - self.concepts.mean(axis=0))
        if self.alpha is None:
            sample = X[np.random.default_rng(0).choice(len(X), min(200, len(X)), replace=False)]
            active = {}
            for a in np.logspace(-6, -2, 9):
                self.alpha = a
                active[a] = (self.transform(sample) > 0).sum(axis=1).mean()
            self.alpha = min(active, key=lambda a: abs(active[a] - self.target_active))
        return self

    def transform(self, X):
        """Non-negative concept weights per image (one Lasso target per image)."""
        lasso = Lasso(alpha=self.alpha, positive=True, fit_intercept=False, max_iter=3000)
        return lasso.fit(self.components.T, normalize(X - self.mean).T).coef_.reshape(len(X), -1)

    def inverse(self, Z):
        """Vectors rebuilt from concept weights."""
        return Z @ self.components + self.mean


class Probe(Method):
    """One logistic-regression probe per attribute: the supervised upper bound. Axes are the normalised
    probe weights.
    """
    supervised = True
    named = True

    def fit(self, X, Y=None):
        """Fit a balanced logistic probe for every column of ``Y`` on items where it is known."""
        self.mean = X.mean(axis=0)
        self.words, rows = [], []
        for c in Y.columns:
            m = Y[c].notna().to_numpy()
            w = LogisticRegression(class_weight="balanced", max_iter=1000).fit(X[m] - self.mean, Y[c].to_numpy()[m]).coef_[0]
            self.words.append(c)
            rows.append(w / max(np.linalg.norm(w), 1e-12))
        self.components = np.vstack(rows)
        return self

    def transform(self, X):
        """Projection of the centred vectors on each probe direction."""
        return (X - self.mean) @ self.components.T

    def inverse(self, Z):
        """Probes do not reconstruct vectors."""
        return None


def build(name, spec, seed, concepts=None, words=None):
    """Instantiate method ``name`` from its config (None for SpLiCE when no concept vectors are available).
    """
    if name == "pca":
        return PCAMethod(spec.k, seed)
    if name == "fa_varimax":
        return FAVarimax(spec.k, seed)
    if name == "ica":
        return ICA(spec.k, seed)
    if name == "nmf":
        return SplitNMF(spec.k, seed)
    if name == "dictionary":
        return Dictionary(spec.k, spec.nonzero, seed)
    if name == "sae":
        return TopKSAE(spec.expansion, spec.max_latents, spec.k, spec.epochs, spec.batch, spec.lr, seed)
    if name == "splice":
        return Splice(concepts, words, spec.alpha, spec.target_active) if concepts is not None else None
    if name == "probe":
        return Probe()
    raise KeyError(name)
