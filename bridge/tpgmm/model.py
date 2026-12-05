"""Task-parameterized GMM + GMR (Calinon 2016, "A tutorial on task-parameterized
movement learning and retrieval"), numpy only.

Data are D-dimensional vectors whose first coordinate is the phase/time input
(never transformed by frames). A frame is an affine map (A, b): global = A @ local + b.
Training expresses every demo in every frame, fits one GMM whose components
have one Gaussian per frame (shared responsibilities), and at reproduction the
per-frame Gaussians are mapped to the new frames and fused by a product of
Gaussians, then GMR conditions on the phase.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _logpdf(X, mu, sigma):
    d = X - mu
    L = np.linalg.cholesky(sigma)
    z = np.linalg.solve(L, d.T)
    return -0.5 * np.sum(z ** 2, 0) - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi)


@dataclass
class TPGMM:
    n_components: int = 6
    reg: float = 1e-4
    max_iter: int = 200
    tol: float = 1e-5

    # fitted: priors (K,), mu (P,K,D), sigma (P,K,D,D)
    def fit(self, demos):
        """demos: list of (X (T,D) global data, frames [(A (D,D), b (D,)), ...] constant per demo)."""
        P = len(demos[0][1])
        local = []                                          # per frame: stacked local data
        for p in range(P):
            local.append(np.vstack([np.linalg.solve(fr[p][0], (X - fr[p][1]).T).T for X, fr in demos]))
        N, D = local[0].shape
        K = self.n_components
        reg = self.reg * np.eye(D)
        reg[0, 0] = max(self.reg, 1e-6)
        # time-based initialisation: K equal phase bins
        t = local[0][:, 0]
        edges = np.linspace(t.min(), t.max() + 1e-9, K + 1)
        resp = np.stack([(t >= edges[k]) & (t < edges[k + 1]) for k in range(K)], 1).astype(float) + 1e-6
        resp /= resp.sum(1, keepdims=True)
        prev = -np.inf
        for _ in range(self.max_iter):
            Nk = resp.sum(0)
            self.priors = Nk / N
            self.mu = np.zeros((P, K, D))
            self.sigma = np.zeros((P, K, D, D))
            for p in range(P):
                for k in range(K):
                    w = resp[:, k] / Nk[k]
                    m = w @ local[p]
                    d = local[p] - m
                    self.mu[p, k] = m
                    self.sigma[p, k] = (d * w[:, None]).T @ d + reg
            logp = np.log(self.priors + 1e-300)[None, :] + sum(
                np.stack([_logpdf(local[p], self.mu[p, k], self.sigma[p, k]) for k in range(K)], 1) for p in range(P))
            mx = logp.max(1, keepdims=True)
            ll = float(np.mean(mx[:, 0] + np.log(np.exp(logp - mx).sum(1))))
            resp = np.exp(logp - mx)
            resp /= resp.sum(1, keepdims=True)
            if ll - prev < self.tol * abs(ll):
                break
            prev = ll
        self.loglik = ll
        return self

    def product(self, frames):
        """Global GMM (mu (K,D), sigma (K,D,D)) for new frames."""
        K, D = self.mu.shape[1], self.mu.shape[2]
        mu, sigma = np.zeros((K, D)), np.zeros((K, D, D))
        for k in range(K):
            info, vec = np.zeros((D, D)), np.zeros(D)
            for p, (A, b) in enumerate(frames):
                S = A @ self.sigma[p, k] @ A.T
                Si = np.linalg.inv(S)
                info += Si
                vec += Si @ (A @ self.mu[p, k] + b)
            sigma[k] = np.linalg.inv(info)
            mu[k] = sigma[k] @ vec
        return mu, sigma

    def reproduce(self, phase, frames, gmm=None):
        """GMR: E[x_out | phase] and covariance, for an array of phases."""
        mu, sigma = gmm if gmm is not None else self.product(frames)
        phase = np.atleast_1d(np.asarray(phase, float))
        K, D = mu.shape
        h = np.stack([self.priors[k] * np.exp(-0.5 * (phase - mu[k, 0]) ** 2 / sigma[k, 0, 0])
                      / np.sqrt(2 * np.pi * sigma[k, 0, 0]) for k in range(K)], 1) + 1e-300
        h /= h.sum(1, keepdims=True)
        out = np.zeros((len(phase), D - 1))
        cov = np.zeros((len(phase), D - 1, D - 1))
        for k in range(K):
            gain = sigma[k, 1:, 0] / sigma[k, 0, 0]
            m = mu[k, 1:] + np.outer(phase - mu[k, 0], gain)
            out += h[:, k:k + 1] * m
            ck = sigma[k, 1:, 1:] - np.outer(gain, sigma[k, 0, 1:])
            cov += h[:, k, None, None] * (ck[None] + np.einsum('ti,tj->tij', m, m))
        cov -= np.einsum('ti,tj->tij', out, out)
        return out, cov

    def to_dict(self):
        return dict(priors=self.priors, mu=self.mu, sigma=self.sigma, n_components=self.n_components)

    @classmethod
    def from_dict(cls, d):
        m = cls(int(d['n_components']))
        m.priors, m.mu, m.sigma = np.asarray(d['priors']), np.asarray(d['mu']), np.asarray(d['sigma'])
        return m
