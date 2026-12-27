import numpy as np
from tqdm import tqdm

from core.baselines import Scorer


class BayesianPersonalizedRanking(Scorer):
    def __init__(self, factors=64, learning_rate=0.01,
                 regularization=0.01, iterations=50, random_state=42):
        self.random_state = random_state
        self.factors = factors
        self.lr = learning_rate
        self.reg = regularization
        self.iterations = iterations
        self.user_factors = None
        self.item_factors = None

    def fit(self, csr):
        rng = np.random.RandomState(self.random_state)
        n_users, n_items = csr.shape

        self.user_factors = (rng.randn(n_users, self.factors) * 0.01).astype(np.float32)
        self.item_factors = (rng.randn(n_items, self.factors) * 0.01).astype(np.float32)

        user_pos = [set(csr.indices[csr.indptr[u]:csr.indptr[u+1]])
                    for u in range(n_users)]
        active = [u for u in range(n_users) if user_pos[u]]

        for _ in tqdm(range(self.iterations), desc="BPR", disable=None):
            sampled = rng.choice(active, size=len(active) * 10)
            for u in sampled:
                pos = user_pos[u]
                i = rng.choice(list(pos))
                j = rng.randint(0, n_items)
                while j in pos:
                    j = rng.randint(0, n_items)

                uf, ii, ij = self.user_factors[u], self.item_factors[i], self.item_factors[j]
                x = float(uf @ ii - uf @ ij)
                g = 1.0 - 1.0 / (1.0 + np.exp(-x))

                uf0, ii0, ij0 = uf.copy(), ii.copy(), ij.copy()
                self.user_factors[u] += self.lr * (g * (ii0 - ij0) - self.reg * uf0)
                self.item_factors[i] += self.lr * (g * uf0 - self.reg * ii0)
                self.item_factors[j] += self.lr * (-g * uf0 - self.reg * ij0)
        return self

    def score_users(self, users):
        return self.user_factors[users] @ self.item_factors.T


def norm_rows(S):
    """Scale each player's scores to 0..1 so two models can be blended."""
    lo = S.min(axis=1, keepdims=True)
    hi = S.max(axis=1, keepdims=True)
    return (S - lo) / (hi - lo + 1e-9)


class ContentRecommender(Scorer):
    """Cosine similarity between a player's whole library and each game's attributes."""

    def __init__(self, item_feat_df):
        F = item_feat_df.values.astype(np.float32)
        F = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-9)
        self.F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-9)

    def fit(self, csr):
        self.csr = csr.tocsr()
        return self

    def score_users(self, users):
        return np.asarray(self.csr[users] @ self.F) @ self.F.T


class HybridRecommender(Scorer):
    """Blend of collaborative and content scores; alpha is the collaborative share."""

    def __init__(self, bpr, content, alpha=0.7):
        self.bpr = bpr
        self.content = content
        self.alpha = alpha

    def score_users(self, users):
        return (self.alpha * norm_rows(self.bpr.score_users(users))
                + (1 - self.alpha) * norm_rows(self.content.score_users(users)))
