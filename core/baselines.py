"""Models that need no iterative training, and the interface every model shares.

A model scores a batch of users with score_users(users) -> (len(users), n_items).
That is all the evaluation harness, the re-rankers and the explainer rely on.
"""
import numpy as np
from scipy.sparse import csr_matrix


def build_csr(train_df, n_users, n_items):
    """Binary user-item matrix of the positive reviews in a training split."""
    pos = train_df[train_df['recommend'] == 1]
    return csr_matrix(
        (np.ones(len(pos), dtype=np.float32),
         (pos['user_idx'].values, pos['item_idx'].values)),
        shape=(n_users, n_items)
    )


def popularity(csr):
    """Positive reviews per game, scaled so the most popular game is 1."""
    counts = np.asarray(csr.sum(axis=0)).ravel().astype(np.float32)
    return counts / max(counts.max(), 1.0)


class Scorer:
    def score_users(self, users):
        raise NotImplementedError

    def score_all(self, user_idx):
        return self.score_users([user_idx])[0]


class PopularityRecommender(Scorer):
    """Recommends the globally most-reviewed games, identically for everyone.

    The single most important baseline: a personalised model that cannot beat it
    is not delivering personalisation, whatever its absolute NDCG looks like.
    """

    def fit(self, csr):
        self.scores = popularity(csr)
        return self

    def score_users(self, users):
        return np.tile(self.scores, (len(users), 1))


class ItemModel(Scorer):
    """Scores a player as the sum of item weights over the games they like."""

    csr = None
    B = None

    def score_users(self, users):
        return np.asarray(self.csr[users] @ self.B)


class ItemKNN(ItemModel):
    """Item-item collaborative filtering by shrunk cosine over co-occurrence.

    Shrinkage discounts similarities that rest on only a few shared players,
    which is most of them at this density.
    """

    def __init__(self, topk=200, shrink=0.0):
        self.topk = topk
        self.shrink = shrink

    def fit(self, csr):
        self.csr = csr.tocsr()
        G = (self.csr.T @ self.csr).toarray().astype(np.float32)
        norms = np.sqrt(np.diag(G))
        sim = G / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)
        self.B = keep_strongest(sim, self.topk) if self.topk else sim
        return self


class EASE(ItemModel):
    """Embarrassingly Shallow Autoencoder (Steck, WWW 2019).

    Closed-form item-item linear model: one matrix inverse, one hyperparameter.
    """

    def __init__(self, reg=250.0):
        self.reg = reg

    def fit(self, csr):
        self.csr = csr.tocsr()
        G = (self.csr.T @ self.csr).toarray().astype(np.float64)
        idx = np.diag_indices(G.shape[0])
        G[idx] += self.reg
        P = np.linalg.inv(G)
        B = -P / np.diag(P)[None, :]
        B[idx] = 0.0
        self.B = B.astype(np.float32)
        return self


def keep_strongest(B, k):
    """Zero all but the k largest-magnitude weights feeding each target game."""
    if k >= B.shape[0]:
        return B
    size = np.abs(B)
    cut = np.partition(size, -k, axis=0)[-k]
    return np.where(size >= cut, B, 0.0).astype(B.dtype)


class Boosted(Scorer):
    """Any scorer plus a small popularity term.

    On data this sparse a player's few games often say little, and popularity is
    the best remaining evidence. It is also what a player with no history gets.
    """

    def __init__(self, base, csr, weight):
        self.base = base
        self.weight = weight
        self.prior = weight * popularity(csr)

    def score_users(self, users):
        return self.base.score_users(users) + self.prior
