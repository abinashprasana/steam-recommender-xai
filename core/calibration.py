"""Calibrated recommendation (Steck, RecSys 2018).

Replaces the ad-hoc framing of fair_recommend / diverse_recommend with the
canonical technique they were informally approximating. The premise: if a user's
history is 70% strategy and 30% racing, their recommendations should be roughly
70/30 too -- not 100% strategy because that is where the model is most confident.

The result this produces is not a single fairness number but a trade-off curve:
accuracy against miscalibration as lambda sweeps from 0 to 1.
"""
import numpy as np

from core.baselines import Scorer


def build_genre_map(games_in_use):
    """{item_idx: [genres]} lookup.

    The greedy re-ranker evaluates ~200 candidates per selected slot, so a pandas
    .loc inside that loop costs hundreds of thousands of lookups per sweep. Built
    once and passed down instead. Accepts an already-built map so callers can hand
    the same dict around.
    """
    if isinstance(games_in_use, dict):
        return games_in_use
    return {idx: (list(g) if isinstance(g, (list, tuple)) else [])
            for idx, g in games_in_use['genres'].items()}


def item_genre_distribution(genres):
    """p(g|i) -- uniform over the genres an item carries."""
    if not genres:
        return {}
    w = 1.0 / len(genres)
    return {g: w for g in genres}


def _normalise(dist):
    """Rescale to sum to 1.

    Normalising by the accumulated mass rather than the item count matters:
    a game with an empty genres list contributes nothing but would still inflate
    the denominator, leaving p and q summing to less than 1. KL between two
    sub-normalised distributions can come out negative, which is meaningless as a
    miscalibration score.
    """
    total = sum(dist.values())
    if total <= 0:
        return {}
    return {g: v / total for g, v in dist.items()}


def user_genre_distribution(item_indices, games_in_use):
    """p(g|u) -- the genre mix of a user's interaction history."""
    gmap = build_genre_map(games_in_use)
    dist = {}
    for idx in item_indices:
        for g, w in item_genre_distribution(gmap.get(idx, [])).items():
            dist[g] = dist.get(g, 0.0) + w
    return _normalise(dist)


def list_genre_distribution(item_indices, games_in_use, weights=None):
    """q(g|I) -- the genre mix of a recommendation list."""
    gmap = build_genre_map(games_in_use)
    dist = {}
    for pos, idx in enumerate(item_indices):
        w = 1.0 if weights is None else float(weights[pos])
        for g, gw in item_genre_distribution(gmap.get(idx, [])).items():
            dist[g] = dist.get(g, 0.0) + gw * w
    return _normalise(dist)


def kl_miscalibration(p, q, alpha=0.01):
    """C(p, q) = KL(p || q~), with q~ = (1-alpha)q + alpha*p.

    The smoothing is Steck's: without it a genre the user likes but the list omits
    sends the divergence to infinity, which makes the objective unusable.
    """
    if not p:
        return 0.0
    total = 0.0
    for g, pg in p.items():
        if pg <= 0:
            continue
        qg = (1 - alpha) * q.get(g, 0.0) + alpha * pg
        if qg <= 0:
            continue
        total += pg * np.log2(pg / qg)
    return float(total)


def genre_matrix(games_in_use):
    """(games, genres) array of p(g|i). Accepts an already-built matrix."""
    if isinstance(games_in_use, np.ndarray):
        return games_in_use
    gmap = build_genre_map(games_in_use)
    genres = {g: c for c, g in enumerate(sorted({g for gs in gmap.values() for g in gs}))}
    M = np.zeros((max(gmap) + 1, len(genres)))
    for idx, gs in gmap.items():
        for g in gs:
            M[idx, genres[g]] = 1.0 / len(gs)
    return M


def calibrated_rerank(scores, user_history, games_in_use, n=10, lam=0.5,
                      candidate_pool=200, exclude=None, alpha=0.01):
    """Greedily build a list maximising (1-lam)*relevance - lam*miscalibration.

    Steck's argument for post-hoc re-ranking: models trained pointwise or pairwise
    cannot fold calibration into training, so it belongs in a re-ranking step.
    lam=0 reduces to pure relevance; lam=1 optimises calibration alone.
    """
    scores = np.asarray(scores, dtype=np.float64).copy()
    if exclude:
        scores[list(exclude)] = -np.inf

    M = genre_matrix(games_in_use)
    p = M[list(user_history)].sum(axis=0)
    ranked = np.argsort(-scores, kind='stable')
    if p.sum() <= 0:
        return ranked[:n].tolist()
    p = p / p.sum()
    has = p > 0
    p = p[has]

    finite = scores[np.isfinite(scores)]
    pool = ranked[:min(candidate_pool, len(finite))]
    rel = (scores[pool] - finite.min()) / ((finite.max() - finite.min()) or 1.0)
    item, mass = M[pool][:, has], M[pool].sum(axis=1)

    selected = []
    free = np.ones(len(pool), dtype=bool)
    so_far, so_far_mass, so_far_rel = np.zeros(len(p)), 0.0, 0.0
    for _ in range(min(n, len(pool))):
        total = so_far_mass + mass
        q = (so_far + item) / np.where(total > 0, total, 1.0)[:, None]
        kl = (p * np.log2(p / ((1 - alpha) * q + alpha * p))).sum(axis=1)
        gain = (1 - lam) * (so_far_rel + rel) - lam * kl
        c = int(np.argmax(np.where(free, gain, -np.inf)))
        selected.append(int(pool[c]))
        free[c] = False
        so_far, so_far_mass, so_far_rel = so_far + item[c], so_far_mass + mass[c], so_far_rel + rel[c]
    return selected


class CalibratedRecommender(Scorer):
    """Wraps any scorer so calibrated lists flow through the standard harness.

    Scores are positions, so ranking by them reproduces the calibrated list, so accuracy and calibration are measured on the same
    footing as every other model rather than in a separate ad-hoc script.
    """

    def __init__(self, base, games_in_use, train_by_user, n_items, lam=0.5, n=10,
                 known=None):
        self.base = base
        self.genres = genre_matrix(games_in_use)
        self.train_by_user = train_by_user
        self.n_items = n_items
        self.lam = lam
        self.n = n
        self.known = known or train_by_user

    def score_users(self, users):
        return np.stack([self._score(u, raw) for u, raw in zip(users, self.base.score_users(users))])

    def _score(self, user_idx, raw):
        history = self.train_by_user.get(user_idx, [])
        known = self.known.get(user_idx, history)
        order = calibrated_rerank(raw, history, self.genres,
                                  n=self.n, lam=self.lam, exclude=set(known))
        out = np.full(self.n_items, -np.inf)
        for rank, item in enumerate(order):
            out[item] = float(len(order) - rank)
        return out
