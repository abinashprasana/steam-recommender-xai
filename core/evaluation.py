"""One evaluation harness that every model passes through.

The flaw this replaces: train.py printed "Evaluating hybrid recommender" while the
scoring loop called bpr.score_all() directly, so the reported NDCG/MAP described
plain BPR and the hybrid was never measured for ranking accuracy at all. Any model
exposing score_all(user_idx) now goes through the same code path, so the numbers
in the results table always describe the model named beside them.
"""
import numpy as np


def dcg(gains):
    return sum(g / np.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked_items, relevant, k=10):
    """NDCG@k with the ideal ranking defined by how many relevant items exist.

    The previous implementation built IDCG by sorting the retrieved hit vector,
    so a user with 5 relevant items of which the model surfaced 1 was scored
    against an ideal of "1 hit", not "5 hits". That inflates the metric whenever
    recall is incomplete -- which is most of the time.
    """
    if not relevant:
        return 0.0
    hits = [1.0 if r in relevant else 0.0 for r in ranked_items[:k]]
    ideal = [1.0] * min(len(relevant), k)
    idcg = dcg(ideal)
    return dcg(hits) / idcg if idcg > 0 else 0.0


def map_at_k(ranked_items, relevant, k=10):
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for i, r in enumerate(ranked_items[:k]):
        if r in relevant:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(relevant), k)


def recall_at_k(ranked_items, relevant, k=10):
    if not relevant:
        return 0.0
    return len(set(ranked_items[:k]) & relevant) / len(relevant)


def hit_rate_at_k(ranked_items, relevant, k=10):
    if not relevant:
        return 0.0
    return 1.0 if set(ranked_items[:k]) & relevant else 0.0


def coverage(all_recommended, n_items):
    """Share of the catalogue that appears in anyone's top-k."""
    return len(all_recommended) / n_items if n_items else 0.0


def gini(counts, n_items):
    """Concentration of recommendations across items. 0 = uniform, 1 = one item.

    Reported alongside accuracy because a model can score well while serving the
    same handful of blockbusters to everybody.
    """
    x = np.zeros(n_items, dtype=np.float64)
    for item, c in counts.items():
        if 0 <= item < n_items:
            x[item] = c
    if x.sum() == 0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    index = np.arange(1, n + 1)
    return float((2 * (index * x).sum()) / (n * x.sum()) - (n + 1) / n)


def _discounts(k):
    return 1.0 / np.log2(np.arange(2, k + 2))


def rank_metrics(hits, n_relevant):
    """Per-user metrics from a (users, k) hit matrix. Agrees with the scalar
    functions above, which stay as the readable definition."""
    k = hits.shape[1]
    disc = _discounts(k)
    ideal = np.cumsum(disc)[np.minimum(n_relevant, k) - 1]
    precision = np.cumsum(hits, axis=1) / np.arange(1, k + 1)
    return {
        f'NDCG@{k}': hits @ disc / ideal,
        f'MAP@{k}': (precision * hits).sum(axis=1) / np.minimum(n_relevant, k),
        f'Recall@{k}': hits.sum(axis=1) / n_relevant,
        f'HitRate@{k}': (hits.sum(axis=1) > 0).astype(np.float64),
    }


def top_k(scores, k):
    """Best k columns per row, best first. Ties break by index, so runs repeat."""
    part = np.sort(np.argpartition(-scores, k - 1, axis=1)[:, :k], axis=1)
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind='stable')
    return np.take_along_axis(part, order, 1)


def evaluate_users(model, users, relevant, known, n_items, k=10, mode='full',
                   n_negatives=99, seed=42, batch=1000):
    """Score every listed user. Returns ({metric: per-user array}, counts per game).

    mode='full'    -- rank the entire catalogue with already-known games masked.
    mode='sampled' -- rank relevant games against n_negatives random ones. Kept
                      only so the optimism of that protocol can be measured.
    """
    rng = np.random.RandomState(seed)
    parts, counts = [], np.zeros(n_items, dtype=np.int64)
    for start in range(0, len(users), batch):
        chunk = users[start:start + batch]
        S = np.array(model.score_users(chunk), dtype=np.float64)
        R = np.zeros(S.shape, dtype=bool)
        for row, u in enumerate(chunk):
            R[row, list(relevant[u])] = True
            seen = list(known.get(u, ()))
            S[row, seen] = -np.inf
            if mode == 'sampled':
                free = np.ones(n_items, dtype=bool)
                free[seen] = False
                free[R[row]] = False
                keep = rng.choice(np.flatnonzero(free), size=n_negatives, replace=False)
                free[keep] = False
                S[row, free] = -np.inf
        top = top_k(S, k)
        parts.append(rank_metrics(np.take_along_axis(R, top, 1).astype(np.float64), R.sum(axis=1)))
        counts += np.bincount(top.ravel(), minlength=n_items)
    return {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}, counts


def spread(counts):
    n = len(counts)
    return {'Coverage': coverage(np.flatnonzero(counts), n),
            'Gini': gini({i: c for i, c in enumerate(counts) if c}, n)}


def mean_ci(values):
    """Mean with a 95% interval across players (or explanations)."""
    a = np.asarray(values, dtype=np.float64)
    if len(a) < 2:
        return (float(a.mean()) if len(a) else 0.0), 0.0
    return float(a.mean()), float(1.96 * a.std(ddof=1) / np.sqrt(len(a)))


def paired_bootstrap(diff, n_boot=5000, seed=0):
    """Mean per-player difference between two models, with its 95% interval and a
    two-sided p-value. Resamples players, so both models see the same draw.

    Ihemelandu and Ekstrand (SIGIR 2023) found the bootstrap and t-test keep
    their error rate at this sample size where Wilcoxon and sign tests do not.
    """
    d = np.asarray(diff, dtype=np.float64)
    rng = np.random.RandomState(seed)
    means = np.concatenate([d[rng.randint(len(d), size=(250, len(d)))].mean(axis=1)
                            for _ in range(n_boot // 250)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return {'diff': float(d.mean()), 'lo': float(lo), 'hi': float(hi),
            'p': float(min(1.0, 2 * max(tail, 1 / len(means))))}


def holm(pvalues):
    """Holm step-down adjustment for testing several models against one baseline."""
    p = np.asarray(pvalues, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out.tolist()
