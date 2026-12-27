"""Choose every model's settings on validation data.

    python -m core.tuning

Writes tuned.json, which train.py reads. Baselines are searched as thoroughly as
the model being shipped: Dacrema et al. (RecSys 2019) and Rendle et al. (RecSys
2022) both trace misleading comparisons to baselines nobody tuned.

Each model gets one configuration for both splits, because only one can be served.
"""
import json

import numpy as np
from joblib import Parallel, delayed

from core.baselines import EASE, Boosted, ItemKNN, PopularityRecommender, build_csr
from core.data import items_by_user, load_dataset, make_split, make_temporal_split
from core.evaluation import evaluate_users, paired_bootstrap, spread
from core.recommender import ContentRecommender, HybridRecommender

TUNED_PATH = 'tuned.json'
SPLIT_SEEDS = [101, 202, 303]
METRIC = 'NDCG@10'

BOOSTS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.1, 0.3]
EASE_GRID = [50.0, 100.0, 200.0, 400.0, 800.0]
KNN_GRID = [0.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
ALPHAS = [0.5, 0.7, 0.8, 0.9, 0.95]
BPR_BOOSTS = [0.0, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
BPR_GRID = [dict(optimizer=o, learning_rate=lr, regularization=reg, factors=64)
            for o, rates, regs in (('sgd', (0.02, 0.05, 0.1), (0.003, 0.01, 0.03, 0.1, 0.2)),
                                   ('adam', (0.0005, 0.001, 0.002, 0.005, 0.01), (0.003, 0.01, 0.03, 0.1, 0.2, 0.4, 0.8)))
            for lr in rates for reg in regs]


class Fold:
    """What a model may learn from, and the held-out games it is scored on."""

    def __init__(self, data, fit_df, target_df):
        self.n_items = data.n_items
        self.csr = build_csr(fit_df, data.n_users, data.n_items)
        self.known = items_by_user(fit_df)
        self.relevant = items_by_user(target_df, positive_only=True)
        self.users = sorted(self.relevant)

    def evaluate(self, model, **kw):
        return evaluate_users(model, self.users, self.relevant, self.known, self.n_items, **kw)

    def ndcg(self, model):
        return self.evaluate(model)[0][METRIC]


def validation_folds(data):
    """[random x 3, temporal]. The test parts are dropped here and never scored."""
    splits = [make_split(data.df, seed) for seed in SPLIT_SEEDS] + [make_temporal_split(data.df)]
    return [Fold(data, train, val) for train, val, _ in splits]


def relative(scores, pop):
    """Mean gain over popularity, giving the two kinds of split equal weight."""
    gains = [s / p for s, p in zip(scores, pop)]
    return float((np.mean(gains[:-1]) + gains[-1]) / 2)


def pick_boost(rows):
    """The most varied boost that costs no accuracy.

    A row qualifies if it is significantly above popularity on the random split
    and not significantly below it on the temporal one. With no qualifying row,
    the most accurate wins and the caller is told so.
    """
    ok = [r for r in rows if r['random']['lo'] > 0 and r['temporal']['hi'] >= 0]
    if ok:
        return max(ok, key=lambda r: r['coverage']), True
    return max(rows, key=lambda r: r['score']), False


def fit_bpr(csr, cfg, seed=42):
    import torch
    from core.recommender_torch import BPRTorch
    torch.set_num_threads(2)
    return BPRTorch(*csr.shape, random_state=seed, **cfg).fit(csr, verbose=False)


def _bpr_scores(folds, cfg):
    return [float(f.ndcg(fit_bpr(f.csr, cfg)).mean()) for f in folds]


def tune(data, jobs=3):
    folds = validation_folds(data)
    pop_users = [f.ndcg(PopularityRecommender().fit(f.csr)) for f in folds]
    pop = [float(p.mean()) for p in pop_users]
    print('popularity', np.round(pop, 4))
    out = {'validation_popularity': pop}

    def sweep(name, make, grid):
        """Best grid value with its best boost, plus per-boost detail for it."""
        best = None
        for value in grid:
            models = [make(value).fit(f.csr) for f in folds]
            rows = []
            for w in BOOSTS:
                evals = [f.evaluate(Boosted(m, f.csr, w)) for f, m in zip(folds, models)]
                per_user = [e[0][METRIC] for e in evals]
                rows.append({'boost': w, 'value': value, 'per_user': per_user,
                             'ndcg': [float(p.mean()) for p in per_user],
                             'coverage': float(np.mean([spread(c)['Coverage'] for _, c in evals]))})
                rows[-1]['score'] = relative(rows[-1]['ndcg'], pop)
            top = max(rows, key=lambda r: r['score'])
            print(f"  {name} {value:g}: best boost {top['boost']} score {top['score']:.4f}", flush=True)
            if best is None or top['score'] > max(r['score'] for r in best):
                best = rows
        return best

    knn = max(sweep('ItemKNN', lambda v: ItemKNN(shrink=v), KNN_GRID), key=lambda r: r['score'])
    out['ItemKNN'] = {'shrink': knn['value'], 'boost': knn['boost']}

    rows = sweep('EASE', EASE, EASE_GRID)
    for r in rows:
        diffs = [a - b for a, b in zip(r.pop('per_user'), pop_users)]
        r['random'] = paired_bootstrap(np.mean(diffs[:-1], axis=0))   # every player is in all three
        r['temporal'] = paired_bootstrap(diffs[-1])
        print(f"  EASE boost {r['boost']}: random {r['random']['diff']:+.4f} "
              f"[{r['random']['lo']:+.4f}, {r['random']['hi']:+.4f}]  temporal {r['temporal']['diff']:+.4f} "
              f"[{r['temporal']['lo']:+.4f}, {r['temporal']['hi']:+.4f}]  coverage {r['coverage']:.3f}")
    live, met = pick_boost(rows)
    out['EASE'] = {'reg': live['value'], 'boost': live['boost'], 'rule_met': met}
    out['boost_sweep'] = [{k: v for k, v in r.items() if k != 'value'} for r in rows]

    # BPR is the slow one, so it searches one random fold plus the temporal one.
    pair, pair_pop = [folds[0], folds[-1]], [pop[0], pop[-1]]
    pool = Parallel(n_jobs=jobs)
    scored = list(zip(BPR_GRID, pool(delayed(_bpr_scores)(pair, c) for c in BPR_GRID)))
    best_of = lambda: max(scored, key=lambda t: relative(t[1], pair_pop))
    leaders = sorted(scored, key=lambda t: -relative(t[1], pair_pop))[:3]
    more = [{**cfg, 'factors': d} for cfg, _ in leaders for d in (16, 32, 128)]
    scored += zip(more, pool(delayed(_bpr_scores)(pair, c) for c in more))
    for cfg, s in sorted(scored, key=lambda t: -relative(t[1], pair_pop))[:6]:
        print('  BPR', cfg, np.round(s, 4))
    out['BPR'] = best_of()[0]

    bprs = [fit_bpr(f.csr, out['BPR']) for f in pair]
    contents = [ContentRecommender(data.item_feat_df).fit(f.csr) for f in pair]
    score = lambda models: relative([float(f.ndcg(m).mean()) for f, m in zip(pair, models)], pair_pop)
    out['Hybrid'] = {'alpha': max(ALPHAS, key=lambda a: score(
        [HybridRecommender(b, c, a) for b, c in zip(bprs, contents)]))}
    # Same help EASE gets, so the comparison between the two is a fair one.
    out['BPR_boost'] = max(BPR_BOOSTS, key=lambda w: score(
        [Boosted(b, f.csr, w) for b, f in zip(bprs, pair)]))
    return out


if __name__ == '__main__':
    tuned = tune(load_dataset())
    with open(TUNED_PATH, 'w', encoding='utf-8') as f:
        json.dump(tuned, f, indent=2)
    print(json.dumps({k: v for k, v in tuned.items() if k != 'boost_sweep'}, indent=2))
