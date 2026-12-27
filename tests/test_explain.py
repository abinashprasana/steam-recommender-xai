import os
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.baselines import EASE, Boosted, keep_strongest, popularity
from core.explain import Explainer, render_explanation, retrain_agreement


@pytest.fixture(scope='module')
def world():
    rng = np.random.RandomState(0)
    X = (rng.rand(120, 40) < np.linspace(0.35, 0.05, 40)).astype(np.float32)
    X[:, 0] = np.maximum(X[:, 0], X.sum(1) == 0)
    csr = csr_matrix(X)
    model = EASE(reg=5.0).fit(csr)
    boosted = Boosted(model, csr, 0.05)
    return csr, model, boosted, Explainer(model.B, boosted.prior, [f'g{i}' for i in range(40)])


def liked(csr, u):
    return csr.indices[csr.indptr[u]:csr.indptr[u + 1]].tolist()


def ranking(model, items, hidden, n=5):
    model.base.csr = csr_matrix((np.ones(len(items), np.float32), ([0] * len(items), items)), shape=(1, 40))
    s = model.score_all(0).copy()
    s[hidden] = -np.inf
    return np.argsort(-s, kind='stable')[:n].tolist()


def test_explanations_match_what_the_model_does(world):
    """Every claim is replayed through the model itself, not through explain.py."""
    csr, base, boosted, ex = world
    decided = 0
    for u in range(40):
        items = liked(csr, u)
        recs = ex.recommend(items, items, n=5)
        assert [r['item_idx'] for r in recs] == ranking(boosted, items, items)
        for r in recs:
            cf = r['counterfactual']
            if not cf:
                continue
            decided += 1
            gone = [g['item_idx'] for g in cf['removed']]
            after = ranking(boosted, [i for i in items if i not in gone], items)
            assert r['item_idx'] not in after
            assert cf['replacement']['item_idx'] in after
            assert not set(items) & set(after)
            for one in gone if len(gone) > 1 else []:      # nothing smaller would do
                fewer = [i for i in items if i not in gone or i == one]
                assert r['item_idx'] in ranking(boosted, fewer, items)
    base.csr = csr
    assert decided > 20


def test_sherman_morrison_update_equals_a_full_refit(world):
    csr, _, _, _ = world
    u, items = 3, liked(world[0], 3)
    gone = items[:2]
    X = csr.toarray()
    X[u, gone] = 0
    refit_csr = csr_matrix(X)
    refit = EASE(reg=5.0).fit(refit_csr)
    s = X[u] @ keep_strongest(refit.B, 20) + 0.05 * popularity(refit_csr)
    s[items] = -np.inf
    order = np.argsort(-s)
    claims = [(u, gone, int(t), items) for t in order[:12]]
    assert retrain_agreement(csr, 5.0, 0.05, 20, claims, n=5) == [False] * 5 + [True] * 7


def test_a_player_with_no_history_is_told_it_is_popularity(world):
    recs = world[3].recommend([], [], n=5)
    assert all(r['counterfactual'] is None and r['history_share'] == 0 for r in recs)
    assert 'widely played' in recs[0]['explanation']


def test_text_never_names_deciding_games_it_did_not_find():
    rec = {'name': 'X', 'counterfactual': None, 'history_share': 0.2,
           'influences': [{'name': 'A'}, {'name': 'B'}]}
    text = render_explanation(rec)
    assert 'mainly because it is widely played' in text and 'because you played' not in text


def test_large_libraries_stay_bounded(world):
    assert len(world[3].recommend(list(range(25)), list(range(25)), n=10)) == 10
