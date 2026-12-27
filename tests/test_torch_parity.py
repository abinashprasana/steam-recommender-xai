"""The PyTorch port is only trustworthy if it agrees with the numpy reference.

These run on a small synthetic dataset with planted structure so they stay fast
enough for the normal test loop. The full-scale parity check against real data
is `python train.py --parity`.
"""
import os
import sys
import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.recommender import BayesianPersonalizedRanking

torch = pytest.importorskip("torch")
from core.recommender_torch import BPRTorch


def planted_csr(n_users=60, n_items=40, seed=0):
    """Two user groups with disjoint item preferences -- recoverable structure."""
    rng = np.random.RandomState(seed)
    rows, cols = [], []
    for u in range(n_users):
        group = u % 2
        pool = range(0, n_items // 2) if group == 0 else range(n_items // 2, n_items)
        for i in rng.choice(list(pool), size=6, replace=False):
            rows.append(u)
            cols.append(i)
    return csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                      shape=(n_users, n_items))


def group_hit_rate(model, csr, n_items, k=10):
    """Share of top-k that lands in the user's own group's item block."""
    n_users = csr.shape[0]
    half = n_items // 2
    total, good = 0, 0
    for u in range(n_users):
        seen = set(csr.indices[csr.indptr[u]:csr.indptr[u + 1]].tolist())
        scores = np.asarray(model.score_all(u), dtype=np.float64).copy()
        scores[list(seen)] = -np.inf
        top = np.argsort(-scores)[:k]
        in_group = [i for i in top if (i < half) == (u % 2 == 0)]
        good += len(in_group)
        total += len(top)
    return good / total


def test_torch_recovers_planted_structure():
    csr = planted_csr()
    m = BPRTorch(60, 40, factors=16, iterations=60, random_state=0).fit(csr, verbose=False)
    assert group_hit_rate(m, csr, 40) > 0.75


def test_torch_and_numpy_agree_on_planted_structure():
    """Both implementations should recover the same structure. They will not be
    numerically identical -- different optimisers, different sampling order -- so
    the assertion is on behaviour, not on weights."""
    csr = planted_csr()

    np_model = BayesianPersonalizedRanking(factors=16, iterations=60, random_state=0).fit(csr)
    pt_model = BPRTorch(60, 40, factors=16, iterations=60, random_state=0).fit(csr, verbose=False)

    np_rate = group_hit_rate(np_model, csr, 40)
    pt_rate = group_hit_rate(pt_model, csr, 40)

    assert abs(np_rate - pt_rate) < 0.20, f"numpy={np_rate:.3f} torch={pt_rate:.3f}"


def test_score_all_shape_and_factor_accessors():
    csr = planted_csr()
    m = BPRTorch(60, 40, factors=16, iterations=5, random_state=0).fit(csr, verbose=False)
    assert m.score_all(0).shape == (40,)
    assert m.user_factors.shape == (60, 16)
    assert m.item_factors.shape == (40, 16)


def test_one_sgd_step_matches_the_reference_gradient():
    """Same loss, same update: a batch of one must move the factors exactly as the
    hand-written gradient does."""
    m = BPRTorch(1, 2, factors=4, learning_rate=0.1, regularization=0.05, random_state=3, optimizer='sgd')
    U, V = m.user_factors.copy(), m.item_factors.copy()
    diff, (ue, ie, je) = m(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
    m.loss(diff, ue, ie, je).backward()
    torch.optim.SGD(m.parameters(), lr=0.1).step()
    g = 1.0 / (1.0 + np.exp(U[0] @ (V[0] - V[1])))
    assert np.allclose(m.user_factors[0], U[0] + 0.1 * (g * (V[0] - V[1]) - 0.05 * U[0]), atol=1e-6)
    assert np.allclose(m.item_factors[0], V[0] + 0.1 * (g * U[0] - 0.05 * V[0]), atol=1e-6)
