import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.baselines import keep_strongest
from core.persistence import load_model, save_model
from core.serving import Recommender


@pytest.fixture
def saved(tmp_path):
    rng = np.random.RandomState(0)
    n = 30
    B = rng.randn(n, n).astype(np.float32)
    np.fill_diagonal(B, 0)
    B = keep_strongest(B, 8)
    games = pd.DataFrame({
        'item_id': [str(100 + i) for i in range(n)], 'app_name': [f'Game {i}' for i in range(n)], 'title': '',
        'genres': [['A', 'B & C'] if i % 2 else ['A'] for i in range(n)], 'sentiment': 'Mixed',
        'sentiment_score': 2, 'price': [None, float('nan'), 'Free'] + [9.99] * (n - 3)})
    liked = {0: [1, 2, 3], 1: [4]}
    known = {0: [1, 2, 3, 5], 1: [4]}
    df = pd.DataFrame([(u, i, int(i in liked[u])) for u in known for i in known[u]],
                      columns=['user_idx', 'item_idx', 'recommend'])
    data = SimpleNamespace(n_users=2, n_items=n, user_ids=np.array(['a', 'b']), games=games, df=df)
    prior = np.linspace(0, 0.1, n)
    save_model(B, 8, prior, liked, known, data, str(tmp_path))
    return tmp_path, B, prior


def test_round_trip_without_pickle(saved):
    path, B, prior = saved
    assert sorted(os.listdir(path)) == ['catalog.json', 'model.npz']
    m = load_model(str(path))
    assert np.array_equal(m['B'], B)
    assert np.allclose(m['prior'], prior)
    assert [g['price'] for g in m['catalog'][:4]] == [None, None, 'Free', 9.99]


def test_disliked_games_are_hidden_but_not_used_as_reasons(saved):
    body = Recommender(load_model(str(saved[0]))).for_player('a', 10)
    assert [h['idx'] for h in body['history']] == [1, 2, 3, 5]
    for r in body['recommendations']:
        assert r['item_idx'] != 5
        assert all(f['item_idx'] != 5 for f in r['influences'])


def test_mismatched_files_are_refused(saved):
    path = saved[0]
    (path / 'catalog.json').write_text('[]')
    with pytest.raises(ValueError, match='different runs'):
        load_model(str(path))
