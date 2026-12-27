"""The response contract the front end depends on.

frontend/src/lib/api.ts reads these fields by name. They may gain neighbours,
but a rename or a type change here breaks a page without any build error.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app as webapp


@pytest.fixture
def client(monkeypatch):
    monkeypatch.chdir(ROOT)
    return webapp.app.test_client()


@pytest.fixture
def player(client):
    return client.get('/api/users').get_json()['users'][0]


def test_users_contract(client):
    users = client.get('/api/users').get_json()['users']
    assert len(users) == 12
    for u in users:
        assert isinstance(u['id'], str) and isinstance(u['display'], str)
        assert isinstance(u['taste'], str) and isinstance(u['history_size'], int)
    assert len({u['display'] for u in users}) == len(users)


def test_recommend_contract(client, player):
    body = client.get(f"/api/recommend/{player['id']}").get_json()
    assert body['user_id'] == player['id']
    assert isinstance(body['display'], str)
    assert all(isinstance(h['idx'], int) and isinstance(h['name'], str) for h in body['history'])
    assert len(body['recommendations']) == 10
    for r in body['recommendations']:
        assert isinstance(r['item_idx'], int) and isinstance(r['name'], str)
        assert isinstance(r['genres'], list) and isinstance(r['explanation'], str)
        for f in r['influences']:
            assert isinstance(f['name'], str)
            assert isinstance(f['rank_delta'], int) and isinstance(f['score_delta'], float)


def test_recommendations_exclude_the_library(client, player):
    body = client.get(f"/api/recommend/{player['id']}").get_json()
    owned = {h['idx'] for h in body['history']}
    assert not owned & {r['item_idx'] for r in body['recommendations']}


def test_unknown_player_is_404(client):
    res = client.get('/api/recommend/no-such-player')
    assert res.status_code == 404 and res.get_json()['error']


def test_cold_start_contract(client):
    genres = client.get('/api/cold-start').get_json()['available_genres']
    assert 'Action' in genres
    body = client.get('/api/cold-start', query_string={'genre': 'Action'}).get_json()
    assert body['selected'] == ['Action'] and len(body['games']) == 12
    for g in body['games']:
        assert {'name', 'genres', 'sentiment', 'price'} <= set(g)


def test_results_contract(client):
    r = client.get('/api/results').get_json()
    for split in ('random_split', 'temporal_split'):
        for row in r[split].values():
            for metric in ('NDCG@10', 'MAP@10', 'Recall@10', 'HitRate@10', 'Coverage', 'Gini'):
                mean, ci = row[metric]
                assert isinstance(mean, float) and isinstance(ci, float)
    assert {'Popularity', 'Hybrid', 'BPR'} <= set(r['random_split'])
    assert r['protocol']['full']['NDCG@10'] and r['protocol']['sampled_99']['NDCG@10']
    assert {'lambda', 'NDCG@10', 'miscalibration', 'coverage'} <= set(r['calibration_sweep'][0])
    e = r['explanations']
    assert {'n_checked', 'mean_faithfulness', 'faithfulness_ci'} <= set(e)
    assert {'text', 'target', 'supporters', 'target_idx', 'supporter_idx'} <= set(e['examples'][0])
