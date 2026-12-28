"""The response contract the front end depends on.

frontend/src/lib/api.ts reads these fields by name. They may gain neighbours,
but a rename or a type change here breaks a page without any build error.
"""
import gzip
import os
import subprocess
import sys
import threading
import time

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import app as webapp


@pytest.fixture
def client():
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


def test_simultaneous_first_requests_all_succeed(monkeypatch):
    monkeypatch.setattr(webapp, '_recommender', None)
    gate, codes = threading.Barrier(4), []

    def hit():
        gate.wait()
        codes.append(webapp.app.test_client().get('/api/users').status_code)

    threads = [threading.Thread(target=hit) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert codes == [200] * 4


def test_missing_model_is_reported_and_retried(client, monkeypatch, tmp_path):
    monkeypatch.setattr(webapp, '_recommender', None)
    with monkeypatch.context() as m:
        m.setattr(webapp, 'ARTIFACTS', str(tmp_path))
        res = client.get('/api/users')
        assert res.status_code == 503 and 'train.py' in res.get_json()['error']
    assert client.get('/api/users').status_code == 200


@pytest.mark.parametrize('n, status, count', [('abc', 400, 0), ('1.5', 400, 0), ('', 400, 0),
                                              ('0', 200, 1), ('3', 200, 3), ('999', 200, 20)])
def test_count_is_validated(client, player, n, status, count):
    res = client.get(f"/api/recommend/{player['id']}?n={n}")
    assert res.status_code == status
    assert len(res.get_json().get('recommendations', [])) == count


def test_unknown_player_text_is_not_echoed(client):
    res = client.get('/api/recommend/%3Cimg%20src=x%20onerror=alert(1)%3E')
    assert res.status_code == 404 and b'img' not in res.data


def test_every_listed_genre_returns_games(client):
    genres = client.get('/api/cold-start').get_json()['available_genres']
    assert 'Animation & Modeling' in genres
    for g in genres:
        games = client.get('/api/cold-start', query_string={'genre': g}).get_json()['games']
        assert games and all(g in x['genres'] for x in games)


def test_cold_start_puts_games_matching_every_genre_first(client):
    games = client.get('/api/cold-start?genre=RPG&genre=Strategy').get_json()['games']
    assert {'RPG', 'Strategy'} <= set(games[0]['genres'])


def test_recommend_from_picked_games(client):
    found = client.get('/api/games?q=portal').get_json()['games']
    assert found[0]['name'].lower().startswith('portal')
    picks = [g['item_idx'] for g in found[:2]]
    body = client.post('/api/recommend', json={'items': picks, 'n': 5}).get_json()
    assert len(body['recommendations']) == 5
    assert {h['idx'] for h in body['history']} == set(picks)
    assert not set(picks) & {r['item_idx'] for r in body['recommendations']}
    assert body['recommendations'][0]['steam_url'].startswith('https://store.steampowered.com/app/')


@pytest.mark.parametrize('payload', [None, [], {}, {'items': []}, {'items': [0] * 51}, {'items': ['0']},
                                     {'items': [-1]}, {'items': [10 ** 9]}, {'items': [True]},
                                     {'items': [1.0]}, {'items': [1], 'n': 'x'}, {'items': [1], 'n': None}])
def test_bad_picks_are_400(client, payload):
    res = client.post('/api/recommend', json=payload)
    assert res.status_code == 400 and res.get_json()['error']


def test_unknown_endpoint_is_json_not_the_page(client):
    res = client.get('/api/nope')
    assert res.status_code == 404 and res.is_json


def test_text_is_compressed_and_revalidated(client):
    plain = client.get('/static/map.json')
    packed = client.get('/static/map.json', headers={'Accept-Encoding': 'gzip'})
    assert packed.headers['Content-Encoding'] == 'gzip' and 'Accept-Encoding' in packed.headers['Vary']
    assert gzip.decompress(packed.data) == plain.data
    again = client.get('/static/map.json', headers={'Accept-Encoding': 'gzip',
                                                          'If-None-Match': packed.headers['ETag']})
    assert again.status_code == 304 and not again.data


def test_images_and_fonts_are_labelled_on_every_python(client, tmp_path, monkeypatch):
    monkeypatch.setattr(webapp, 'DIST_DIR', str(tmp_path))
    for name, kind in (('a.webp', 'image/webp'), ('a.woff2', 'font/woff2')):
        (tmp_path / name).write_bytes(b'x')
        assert client.get('/' + name).mimetype == kind


def test_paths_cannot_leave_the_static_folders(client):
    for path in ('/static/../app.py', '/static/%2e%2e/app.py', '/..%2fapp.py', '/..%5capp.py'):
        assert b'load_model' not in client.get(path).data


def test_recommendations_are_fast(client):
    for p in client.get('/api/users').get_json()['users']:
        t = time.perf_counter()
        client.get(f"/api/recommend/{p['id']}")
        assert time.perf_counter() - t < 0.5      # target is 50 ms; this only catches a regression


def test_server_does_not_import_the_training_stack():
    code = "import sys, app; app.get_recommender(); print(sorted({'pandas','scipy','sklearn','torch','joblib'} & set(sys.modules)))"
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == '[]'


def picks_of(client, *names):
    return [client.get('/api/games', query_string={'q': n}).get_json()['games'][0]['item_idx'] for n in names]


def test_split_lists_the_giants_apart(client):
    giants = webapp.get_recommender().giants
    items = picks_of(client, 'Portal 2', 'Terraria', 'FTL')
    body = client.post('/api/recommend', json={'items': items, 'giants': 'split'}).get_json()
    assert len(body['recommendations']) == 10 and len(body['giants']) == 3
    assert not giants & {r['item_idx'] for r in body['recommendations']}
    assert {r['item_idx'] for r in body['giants']} <= giants
    for r in body['recommendations']:
        if r['counterfactual']:
            assert r['counterfactual']['replacement']['item_idx'] not in giants


def test_putting_a_game_out_matches_its_explanation(client):
    """What the card promises is what a visitor sees when they switch the game off."""
    items = picks_of(client, 'Portal 2', 'Terraria', 'FTL', 'Stardew')
    ask = lambda on, hidden: client.post('/api/recommend', json={
        'items': on, 'hidden': hidden, 'giants': 'split'}).get_json()['recommendations']
    checked = 0
    for r in ask(items, []):
        gone = [g['item_idx'] for g in (r['counterfactual'] or {'removed': []})['removed']]
        if not gone or len(gone) == len(items):
            continue
        after = {x['item_idx'] for x in ask([i for i in items if i not in gone], gone)}
        assert r['item_idx'] not in after
        assert r['counterfactual']['replacement']['item_idx'] in after
        assert not set(gone) & after
        checked += 1
    assert checked


def test_support_is_the_models_own_weight(client):
    rec = webapp.get_recommender()
    items = picks_of(client, 'Portal 2', 'Terraria')
    for r in client.post('/api/recommend', json={'items': items}).get_json()['recommendations']:
        for s in r['support']:
            assert s['item_idx'] in items
            assert s['weight'] == pytest.approx(float(rec.explainer.B[s['item_idx'], r['item_idx']]))


@pytest.mark.parametrize('extra', [{'giants': 'x'}, {'giants': None}, {'hidden': 'a'}, {'hidden': [-1]},
                                   {'hidden': [0] * 51}])
def test_bad_options_are_400(client, extra):
    assert client.post('/api/recommend', json={'items': [1], **extra}).status_code == 400
