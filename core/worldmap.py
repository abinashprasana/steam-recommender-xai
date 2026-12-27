"""The catalogue as a map: one hexagon per game, for the site's 3D scene.

Games are placed by genre and by how the served model treats them, so the map
falls into genre regions. Distance on it means genre. It does not mean "you will
like the neighbours": the games behind a recommendation are usually far away,
which is why the site draws beams and not spreading light.
"""
import json
import os

import numpy as np

from core.persistence import item_vectors
from core.serving import find_giants

MAP_PATH = os.path.join('static', 'map.json')
COVERS_PATH = os.path.join('static', 'covers.json')

# A game belongs to the most telling genre it carries. Action and Indie come last
# because they sit on half the catalogue and say least.
REGIONS = ['Racing', 'Sports', 'Massively Multiplayer', 'Strategy', 'Simulation', 'RPG',
           'Casual', 'Adventure', 'Action', 'Indie', 'Other']


def region_of(genres):
    return next((i for i, g in enumerate(REGIONS) if g in genres), len(REGIONS) - 1)


def land(n, aspect=1.45, seed=4):
    """n connected hex cells (axial q, r) with an irregular coastline."""
    rng = np.random.RandomState(seed)
    reach = int(np.sqrt(n))
    q, r = np.meshgrid(np.arange(-reach * 2, reach * 2 + 1), np.arange(-reach * 2, reach * 2 + 1))
    q, r = q.ravel(), r.ravel()
    x, y = np.sqrt(3) * (q + r / 2) / aspect, 1.5 * r
    angle, dist = np.arctan2(y, x), np.hypot(x, y)
    # A few low waves around the shore make bays and headlands.
    coast = sum(rng.uniform(0.03, 0.09) * np.sin(k * angle + rng.uniform(0, 2 * np.pi)) for k in (2, 3, 5, 7, 11))
    order = np.argsort(dist / (1 + coast), kind='stable')[:n]
    return np.stack([q[order], r[order]], axis=1)


def hex_xy(cells):
    q, r = cells[:, 0], cells[:, 1]
    return np.stack([np.sqrt(3) * (q + r / 2), 1.5 * r], axis=1)


def place(B, genres, seed=0):
    """(cell per game, region per game)."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.manifold import TSNE

    n = len(genres)
    names = sorted({g for gs in genres for g in gs})
    column = {g: c for c, g in enumerate(names)}
    G = np.zeros((n, len(names)))
    for i, gs in enumerate(genres):
        G[i, [column[g] for g in gs]] = 1.0
    G *= np.log(n / np.maximum(G.sum(axis=0), 1))
    G /= np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
    region = np.array([region_of(gs) for gs in genres])
    X = np.hstack([item_vectors(B), 0.8 * G, 0.6 * np.eye(len(REGIONS))[region]])

    flat = TSNE(2, perplexity=30, init='pca', random_state=seed).fit_transform(X)
    cells = land(n)
    scale = lambda P: (P - P.mean(axis=0)) / np.abs(P - P.mean(axis=0)).max(axis=0)
    target = scale(hex_xy(cells))
    cost = ((scale(flat)[:, None] - target[None]) ** 2).sum(axis=-1)
    return cells[linear_sum_assignment(cost)[1]], region


def build_map(B, games, likes, shown, path=MAP_PATH):
    """Write everything the scene needs, one entry per item_idx."""
    cells, region = place(B, games['genres'].tolist())
    missing = set()
    if os.path.exists(COVERS_PATH):
        with open(COVERS_PATH, encoding='utf-8') as f:
            missing = set(json.load(f)['missing'])
    likes = np.asarray(likes).astype(int)
    ids = games['item_id'].astype(str).tolist()
    out = {
        'regions': REGIONS,
        'q': cells[:, 0].tolist(), 'r': cells[:, 1].tolist(), 'region': region.tolist(),
        'likes': likes.tolist(), 'ids': ids,
        'names': [a or t or f'item {i}' for i, (a, t) in enumerate(zip(games['app_name'], games['title']))],
        'giants': find_giants(likes).tolist(),
        'no_cover': [i for i, x in enumerate(ids) if x in missing],
        'shown': shown,
    }
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(out, f, ensure_ascii=False, separators=(',', ':'))
    return out
