"""Save and load everything the server needs, without pickle.

Two files: model.npz holds arrays and is always read with allow_pickle=False,
catalog.json holds the text. Neither can run code when opened, and neither
depends on the scikit-learn or pandas version that trained it. This module
imports only numpy at load time, so the server does not need the training stack.
"""
import os
import json

import numpy as np

ARTIFACT_DIR = 'artifacts'
MODEL_FILE = 'model.npz'
CATALOG_FILE = 'catalog.json'
FORMAT = 1


def _ragged(lists, n):
    """{row: [ints]} as (offsets, flat)."""
    rows = [sorted(set(lists.get(i, ()))) for i in range(n)]
    offsets = np.cumsum([0] + [len(r) for r in rows], dtype=np.int32)
    return offsets, np.array([x for r in rows for x in r], dtype=np.int32)


def save_model(B, topk, prior, liked, known, data, path=ARTIFACT_DIR):
    """Write the item weights, player libraries and catalogue.

    B is stored as its topk strongest weights per game. Pass the same trimmed
    matrix to the evaluation, so what is measured is what is served.
    """
    os.makedirs(path, exist_ok=True)
    n_users, n_items = data.n_users, data.n_items
    rows = np.sort(np.argsort(-np.abs(B), axis=0, kind='stable')[:topk], axis=0)
    liked_at, liked_items = _ragged(liked, n_users)
    known_at, known_items = _ragged(known, n_users)
    np.savez_compressed(
        os.path.join(path, MODEL_FILE), format=np.int32(FORMAT),
        weight_rows=rows.astype(np.int32), weights=np.take_along_axis(B, rows, 0).astype(np.float32),
        prior=np.asarray(prior, dtype=np.float32), user_ids=np.asarray(data.user_ids, dtype=str),
        liked_at=liked_at, liked_items=liked_items, known_at=known_at, known_items=known_items)

    reviews = data.df.groupby('item_idx')['recommend'].agg(['sum', 'size'])
    catalog = []
    for idx, g in data.games.iterrows():
        price = g['price']
        if price is not None and not isinstance(price, str):
            price = None if np.isnan(price) else float(price)
        catalog.append({
            'id': str(g['item_id']),
            'name': g['app_name'] or g['title'] or f'item {idx}',
            'genres': list(g['genres']),
            'sentiment': g['sentiment'] or '',
            'sentiment_score': int(g['sentiment_score']),
            'price': price,
            'liked': int(reviews['sum'].get(idx, 0)),
            'reviews': int(reviews['size'].get(idx, 0)),
        })
    with open(os.path.join(path, CATALOG_FILE), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(catalog, f, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def load_model(path=ARTIFACT_DIR):
    """Read a saved model. Raises FileNotFoundError if train.py has not been run."""
    with np.load(os.path.join(path, MODEL_FILE), allow_pickle=False) as z:
        m = {k: z[k] for k in z.files}
    if int(m.pop('format')) != FORMAT:
        raise ValueError('The model file is from a different version. Run python train.py.')
    with open(os.path.join(path, CATALOG_FILE), encoding='utf-8') as f:
        m['catalog'] = json.load(f)
    n = len(m['prior'])
    if len(m['catalog']) != n:
        raise ValueError('model.npz and catalog.json are from different runs. Run python train.py.')
    B = np.zeros((n, n), dtype=np.float32)
    np.put_along_axis(B, m.pop('weight_rows').astype(np.int64), m.pop('weights'), axis=0)
    m['B'] = B
    return m


PROJECTION_PATH = os.path.join('static', 'embedding.json')


def item_vectors(B, dims=64, seed=42):
    """Low-dimensional game vectors from the served item weights.

    Two games end up close when the model draws on them, and recommends them, in
    similar ways. Rows are scaled to unit length because raw magnitude mostly
    reflects how widely played a game is, which would flatten the map to a line.
    """
    from sklearn.utils.extmath import randomized_svd
    U, S, Vt = randomized_svd(np.asarray(B, dtype=np.float64), n_components=dims, random_state=seed)
    F = np.hstack([U * np.sqrt(S), Vt.T * np.sqrt(S)])
    return F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)


def dump_embedding_projection(item_factors, games_in_use, path=PROJECTION_PATH,
                              n_components=3):
    """Project the served model's game vectors to 3D for the site's hero.

    The hero renders the real catalogue rather than generic particles: points
    that sit near each other are games the model considers similar, so the
    object on screen is the model. Three components rather than two because the
    hero orbits, and structure that overlaps in a flat projection separates once
    you can turn it.
    """
    from sklearn.decomposition import PCA

    F = np.asarray(item_factors, dtype=np.float64)
    xyz = PCA(n_components=n_components, random_state=42).fit_transform(F)

    # PCA piles most items near the centroid, which renders as an opaque blob
    # rather than a field. Spreading radially (r -> r**0.55 about the centre)
    # opens the middle out while preserving each point's direction and its
    # distance ordering, so neighbours on screen are still neighbours in factor
    # space. Done on the full n-sphere so it holds in 3D too.
    xyz = xyz - xyz.mean(axis=0)
    r = np.linalg.norm(xyz, axis=1, keepdims=True)
    unit = xyz / np.maximum(r, 1e-9)
    r_scaled = (r / (np.percentile(r, 99) + 1e-9)) ** 0.55
    xyz = unit * r_scaled
    xyz = np.clip(xyz / (np.percentile(np.abs(xyz), 99) + 1e-9), -1.15, 1.15)

    points = []
    for idx in range(F.shape[0]):
        name = ''
        if idx in games_in_use.index:
            row = games_in_use.loc[idx]
            name = row['app_name'] or row['title'] or ''
        points.append([*(round(float(v), 4) for v in xyz[idx]), name])

    edges, phases = _similarity_graph(F, xyz)

    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({'dims': n_components, 'points': points,
                   'edges': edges, 'phases': phases},
                  f, ensure_ascii=False, separators=(',', ':'))
    return path


def _similarity_graph(F, xyz, k=4, max_len=0.5):
    """The model's own nearest-neighbour graph, filtered so it can be drawn.

    Neighbours are found in the full vector space, so every edge is
    a real statement about what the recommender considers similar. Neighbours the
    projection could not keep close are dropped, since drawing them would show long
    lines across the cloud that mean nothing.

    Returns a flat index array and a per-edge phase, so pulses sweep outward
    through the graph instead of every edge flashing at once.
    """
    from collections import deque
    from sklearn.neighbors import NearestNeighbors

    n = F.shape[0]
    nn = NearestNeighbors(n_neighbors=min(k + 1, n)).fit(F)
    _, idx = nn.kneighbors(F)

    pairs = set()
    for i, row in enumerate(idx):
        for j in row[1:]:                      # row[0] is the point itself
            a, b = (i, int(j)) if i < j else (int(j), i)
            if np.linalg.norm(xyz[a] - xyz[b]) <= max_len:
                pairs.add((a, b))
    pairs = sorted(pairs)

    # Breadth-first depth from a few spread-out seeds. Phase comes from depth, so
    # light appears to propagate through the network rather than blink.
    adj = [[] for _ in range(n)]
    for a, b in pairs:
        adj[a].append(b)
        adj[b].append(a)

    depth = [-1] * n
    seeds = [int(np.argmin(xyz[:, 0])), int(np.argmax(xyz[:, 0])), int(np.argmax(xyz[:, 1]))]
    q = deque()
    for s in seeds:
        if depth[s] == -1:
            depth[s] = 0
            q.append(s)
    while q:
        u = q.popleft()
        for v in adj[u]:
            if depth[v] == -1:
                depth[v] = depth[u] + 1
                q.append(v)

    reached = [d for d in depth if d >= 0]
    span = max(reached) if reached else 1
    flat, phase = [], []
    for a, b in pairs:
        flat.extend((a, b))
        da, db = depth[a], depth[b]
        d = min(x for x in (da, db) if x >= 0) if max(da, db) >= 0 else 0
        # Normalised across the graph's actual depth, times three so several
        # wavefronts travel at once. A fixed modulus left the phases bunched in
        # the first 40% of the cycle, because the graph is only ~10 layers deep.
        phase.append(round(((d / max(span, 1)) * 3.0) % 1.0, 3))

    return flat, phase
