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
