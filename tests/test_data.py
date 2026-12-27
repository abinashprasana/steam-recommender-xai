import hashlib
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import data
from core.data import clean_interactions, make_split, make_temporal_split


def reviews(n_users=40, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for u in range(n_users):
        for i in rng.choice(60, size=rng.randint(4, 25), replace=False):
            rows.append((f'u{u}', f'i{i}', int(rng.rand() < 0.85),
                         pd.Timestamp('2015-01-01') + pd.Timedelta(days=int(rng.randint(600)))))
    df = pd.DataFrame(rows, columns=['user_id', 'item_id', 'recommend', 'posted_date'])
    df = pd.concat([df, df.sample(30, random_state=seed)], ignore_index=True)   # repeat reviews
    df = clean_interactions(df)
    df['user_idx'] = pd.factorize(df['user_id'])[0]
    df['item_idx'] = pd.factorize(df['item_id'])[0]
    return df


def pairs(df):
    return set(zip(df['user_idx'], df['item_idx']))


def test_latest_review_wins():
    df = pd.DataFrame({
        'user_id': ['a'] * 5, 'item_id': ['x', 'x', 'y', 'z', 'w'],
        'recommend': [0, 1, 1, 1, 1],
        'posted_date': pd.to_datetime(['2016-02-01', '2015-01-01', None, '2015-01-01', '2015-01-01']),
    })
    out = clean_interactions(df)
    assert len(out) == 4
    assert out.set_index('item_id').loc['x', 'recommend'] == 0


def test_players_need_enough_positive_reviews():
    df = pd.DataFrame({'user_id': ['a'] * 3 + ['b'] * 3, 'item_id': list('xyz') * 2,
                       'recommend': [1, 1, 1, 1, 1, 0], 'posted_date': pd.NaT})
    assert set(clean_interactions(df)['user_id']) == {'a'}


@pytest.mark.parametrize('split', [make_split, make_temporal_split])
def test_no_pair_is_shared_between_parts(split):
    df = reviews()
    tr, va, te = split(df)
    assert not pairs(tr) & pairs(va) and not pairs(tr) & pairs(te) and not pairs(va) & pairs(te)
    assert len(tr) + len(va) + len(te) == len(df)


def test_random_split_gives_every_player_a_target():
    df = reviews()
    tr, va, te = make_split(df)
    everyone = set(df['user_idx'])
    assert set(va['user_idx']) == set(te['user_idx']) == everyone
    assert set(tr[tr['recommend'] == 1]['user_idx']) == everyone
    assert (va['recommend'] == 1).all() and (te['recommend'] == 1).all()


def test_temporal_split_never_trains_on_the_future():
    tr, va, te = make_temporal_split(reviews())
    assert tr['posted_date'].max() <= va['posted_date'].min()
    assert va['posted_date'].max() <= te['posted_date'].min()


def test_a_corrupt_download_is_rejected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(data, 'SOURCES', {'f.gz': ('http://x', hashlib.sha256(b'good').hexdigest())})
    monkeypatch.setattr(data.urllib.request, 'urlretrieve',
                        lambda url, path: open(path, 'wb').write(b'truncated'))
    with pytest.raises(RuntimeError, match='checksum'):
        data.download_data()
    assert os.listdir(tmp_path) == []
