import os
import ast
import html
import gzip
import hashlib
import urllib.request
import numpy as np
import pandas as pd
from typing import NamedTuple
from datetime import datetime

RANDOM_SEED = 42

# Steam omits the year on reviews posted in the current year, so the yearless
# "Posted June 24." form carries an implicit scrape-year date. Derived empirically:
# yearless reviews span January-September and are exactly zero in Oct/Nov/Dec, while
# 2015 is populated in all twelve months. The scrape therefore ran in September 2016.
# Getting this wrong scatters ~17% of interactions into the middle of the timeline
# instead of the end, which would corrupt any temporal split.
SCRAPE_YEAR = 2016

REVIEWS_FILE = 'australian_user_reviews.json.gz'
GAMES_FILE = 'steam_games.json.gz'

SOURCES = {
    REVIEWS_FILE: ('https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_user_reviews.json.gz',
                   'a934bf74d8579bb25bc7bf24e652a87e2ccc91064e429a4cb4af5809178687a8'),
    GAMES_FILE: ('https://cseweb.ucsd.edu/~wckang/steam_games.json.gz',
                 '717f4653a26585fec8f463f59311a654127c2ed66b07b9f78b4c0ce64961c740'),
}


def _sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def download_data():
    """Fetch any missing source file.

    Downloads land under a temporary name and are renamed only once the checksum
    matches, so an interrupted transfer is never mistaken for the dataset.
    """
    for fname, (url, digest) in SOURCES.items():
        if os.path.exists(fname):
            continue
        print(f"Downloading {fname} ...")
        part = fname + '.part'
        urllib.request.urlretrieve(url, part)
        if _sha256(part) != digest:
            os.remove(part)
            raise RuntimeError(f"{fname}: checksum mismatch, the download is incomplete or the source changed")
        os.replace(part, fname)


def parse_posted(posted):
    """Parse Steam's 'Posted <Month> <Day>[, <Year>].' into (datetime, was_imputed).

    Returns (None, False) when the string is missing or unparseable.
    """
    if not posted:
        return None, False
    s = posted.strip()
    if s.lower().startswith('posted'):
        s = s[len('posted'):]
    s = s.strip().rstrip('.').strip()
    if not s:
        return None, False
    try:
        return datetime.strptime(s, '%B %d, %Y'), False
    except ValueError:
        pass
    try:
        return datetime.strptime(f'{s}, {SCRAPE_YEAR}', '%B %d, %Y'), True
    except ValueError:
        return None, False

def load_reviews(path):
    rows = []
    with gzip.open(path, 'rb') as f:
        for line in f:
            d = ast.literal_eval(line.decode('utf-8'))
            uid = d.get('user_id', '')
            for r in d.get('reviews', []):
                posted_date, imputed = parse_posted(r.get('posted', ''))
                rows.append({
                    'user_id': uid,
                    'item_id': str(r.get('item_id', '')),
                    'recommend': int(r.get('recommend', False)),
                    'posted_date': posted_date,
                    'date_imputed': imputed,
                    'review': r.get('review', '') or '',
                })
    return pd.DataFrame(rows)

def _unescape(value):
    """Undo HTML entities present in the source data.

    Two genre names ship pre-escaped in the dataset -- 'Animation &amp; Modeling'
    and 'Design &amp; Illustration'. Left alone they get escaped a second time on
    render and reach the page as literal '&amp;'.
    """
    if isinstance(value, str):
        return html.unescape(value)
    if isinstance(value, list):
        return [html.unescape(v) if isinstance(v, str) else v for v in value]
    return value


def load_games(path):
    rows = []
    with gzip.open(path, 'rb') as f:
        for line in f:
            d = ast.literal_eval(line.decode('utf-8'))
            rows.append({
                'item_id': str(d.get('id', '')),
                'app_name': _unescape(d.get('app_name', '')),
                'title': _unescape(d.get('title', '')),
                'genres': _unescape(d.get('genres') or []),
                'tags': _unescape(d.get('tags') or []),
                'specs': _unescape(d.get('specs') or []),
                'price': d.get('price', None),
                'early_access': int(d.get('early_access', False)),
                'sentiment': d.get('sentiment', ''),
                'developer': d.get('developer', ''),
                'publisher': d.get('publisher', ''),
                'release_date': d.get('release_date', ''),
            })
    return pd.DataFrame(rows)

def clean_interactions(df, min_positive=3):
    """One row per player and game, for players with enough positive reviews.

    Players can review the same game more than once. Splitting those rows
    separately put the same pair in train and test, where masking made it
    impossible to recommend, so only the latest verdict is kept.
    """
    df = (df.sort_values('posted_date', kind='mergesort', na_position='first')
            .drop_duplicates(['user_id', 'item_id'], keep='last'))
    positives = df[df['recommend'] == 1].groupby('user_id').size()
    keep = positives[positives >= min_positive].index
    return df[df['user_id'].isin(keep)].copy()


def make_split(df, seed=RANDOM_SEED, holdout=0.1):
    """Random per-player split of the positive reviews.

    Every player gives at least one game to validation and one to test. Negative
    reviews are never targets: they stay in train, where they only mark a game as
    already known.
    """
    rng = np.random.RandomState(seed)
    pos = df[df['recommend'] == 1]
    pos = pos.assign(_r=rng.rand(len(pos))).sort_values(['user_idx', '_r'])
    rank = pos.groupby('user_idx').cumcount()
    size = pos.groupby('user_idx')['item_idx'].transform('size')
    k = np.maximum(1, np.round(size * holdout)).astype(int)
    pos = pos.drop(columns='_r')
    test = pos[rank < k]
    val = pos[(rank >= k) & (rank < 2 * k)]
    train = pd.concat([pos[rank >= 2 * k], df[df['recommend'] != 1]])
    return tuple(d.reset_index(drop=True) for d in (train, val, test))


def make_temporal_split(df, train_r=0.8, val_r=0.1):
    """Global time-ordered split: the last interactions by posting date become test.

    Unlike make_split, this never lets a model train on a user's future to predict
    their past. Rows with no parseable date are dropped rather than guessed at.
    """
    dated = df[df['posted_date'].notna()].sort_values('posted_date', kind='mergesort')
    n = len(dated)
    t1 = int(n * train_r)
    t2 = int(n * (train_r + val_r))
    return (dated.iloc[:t1].reset_index(drop=True),
            dated.iloc[t1:t2].reset_index(drop=True),
            dated.iloc[t2:].reset_index(drop=True))


def items_by_user(df, positive_only=False):
    """{user_idx: [item_idx, ...]}"""
    if positive_only:
        df = df[df['recommend'] == 1]
    return df.groupby('user_idx')['item_idx'].apply(list).to_dict()


TOP_GENRES = ['Indie', 'Action', 'Casual', 'Adventure', 'Strategy',
              'Simulation', 'RPG', 'Free to Play', 'Sports', 'Racing']

TOP_TAGS = ['Singleplayer', 'Multiplayer', 'Atmospheric', 'Great Soundtrack',
            'Puzzle', 'Open World', 'Story Rich', 'Shooter', 'Sci-fi', 'FPS']

FEATURE_COLS = TOP_GENRES + TOP_TAGS + ['price_norm', 'early_access']

def build_features(games_sub):
    rows = []
    for _, row in games_sub.iterrows():
        g_vec = [int(g in row['genres']) for g in TOP_GENRES]
        t_vec = [int(t in row['tags']) for t in TOP_TAGS]
        try:
            price = min(float(row['price']), 60.0) / 60.0
        except (TypeError, ValueError):
            price = 0.0
        rows.append(g_vec + t_vec + [price, int(row['early_access'])])
    return pd.DataFrame(rows, index=games_sub.index, columns=FEATURE_COLS)

SENTIMENT_SCORE = {
    'Overwhelmingly Positive': 5, 'Very Positive': 4,
    'Mostly Positive': 3, 'Positive': 3,
    'Mixed': 2, 'Mostly Negative': 1,
    'Negative': 1, 'Very Negative': 0, 'Overwhelmingly Negative': 0,
}


class Dataset(NamedTuple):
    """Cleaned interactions with contiguous indices, before any split.

    user_ids and item_ids map an index back to the Steam id.
    """
    df: pd.DataFrame
    games: pd.DataFrame
    item_feat_df: pd.DataFrame
    user_ids: np.ndarray
    item_ids: np.ndarray
    n_reviews: int

    @property
    def n_users(self):
        return len(self.user_ids)

    @property
    def n_items(self):
        return len(self.item_ids)


def load_dataset():
    download_data()
    reviews = load_reviews(REVIEWS_FILE)
    games = load_games(GAMES_FILE).drop_duplicates('item_id')
    df = clean_interactions(reviews[reviews['item_id'].isin(games['item_id'])])

    df['user_idx'], user_ids = pd.factorize(df['user_id'], sort=True)
    df['item_idx'], item_ids = pd.factorize(df['item_id'], sort=True)

    games = games.set_index('item_id').loc[item_ids].rename_axis('item_id').reset_index()
    games.index.name = 'item_idx'
    games['sentiment_score'] = games['sentiment'].map(SENTIMENT_SCORE).fillna(2)
    genres = df[['item_idx']].join(games['genres'], on='item_idx')['genres']
    df = df.assign(genres=genres)

    return Dataset(df.reset_index(drop=True), games, build_features(games),
                   np.asarray(user_ids, dtype=str), np.asarray(item_ids, dtype=str), len(reviews))
