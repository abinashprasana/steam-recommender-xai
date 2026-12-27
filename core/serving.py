"""What the API answers, with no web framework and no training code.

Everything here is read-only after construction, so one instance can serve any
number of threads.
"""
import hashlib

import numpy as np

from core.explain import Explainer

# Stars of celestial navigation: the fixed points you take a bearing from, which
# is the same idea the product is named for. The dataset ships anonymised ids;
# showing those asks a reader to pick between meaningless strings. Each id maps to
# a star deterministically, without inventing anything about the player.
NAV_STARS = [
    'Acamar', 'Achernar', 'Acrux', 'Adhara', 'Aldebaran', 'Alioth', 'Alkaid',
    'Alnilam', 'Alphard', 'Alphecca', 'Alpheratz', 'Altair', 'Ankaa', 'Antares',
    'Arcturus', 'Atria', 'Avior', 'Bellatrix', 'Betelgeuse', 'Canopus', 'Capella',
    'Deneb', 'Denebola', 'Diphda', 'Dubhe', 'Elnath', 'Eltanin', 'Enif',
    'Fomalhaut', 'Gacrux', 'Gienah', 'Hadar', 'Hamal', 'Kochab', 'Markab',
    'Menkar', 'Menkent', 'Miaplacidus', 'Mirfak', 'Nunki', 'Peacock', 'Polaris',
    'Pollux', 'Procyon', 'Rasalhague', 'Regulus', 'Rigel', 'Sabik', 'Schedar',
    'Shaula', 'Sirius', 'Spica', 'Suhail', 'Vega', 'Zubenelgenubi',
]

SAMPLE_PLAYERS = 12
SAMPLE_MIN_LIBRARY = 6
# Reviews a game must earn before its own positive rate outweighs the average.
RATE_SMOOTHING = 10
# The most-liked games. Almost every plain recommendation is one of these, so the
# site lists them apart from the rest.
N_GIANTS = 41
GIANTS_SHOWN = 3


def find_giants(likes):
    """Indices of the most-liked games, most liked first."""
    return np.argsort(-np.asarray(likes), kind='stable')[:N_GIANTS]


def star_name(user_id):
    """Stable pseudonym for a player id. Same id always yields the same star."""
    h = hashlib.sha1(str(user_id).encode('utf-8')).hexdigest()
    return NAV_STARS[int(h[:8], 16) % len(NAV_STARS)]


class Recommender:
    def __init__(self, model):
        self.catalog = model['catalog']
        self.user_ids = model['user_ids'].tolist()
        self.user_index = {u: i for i, u in enumerate(self.user_ids)}
        self.item_index = {g['id']: i for i, g in enumerate(self.catalog)}
        self._liked = (model['liked_at'], model['liked_items'])
        self._known = (model['known_at'], model['known_items'])
        self.explainer = Explainer(model['B'], model['prior'], [g['name'] for g in self.catalog])

        self.genres = sorted({x for g in self.catalog for x in g['genres']})
        total = sum(g['reviews'] for g in self.catalog)
        average = sum(g['liked'] for g in self.catalog) / max(total, 1)
        self._rate = [(g['liked'] + RATE_SMOOTHING * average) / (g['reviews'] + RATE_SMOOTHING)
                      for g in self.catalog]
        self.giants = set(find_giants([g['liked'] for g in self.catalog]).tolist())
        self._rest = set(range(len(self.catalog))) - self.giants
        self.players = self._sample_players()
        self._display = {p['id']: p['display'] for p in self.players}

    @staticmethod
    def _row(table, i):
        offsets, flat = table
        return flat[offsets[i]:offsets[i + 1]].tolist()

    def display_name(self, user_id):
        return self._display.get(user_id) or star_name(user_id)

    def _sample_players(self):
        """The first few players with a real library, named by what sets it apart.

        A player's most frequent genre just describes the catalogue, since Action
        sits on most of it, so genres rank by lift over their catalogue share.
        """
        base = {}
        tagged = [g['genres'] for g in self.catalog if g['genres']]
        for genres in tagged:
            for x in genres:
                base[x] = base.get(x, 0) + 1 / len(tagged)

        out, used = [], set()
        for u, user_id in enumerate(self.user_ids):
            library = self._row(self._known, u)
            if len(library) < SAMPLE_MIN_LIBRARY:
                continue
            counts = {}
            for i in library:
                for x in self.catalog[i]['genres']:
                    counts[x] = counts.get(x, 0) + 1
            # A floor on the count, so one oddity does not define a player, and on
            # the base rate, so rare genres do not run away.
            lift = {x: c / max(base[x], 0.02) for x, c in counts.items() if c >= 2} or counts
            taste = sorted(lift, key=lambda x: (-lift[x], x))[:2]

            start = NAV_STARS.index(star_name(user_id))
            name = next(s for s in NAV_STARS[start:] + NAV_STARS[:start] if s not in used)
            used.add(name)
            out.append({'id': user_id, 'display': name, 'taste': ' · '.join(taste),
                        'history_size': len(library)})
            if len(out) == SAMPLE_PLAYERS:
                break
        return out

    def _finish(self, recs):
        for r in recs:
            g = self.catalog[r['item_idx']]
            r.update(genres=g['genres'], price=g['price'],
                     steam_url=f"https://store.steampowered.com/app/{g['id']}/")
        return recs

    def _library(self, items):
        return [{'idx': i, 'name': self.catalog[i]['name']} for i in items]

    def _recommend(self, liked, known, n, split):
        """The answer's lists. split keeps the giants out of the main one."""
        if not split:
            return {'recommendations': self._finish(self.explainer.recommend(liked, known, n))}
        return {
            'recommendations': self._finish(self.explainer.recommend(liked, known, n, self.giants)),
            'giants': self._finish(self.explainer.recommend(liked, known, GIANTS_SHOWN, self._rest)),
        }

    def for_player(self, user_id, n, split=False):
        """Recommendations for a player in the data, or None if there is no such player."""
        u = self.user_index.get(user_id)
        if u is None:
            return None
        known = self._row(self._known, u)
        liked = self._row(self._liked, u)
        return {'user_id': user_id, 'display': self.display_name(user_id),
                'history': self._library(known), 'liked': liked,
                **self._recommend(liked, known, n, split)}

    def for_games(self, items, n, hidden=(), split=False):
        """Recommendations from a list of liked games, for anyone.

        hidden: games never to suggest, such as one the visitor has just switched
        off to see what changes.
        """
        items = sorted(set(items))
        return {'user_id': '', 'display': 'Your picks', 'history': self._library(items),
                'liked': items, **self._recommend(items, set(items) | set(hidden), n, split)}

    def cold_start(self, genres, n=12):
        """Best-reviewed games in the chosen genres.

        Matching more of the chosen genres comes first, then Steam's sentiment
        label. Hundreds of games share a label, so ties go to the positive rate
        in this dataset, pulled towards the average when there are few reviews.
        """
        wanted = set(genres)
        hits = [(i, len(wanted & set(g['genres']))) for i, g in enumerate(self.catalog)]
        hits = [(i, m) for i, m in hits if m]
        hits.sort(key=lambda t: (-t[1], -self.catalog[t[0]]['sentiment_score'],
                                 -self._rate[t[0]], self.catalog[t[0]]['name']))
        return [{k: self.catalog[i][k] for k in ('name', 'genres', 'sentiment', 'price')}
                | {'item_idx': i} for i, _ in hits[:n]]

    def search(self, query, limit=20):
        """Games whose name contains the query, names starting with it first."""
        q = query.casefold().strip()
        found = [(not name.startswith(q), -g['reviews'], i)
                 for i, g in enumerate(self.catalog) if q in (name := g['name'].casefold())]
        return [{'item_idx': i, 'name': self.catalog[i]['name'], 'genres': self.catalog[i]['genres']}
                for _, _, i in sorted(found)[:limit]]
