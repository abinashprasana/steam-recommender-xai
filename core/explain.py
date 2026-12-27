"""Counterfactual explanations of the model that ranks.

The live score of a game is a sum: one weight per game the player likes, plus a
popularity term. Taking a liked game away therefore changes the score by exactly
that weight, and the effect on the list can be computed rather than estimated.

An explanation is the smallest set of the player's own games whose removal drops
the recommendation out of the list, in the spirit of ACCENT (Tran et al., SIGIR
2021). When no small set does that, the text says so instead of naming games that
do not decide anything.

The item weights are held fixed, as they are when the site answers a request.
retrain_agreement() measures how often the claim also survives refitting them.
"""
from itertools import combinations

import numpy as np

from core.evaluation import mean_ci, top_k

MAX_SET = 3
# Subsets are searched exhaustively. Beyond this many games only the strongest
# supporters of some recommendation are considered, which bounds the work.
MAX_SEARCHED = 14


class Explainer:
    def __init__(self, B, prior, names):
        self.B = B
        self.prior = prior
        self.names = names

    def recommend(self, liked, known, n=10, hide=()):
        """Top-n for a list of liked games, each with its explanation.

        hide: further games to leave out. They stay out of every counterfactual
        too, so a replacement is always one the same list could have shown.
        """
        liked = np.asarray(sorted(set(liked)), dtype=np.int64)
        hidden = np.asarray(sorted(set(known) | set(liked.tolist()) | set(hide)), dtype=np.int64)
        base = self.B[liked].sum(axis=0) + self.prior
        base[hidden] = -np.inf
        targets = top_k(base[None], n)[0]

        weights = self.B[np.ix_(liked, targets)]
        singles = self._ranks(base - self.B[liked], targets)
        base_ranks = self._ranks(base[None], targets)[0]
        found = self._smallest_sets(base, liked, targets, weights, n)

        return [self._describe(t, liked, weights[:, c], singles[:, c] - base_ranks[c], found[c])
                for c, t in enumerate(targets.tolist())]

    @staticmethod
    def _ranks(S, targets):
        """0-based rank of each target in each row of S. Hidden games sit at -inf
        and stay hidden, so a removed game cannot re-enter and push a target down."""
        return np.stack([(S > S[:, [t]]).sum(axis=1) for t in targets], axis=1)

    def _smallest_sets(self, base, liked, targets, weights, n):
        """For each target, (removed positions, replacement game) or None."""
        pool = np.arange(len(liked))
        if len(pool) > MAX_SEARCHED:
            pool = np.sort(np.argsort(-weights.max(axis=1), kind='stable')[:MAX_SEARCHED])
        found = [None] * len(targets)
        listed = set(targets.tolist())
        for size in range(1, min(MAX_SET, len(pool)) + 1):
            open_ = [c for c in range(len(targets)) if found[c] is None]
            if not open_:
                break
            sets = np.array(list(combinations(pool, size)))
            S = base - self.B[liked[sets]].sum(axis=1)
            out = self._ranks(S, targets[open_]) >= n
            supports = (weights[sets][:, :, open_] > 0).all(axis=1)
            support = weights[sets][:, :, open_].sum(axis=1)
            for j, c in enumerate(open_):
                ok = np.flatnonzero(out[:, j] & supports[:, j])
                if len(ok):
                    best = ok[np.argmax(support[ok, j])]
                    newcomer = next(i for i in top_k(S[[best]], n)[0].tolist() if i not in listed)
                    found[c] = (sets[best].tolist(), newcomer)
        return found

    def _describe(self, target, liked, w, rank_delta, found):
        removed, replacement = found or ([], None)
        removed = sorted(removed, key=lambda x: -w[x])
        others = sorted((x for x in range(len(liked))
                         if x not in removed and w[x] > 0 and rank_delta[x] > 0),
                        key=lambda x: (-rank_delta[x], -w[x]))
        named = (removed + others)[:MAX_SET]
        history = max(0.0, float(w.sum()))
        total = history + float(self.prior[target])
        out = {
            'item_idx': target,
            'name': self.names[target],
            'influences': [{'item_idx': int(liked[x]), 'name': self.names[liked[x]],
                            'rank_delta': int(rank_delta[x]), 'score_delta': float(w[x])}
                           for x in named],
            'counterfactual': None if found is None else {
                'removed': [{'item_idx': int(liked[x]), 'name': self.names[liked[x]]} for x in removed],
                'replacement': {'item_idx': replacement, 'name': self.names[replacement]},
            },
            'history_share': history / total if total > 0 else 0.0,
            'support': [{'item_idx': int(liked[x]), 'weight': float(w[x])}
                        for x in np.argsort(-w, kind='stable') if w[x] > 0],
        }
        out['explanation'] = render_explanation(out)
        return out


def join_names(names):
    return names[0] if len(names) == 1 else ', '.join(names[:-1]) + f' and {names[-1]}'


def render_explanation(rec):
    """Plain-language rendering. Claims only what was computed."""
    name = rec['name']
    cf = rec['counterfactual']
    if cf:
        because = join_names([g['name'] for g in cf['removed']])
        it = 'it' if len(cf['removed']) == 1 else 'them'
        return (f"{name} was recommended because you played {because}. "
                f"Without {it}, {cf['replacement']['name']} would take its place.")
    if not rec['influences']:
        return f"{name} is recommended because it is widely played, not because of a particular game of yours."
    support = join_names([g['name'] for g in rec['influences']])
    if rec['history_share'] < 0.5:
        return (f"{name} is recommended mainly because it is widely played. {support} "
                f"in your library also count towards it, but do not decide it.")
    return (f"{name} is supported by your library as a whole, most of all {support}. "
            f"No {MAX_SET} games alone decide it.")


# ------------------------------------------------------------- measurement

def flip_rates(explainer, liked_by_user, known_by_user, users, popularity, n=10, seed=0):
    """How often a recommendation leaves the list when m of the player's games go.

    Compares removing the games the model weights most against removing random or
    the most popular ones. Fixed set sizes follow Baklanov et al. (SIGIR 2025):
    percentages of a history mean different things for different players.
    """
    rng = np.random.RandomState(seed)
    out = {how: {m: [] for m in range(1, MAX_SET + 1)} for how in ('explanation', 'random', 'popular')}
    for u in users:
        liked = np.asarray(sorted(liked_by_user[u]), dtype=np.int64)
        base = explainer.B[liked].sum(axis=0) + explainer.prior
        base[list(known_by_user[u])] = -np.inf
        for t in top_k(base[None], n)[0]:
            w = explainer.B[liked, t]
            strongest = np.argsort(-w, kind='stable')
            orders = {'explanation': strongest[w[strongest] > 0],     # never a game that counts against it
                      'random': rng.permutation(len(liked)),
                      'popular': np.argsort(-popularity[liked], kind='stable')}
            for how, order in orders.items():
                for m in out[how]:
                    s = base - explainer.B[liked[order[:m]]].sum(axis=0)
                    out[how][m].append(bool((s > s[t]).sum() >= n))
    return {how: {str(m): float(np.mean(v)) for m, v in by.items()} for how, by in out.items()}


def retrain_agreement(csr, reg, boost, topk, claims, n=10):
    """Do the claims survive retraining the item weights as well?

    claims: (user, removed games, target, games to hide). Each one refits EASE on
    the data without that player's removed games. Only one row of the matrix
    changes, so the inverse is updated by Sherman-Morrison instead of recomputed.
    Returns one bool per claim: did the target leave the list?
    """
    from core.baselines import keep_strongest
    G = (csr.T @ csr).toarray().astype(np.float64)
    counts = np.diag(G).copy()
    G[np.diag_indices(len(G))] += reg
    P = np.linalg.inv(G)
    held = []
    for user, removed, target, hidden in claims:
        x = np.asarray(csr[user].todense(), dtype=np.float64).ravel()
        kept = x.copy()
        kept[list(removed)] = 0.0
        Px = P @ x
        Q = P + np.outer(Px, Px) / (1.0 - x @ Px)
        Qk = Q @ kept
        Q -= np.outer(Qk, Qk) / (1.0 + kept @ Qk)
        B = -Q / np.diag(Q)[None, :]
        np.fill_diagonal(B, 0.0)
        new_counts = counts - x + kept
        s = kept @ keep_strongest(B, topk) + boost * new_counts / new_counts.max()
        s[list(hidden)] = -np.inf
        held.append(bool((s > s[target]).sum() >= n))
    return held


def explanation_report(explainer, csr, reg, boost, topk, known_by_user, users, popularity, n=10):
    """Everything results.json says about explanations."""
    liked_by_user = {u: csr.indices[csr.indptr[u]:csr.indptr[u + 1]].tolist() for u in users}
    recs = {u: explainer.recommend(liked_by_user[u], known_by_user[u], n) for u in users}
    flat = [(u, r) for u in users for r in recs[u]]
    decided = [(u, r) for u, r in flat if r['counterfactual']]

    # One claim per player, so no single library dominates the check.
    first = {}
    for u, r in decided:
        first.setdefault(u, r)
    claims = [(u, [g['item_idx'] for g in r['counterfactual']['removed']], r['item_idx'], known_by_user[u])
              for u, r in first.items()][:150]
    held = retrain_agreement(csr, reg, boost, topk, claims, n)
    mean, ci = mean_ci(held)

    examples, used = [], set()
    for u, r in decided:
        if len(examples) == 5:
            break
        if u in used or r['name'] in {e['target'] for e in examples}:
            continue
        used.add(u)
        removed = r['counterfactual']['removed']
        examples.append({'user_idx': int(u), 'text': r['explanation'],
                         'target': r['name'], 'target_idx': r['item_idx'],
                         'supporters': [g['name'] for g in removed],
                         'supporter_idx': [g['item_idx'] for g in removed]})
    return {
        'examples': examples,
        'n_checked': len(held),
        'mean_faithfulness': mean,
        'faithfulness_ci': ci,
        'n_recommendations': len(flat),
        'decided_by_library': len(decided) / len(flat),
        'mean_set_size': float(np.mean([len(r['counterfactual']['removed']) for _, r in decided])),
        'median_history_share': float(np.median([r['history_share'] for _, r in flat])),
        'flip_rates': flip_rates(explainer, liked_by_user, known_by_user, users, popularity, n),
    }
