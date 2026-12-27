"""Train, evaluate and publish: writes results.json, the figures in static/ and
the model files in artifacts/.

    python train.py               everything, as published
    python train.py --parity      also compare the two BPR implementations (slow)

Settings come from tuned.json, chosen on validation data by `python -m core.tuning`.
Every model is scored through core/evaluation.py, so a number in the results table
always describes the model named beside it.
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from core import plotstyle
from core.baselines import (EASE, Boosted, ItemKNN, PopularityRecommender, build_csr,
                            keep_strongest, popularity)
from core.bias import run_bias_analysis
from core.calibration import (CalibratedRecommender, build_genre_map, calibrated_rerank,
                              genre_matrix, kl_miscalibration, list_genre_distribution, user_genre_distribution)
from core.data import RANDOM_SEED, items_by_user, load_dataset, make_split, make_temporal_split
from core.evaluation import evaluate_users, holm, mean_ci, paired_bootstrap, spread
from core.explain import Explainer, explanation_report
from core.persistence import ARTIFACT_DIR, save_model
from core.serving import N_GIANTS, find_giants
from core.recommender import BayesianPersonalizedRanking, ContentRecommender, HybridRecommender
from core.tuning import SPLIT_SEEDS, TUNED_PATH, Fold, fit_bpr
from core.worldmap import build_map
from core.xai import run_xai

plotstyle.apply()

K = 10
TOPK_WEIGHTS = 200
BPR_SEEDS = [42, 7, 13]
CALIBRATION_USERS = 300
EXPLAIN_USERS = 500
BIAS_USERS = 300
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def test_folds(data):
    """Final folds: fit on train + validation, score the test part once."""
    import pandas as pd
    fold = lambda parts: Fold(data, pd.concat(parts[:2]), parts[2])
    return [fold(make_split(data.df, s)) for s in SPLIT_SEEDS], fold(make_temporal_split(data.df))


class Trimmed(EASE):
    """EASE as it is served: only the strongest weights feeding each game."""

    def fit(self, csr):
        super().fit(csr)
        self.B = keep_strongest(self.B, TOPK_WEIGHTS)
        return self


def build_models(fold, bpr, data, tuned):
    content = ContentRecommender(data.item_feat_df).fit(fold.csr)
    ease = Trimmed(tuned['EASE']['reg']).fit(fold.csr)
    live = Boosted(ease, fold.csr, tuned['EASE']['boost'])
    knn = ItemKNN(shrink=tuned['ItemKNN']['shrink']).fit(fold.csr)
    liked = {u: fold.csr[u].indices.tolist() for u in fold.users}
    return {
        'Popularity': PopularityRecommender().fit(fold.csr),
        'ItemKNN': Boosted(knn, fold.csr, tuned['ItemKNN']['boost']),
        'EASE': live,
        'BPR': bpr,
        'Hybrid': HybridRecommender(bpr, content, tuned['Hybrid']['alpha']),
        'Content': content,
        'Calibrated': CalibratedRecommender(live, data.games, liked, data.n_items,
                                            lam=0.5, n=K, known=fold.known),
        'EASE without boost': ease,
        'BPR with boost': Boosted(bpr, fold.csr, tuned['BPR_boost']),
    }


ABLATIONS = ('EASE without boost', 'BPR with boost')


def evaluate_runs(runs):
    """runs: [(fold, models)] over the same players, differing in split or BPR seed.

    Each player's metrics are averaged over the runs first, so the interval
    describes variation between players and no player counts more than once.
    """
    per_user, extra = {}, {}
    for fold, models in runs:
        for name, model in models.items():
            metrics, counts = fold.evaluate(model)
            per_user.setdefault(name, []).append(metrics)
            extra.setdefault(name, []).append(spread(counts))
    averaged = {name: {m: np.mean([r[m] for r in rs], axis=0) for m in rs[0]}
                for name, rs in per_user.items()}
    table = {}
    for name, metrics in averaged.items():
        table[name] = {m: list(mean_ci(v)) for m, v in metrics.items()}
        for m in ('Coverage', 'Gini'):
            table[name][m] = [float(np.mean([e[m] for e in extra[name]])), 0.0]
        table[name]['n_users_evaluated'] = [float(len(metrics[f'NDCG@{K}'])), 0.0]
    return table, {name: m[f'NDCG@{K}'] for name, m in averaged.items()}


def compare(ndcg, baseline):
    """Every model against one baseline, Holm-adjusted across the comparisons."""
    names = [n for n in ndcg if n != baseline]
    tests = [paired_bootstrap(ndcg[n] - ndcg[baseline]) for n in names]
    for t, p in zip(tests, holm([t['p'] for t in tests])):
        t['p_holm'] = p
    return dict(zip(names, tests))


def print_table(title, table, versus):
    print(f"\n{title}")
    for name, row in sorted(table.items(), key=lambda t: -t[1][f'NDCG@{K}'][0]):
        mean, ci = row[f'NDCG@{K}']
        v = versus.get(name)
        note = f"vs popularity {v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}] p={v['p_holm']:.4f}" if v else ''
        print(f"  {name:<20} NDCG {mean:.4f} +-{ci:.4f}  coverage {row['Coverage'][0]:.3f}  {note}")


def plot_comparison(table, path, title):
    names = list(table)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].bar(names, [table[n][f'NDCG@{K}'][0] for n in names],
                yerr=[table[n][f'NDCG@{K}'][1] for n in names],
                capsize=4, color=plotstyle.BLUE, edgecolor=plotstyle.BG)
    axes[0].set_ylabel(f'NDCG@{K}')
    axes[0].set_title(f'Ranking accuracy ({title})')
    axes[1].bar(names, [table[n]['Coverage'][0] for n in names], color=plotstyle.AMBER, edgecolor=plotstyle.BG)
    axes[1].set_ylabel('Catalogue coverage')
    axes[1].set_title(f'Share of catalogue ever recommended ({title})')
    for ax in axes:
        ax.tick_params(axis='x', rotation=30)
    plt.suptitle('Every model scored through the same harness', fontsize=13)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def calibration_sweep(fold, live, data):
    """Accuracy against miscalibration as lambda sweeps. The curve is the result."""
    users = np.random.RandomState(RANDOM_SEED).choice(fold.users, CALIBRATION_USERS, replace=False).tolist()
    gmap, matrix = build_genre_map(data.games), genre_matrix(data.games)
    liked = {u: fold.csr[u].indices.tolist() for u in users}
    raw = dict(zip(users, live.score_users(users)))
    out = []
    for lam in LAMBDAS:
        model = CalibratedRecommender(live, matrix, liked, data.n_items, lam=lam, n=K, known=fold.known)
        metrics, counts = evaluate_users(model, users, fold.relevant, fold.known, data.n_items)
        miss = [kl_miscalibration(
            user_genre_distribution(liked[u], gmap),
            list_genre_distribution(calibrated_rerank(raw[u], liked[u], matrix, n=K, lam=lam,
                                                      exclude=set(fold.known[u])), gmap))
                for u in users]
        out.append({'lambda': lam, f'NDCG@{K}': float(metrics[f'NDCG@{K}'].mean()),
                    'miscalibration': float(np.mean(miss)), 'coverage': spread(counts)['Coverage']})
        print(f"  lambda={lam:.2f}  NDCG={out[-1][f'NDCG@{K}']:.4f}  KL={out[-1]['miscalibration']:.4f}")
    return out


def plot_calibration(sweep, path):
    lams = [s['lambda'] for s in sweep]
    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.plot(lams, [s[f'NDCG@{K}'] for s in sweep], marker='o', color=plotstyle.BLUE, linewidth=2)
    ax1.set_xlabel('lambda  (0 = pure relevance, 1 = pure calibration)')
    ax1.set_ylabel(f'NDCG@{K}', color=plotstyle.BLUE)
    ax2 = ax1.twinx()
    ax2.plot(lams, [s['miscalibration'] for s in sweep], marker='s', color=plotstyle.AMBER, linewidth=2)
    ax2.set_ylabel('KL miscalibration', color=plotstyle.AMBER)
    plt.title('Accuracy vs calibration trade-off (Steck 2018)')
    fig.tight_layout()
    plt.savefig(path)
    plt.close()


def accuracy_gate(ndcg):
    """The served model must beat BPR and not trail popularity. Returns failures."""
    failures = []
    for split, scores in ndcg.items():
        bpr = paired_bootstrap(scores['EASE'] - scores['BPR'])
        pop = paired_bootstrap(scores['EASE'] - scores['Popularity'])
        print(f"  {split}: vs BPR {bpr['diff']:+.4f} [{bpr['lo']:+.4f}, {bpr['hi']:+.4f}]"
              f"   vs popularity {pop['diff']:+.4f} [{pop['lo']:+.4f}, {pop['hi']:+.4f}]")
        if bpr['lo'] <= 0:
            failures.append(f'{split}: not significantly above BPR')
        if pop['hi'] < 0:
            failures.append(f'{split}: significantly below popularity')
    return failures


def off_giants(folds, tuned):
    """Accuracy once the most-liked games are out of the running.

    Those games take most of any list, so this is where a personal recommendation
    has to earn its place. Players whose held-out games are all giants drop out.
    """
    scores = {'Popularity': [], 'EASE': []}
    hits = {name: [] for name in scores}
    shown = {name: [] for name in scores}
    for fold in folds:
        giants = set(find_giants(np.asarray(fold.csr.sum(axis=0)).ravel()).tolist())
        relevant = {u: set(v) - giants for u, v in fold.relevant.items()}
        relevant = {u: v for u, v in relevant.items() if v}
        known = {u: set(fold.known.get(u, ())) | giants for u in relevant}
        users = sorted(relevant)
        models = {'Popularity': PopularityRecommender().fit(fold.csr),
                  'EASE': Boosted(Trimmed(tuned['EASE']['reg']).fit(fold.csr), fold.csr, tuned['EASE']['boost'])}
        for name, model in models.items():
            metrics, counts = evaluate_users(model, users, relevant, known, fold.n_items)
            for store, m in ((scores, f'NDCG@{K}'), (hits, f'HitRate@{K}')):
                row = np.full(fold.csr.shape[0], np.nan)
                row[users] = metrics[m]
                store[name].append(row)
            shown[name].append(int((counts > 0).sum()))
    # One value per player, averaged over the splits they appear in.
    per_user = {name: np.nanmean(np.stack(rows)[:, ~np.isnan(np.stack(rows)).all(axis=0)], axis=0)
                for name, rows in scores.items()}
    out = {name: {'ndcg': list(mean_ci(per_user[name])), 'hit_rate': float(np.nanmean(np.stack(hits[name]))),
                  'games_shown': float(np.mean(shown[name]))} for name in scores}
    return {**out, 'versus_popularity': paired_bootstrap(per_user['EASE'] - per_user['Popularity']),
            'players': len(per_user['EASE']), 'giants': N_GIANTS}


def games_shown(data, live, everything, known):
    """Which games each way of recommending ever puts in anyone's top ten."""
    users = list(range(data.n_users))
    likes = np.asarray(everything.sum(axis=0)).ravel()
    giants = set(find_giants(likes).tolist())
    apart = {u: set(known[u]) | giants for u in users}
    everyone = {u: {0} for u in users}      # only the counts are used
    counts = lambda model, hide: evaluate_users(model, users, everyone, hide, data.n_items)[1]
    plain = counts(live, known)
    top = lambda c: np.flatnonzero(c).tolist()
    shown = {'popularity': top(counts(PopularityRecommender().fit(everything), known)),
             'waypoint': top(plain), 'waypoint_off_giants': top(counts(live, apart))}
    return shown, float(plain[list(giants)].sum() / plain.sum())


def bpr_parity(fold, cfg):
    """The PyTorch port against the NumPy reference: same settings, several seeds."""
    cfg = {**cfg, 'optimizer': 'sgd', 'learning_rate': 0.05}
    port = [fit_bpr(fold.csr, cfg, s) for s in BPR_SEEDS]
    ref = Parallel(n_jobs=3)(delayed(BayesianPersonalizedRanking(
        factors=cfg['factors'], learning_rate=cfg['learning_rate'],
        regularization=cfg['regularization'], random_state=s).fit)(fold.csr) for s in BPR_SEEDS)
    a, b = ([float(fold.ndcg(m).mean()) for m in ms] for ms in (ref, port))
    test = paired_bootstrap(np.mean([fold.ndcg(m) for m in port], axis=0)
                            - np.mean([fold.ndcg(m) for m in ref], axis=0))
    print(f"  numpy {np.round(a, 4)}  torch {np.round(b, 4)}  difference {test['diff']:+.4f} "
          f"[{test['lo']:+.4f}, {test['hi']:+.4f}]")
    return {'numpy': float(np.mean(a)), 'torch': float(np.mean(b)), 'numpy_seeds': a, 'torch_seeds': b,
            'difference': test, 'agree': bool(test['lo'] <= 0 <= test['hi'])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parity', action='store_true', help='compare the NumPy and PyTorch BPR (slow)')
    ap.add_argument('--jobs', type=int, default=3, help='BPR models to train at once')
    args = ap.parse_args()

    os.makedirs('static', exist_ok=True)
    with open(TUNED_PATH, encoding='utf-8') as f:
        tuned = json.load(f)
    data = load_dataset()
    print(f"{data.n_users} players, {data.n_items} games, {len(data.df)} reviews")
    random_folds, temporal = test_folds(data)
    everything = build_csr(data.df, data.n_users, data.n_items)

    print("\n=== Training BPR ===", flush=True)
    jobs = [(f.csr, 42) for f in random_folds] + [(temporal.csr, s) for s in BPR_SEEDS]
    bprs = Parallel(n_jobs=args.jobs)(delayed(fit_bpr)(csr, tuned['BPR'], s) for csr, s in jobs)

    print("\n=== Evaluation ===", flush=True)
    random_runs = [(f, build_models(f, b, data, tuned)) for f, b in zip(random_folds, bprs[:3])]
    temporal_runs = [(temporal, build_models(temporal, b, data, tuned)) for b in bprs[3:]]
    results, ndcg = {}, {}
    versus = {}
    for split, runs, png in (('random_split', random_runs, 'model_comparison'),
                             ('temporal_split', temporal_runs, 'model_comparison_temporal')):
        table, ndcg[split] = evaluate_runs(runs)
        versus[split] = compare(ndcg[split], 'Popularity')
        print_table(split, table, versus[split])
        results[split] = {n: r for n, r in table.items() if n not in ABLATIONS}
        results.setdefault('ablation', {})[split] = {n: table[n] for n in ABLATIONS}
        plot_comparison(results[split], f'static/{png}.png', split.replace('_', ' '))
    results['versus_popularity'] = versus

    has_history = np.diff(temporal.csr.indptr)[temporal.users] > 0
    results['temporal_by_history'] = {
        name: {'with_history': float(v[has_history].mean()), 'without_history': float(v[~has_history].mean())}
        for name, v in ndcg['temporal_split'].items()}
    results['temporal_by_history']['players'] = {
        'with_history': int(has_history.sum()), 'without_history': int((~has_history).sum())}
    results['data'] = {'reviews': data.n_reviews, 'interactions': len(data.df),
                       'positive': int(data.df['recommend'].sum()), 'players': data.n_users, 'games': data.n_items}
    results['settings'] = {k: v for k, v in tuned.items() if k != 'boost_sweep'}
    results['NDCG_10'] = results['random_split']['EASE'][f'NDCG@{K}'][0]
    results['MAP_10'] = results['random_split']['EASE'][f'MAP@{K}'][0]

    print("\n=== Accuracy gate ===")
    failures = accuracy_gate(ndcg)
    if failures:
        sys.exit('Accuracy gate failed, nothing published:\n  ' + '\n  '.join(failures))

    print("\n=== Without the most-liked games ===", flush=True)
    results['off_giants'] = {'random_split': off_giants(random_folds, tuned),
                             'temporal_split': off_giants([temporal], tuned)}
    for split, r in results['off_giants'].items():
        v = r['versus_popularity']
        print(f"  {split}: popularity {r['Popularity']['ndcg'][0]:.4f}  served {r['EASE']['ndcg'][0]:.4f}  "
              f"{v['diff']:+.4f} [{v['lo']:+.4f}, {v['hi']:+.4f}]  games shown "
              f"{r['Popularity']['games_shown']:.0f} / {r['EASE']['games_shown']:.0f}")

    # How flattering was scoring against 99 random games? Same model, same players.
    fold, models = random_runs[0]
    results['protocol'] = {}
    for key, mode in (('full', 'full'), ('sampled_99', 'sampled')):
        metrics, counts = fold.evaluate(models['EASE'], mode=mode)
        results['protocol'][key] = ({m: float(v.mean()) for m, v in metrics.items()}
                                    | spread(counts) | {'n_users_evaluated': len(fold.users)})
        print(f"  protocol {key}: NDCG {results['protocol'][key][f'NDCG@{K}']:.4f}")

    if args.parity:
        print("\n=== BPR parity ===", flush=True)
        results['parity'] = bpr_parity(fold, tuned['BPR'])

    print("\n=== Calibration sweep (Steck 2018) ===", flush=True)
    results['calibration_sweep'] = calibration_sweep(fold, models['EASE'], data)
    plot_calibration(results['calibration_sweep'], 'static/calibration_tradeoff.png')

    # ---------- The model that is served: same settings, all the data ----------
    print("\n=== Served model and explanations ===", flush=True)
    reg, boost = tuned['EASE']['reg'], tuned['EASE']['boost']
    ease = Trimmed(reg).fit(everything)
    live = Boosted(ease, everything, boost)
    known = items_by_user(data.df)
    liked = items_by_user(data.df, positive_only=True)
    save_model(ease.B, TOPK_WEIGHTS, live.prior, liked, known, data)
    shown, giant_share = games_shown(data, live, everything, known)
    build_map(ease.B, data.games, np.asarray(everything.sum(axis=0)).ravel(), shown)
    results['games_shown'] = {k: len(v) for k, v in shown.items()}
    results['giant_share'] = giant_share      # of all plain top-ten places
    print('  games ever shown:', results['games_shown'], f'giants take {giant_share:.1%}')

    names = [g['app_name'] or g['title'] or f'item {i}' for i, g in data.games.iterrows()]
    users = np.random.RandomState(RANDOM_SEED).choice(data.n_users, EXPLAIN_USERS, replace=False).tolist()
    ex = explanation_report(Explainer(ease.B, live.prior, names), everything, reg, boost, TOPK_WEIGHTS,
                            known, users, popularity(everything), K)
    results['explanations'] = ex
    print(f"  decided by the player's own games: {ex['decided_by_library']:.1%} of {ex['n_recommendations']}")
    print(f"  still true after retraining: {ex['mean_faithfulness']:.1%} of {ex['n_checked']}")
    for how, rates in ex['flip_rates'].items():
        print(f"  removing 1/2/3 games, {how}: " + ' '.join(f'{v:.1%}' for v in rates.values()))

    print("\n=== Catalogue attributes and popularity bias ===", flush=True)
    X = data.item_feat_df.loc[data.df['item_idx'].values].values.astype(np.float32)
    y = data.df['recommend'].values.astype(np.int32)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=RANDOM_SEED, n_jobs=args.jobs)
    clf.fit(X_train, y_train)
    run_xai(X_train, X_test, y_train, y_test, clf, list(data.item_feat_df.columns), RANDOM_SEED)
    results['bias'] = run_bias_analysis(data.df, data.games, users[:BIAS_USERS], live, known)

    with open('results.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\nDone. results.json, static/ and {ARTIFACT_DIR}/ written.")


if __name__ == '__main__':
    main()
