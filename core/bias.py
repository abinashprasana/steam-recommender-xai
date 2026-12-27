import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from core import plotstyle
plotstyle.apply()
from collections import Counter

from core.recommender import norm_rows


def masked_scores(model, user, known):
    """One player's scores on a 0..1 scale, with games they know hidden."""
    s = norm_rows(np.array(model.score_users([user]), dtype=np.float64))[0]
    s[list(known.get(user, ()))] = -np.inf
    return s


def top(scores, n=10):
    return np.argsort(-scores, kind='stable')[:n].tolist()


def less_popular(scores, inv_pop, beta, n=10):
    """Trade relevance for obscurity: beta=1 is the model alone."""
    return top(beta * scores + (1 - beta) * inv_pop, n)


def genre_capped(scores, genres, n=10, max_per_genre=3):
    """Walk down the ranking, skipping a game once any of its genres is full."""
    selected, counts = [], Counter()
    for idx in top(scores, n * 5):
        if len(selected) == n:
            break
        if all(counts[g] < max_per_genre for g in genres[idx]):
            selected.append(idx)
            counts.update(genres[idx])
    return selected


def run_bias_analysis(df_filtered, games_in_use, users, model, known, output_dir='static'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    target_genres = ['Indie', 'Action', 'Casual', 'Adventure', 'Strategy', 'Simulation', 'RPG', 'Sports', 'Racing']

    genre_ints = Counter()
    genre_games = Counter()
    for _, row in df_filtered.iterrows():
        for g in row['genres']:
            genre_ints[g] += 1
    for _, row in games_in_use.iterrows():
        for g in row['genres']:
            genre_games[g] += 1

    bias_rows = []
    for g in target_genres:
        n_g = genre_games.get(g, 1)
        n_i = genre_ints.get(g, 0)
        bias_rows.append({
            'Genre': g, 'Games': n_g, 'Interactions': n_i, 'Per Game': round(n_i / n_g, 2)
        })
    bias_df = pd.DataFrame(bias_rows).sort_values('Per Game', ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sorted_b = bias_df.sort_values('Games', ascending=False)
    x = np.arange(len(sorted_b))
    w = 0.35
    axes[0].bar(x - w/2, sorted_b['Games'], w, label='Games in catalogue', color=plotstyle.BLUE, edgecolor=plotstyle.BG)
    int_scaled = (sorted_b['Interactions'] / sorted_b['Interactions'].max() * sorted_b['Games'].max())
    axes[0].bar(x + w/2, int_scaled, w, label='Interactions (scaled)', color=plotstyle.AMBER, edgecolor=plotstyle.BG)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sorted_b['Genre'], rotation=30, ha='right')
    axes[0].set_title('Games in Catalogue vs Interaction Volume')
    axes[0].set_ylabel('Count')
    axes[0].legend()

    by_ratio = bias_df.sort_values('Per Game', ascending=True)
    bar_colors = [plotstyle.AMBER if g == 'Indie' else plotstyle.BLUE for g in by_ratio['Genre']]
    axes[1].barh(by_ratio['Genre'], by_ratio['Per Game'], color=bar_colors, edgecolor=plotstyle.BG)
    axes[1].set_title('Interactions per Game by Genre (Indie highlighted)')
    axes[1].set_xlabel('Avg Interactions per Game')
    plt.suptitle('Popularity Bias in the Steam Dataset', fontsize=13)
    plt.tight_layout()
    plt.savefig(f'{output_dir}/popularity_bias.png')
    plt.close()

    total_games = sum(genre_games[g] for g in target_genres)
    cat_share = {g: 100 * genre_games.get(g, 0) / total_games for g in target_genres}

    genres = games_in_use['genres'].tolist()
    scores = [masked_scores(model, u, known) for u in users]

    rec_genre_counts = Counter()
    total_rec = 0
    for s in scores:
        for idx in top(s):
            for g in genres[idx]:
                if g in target_genres:
                    rec_genre_counts[g] += 1
                    total_rec += 1
    rec_share = {g: 100 * rec_genre_counts.get(g, 0) / max(total_rec, 1) for g in target_genres}

    compare_df = pd.DataFrame({
        'Genre': target_genres,
        'Catalogue (%)': [cat_share[g] for g in target_genres],
        'Recommendations (%)': [rec_share[g] for g in target_genres],
    }).sort_values('Catalogue (%)', ascending=False)

    x = np.arange(len(compare_df))
    w = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(x - w/2, compare_df['Catalogue (%)'], w, label='In Catalogue', color=plotstyle.BLUE, edgecolor=plotstyle.BG)
    ax.bar(x + w/2, compare_df['Recommendations (%)'], w, label='In Recommendations', color=plotstyle.AMBER, edgecolor=plotstyle.BG)
    ax.set_xticks(x)
    ax.set_xticklabels(compare_df['Genre'], rotation=30, ha='right')
    ax.set_title('Catalogue vs Recommendation Genre Share (gap = bias)')
    ax.set_ylabel('Share (%)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/genre_share_bias.png')
    plt.close()

    pop = np.bincount(df_filtered['item_idx'], minlength=len(genres))
    inv_pop = 1.0 - pop / pop.max()
    result = [{'beta': b, 'avg_popularity': float(np.mean([pop[less_popular(s, inv_pop, b)].mean() for s in scores]))}
              for b in (1.0, 0.8, 0.6, 0.4)]
    res_df = pd.DataFrame(result)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(res_df['beta'], res_df['avg_popularity'], marker='o', color=plotstyle.BLUE, linewidth=2, markersize=8)
    ax.set_xlabel('Beta  (1.0 = standard, lower = more fairness)')
    ax.set_ylabel('Avg Item Popularity in Recommendations')
    ax.set_title('Mitigation 1 — Popularity Drops as Beta Decreases')
    ax.invert_xaxis()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/beta_sweep.png')
    plt.close()

    def genre_entropy(rec_list):
        gc = Counter(g for idx in rec_list for g in genres[idx])
        total = sum(gc.values())
        return -sum((c / total) * np.log2(c / total) for c in gc.values()) if total else 0.0

    std_ent = [genre_entropy(top(s)) for s in scores]
    div_ent = [genre_entropy(genre_capped(s, genres)) for s in scores]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(std_ent, bins=15, alpha=0.65, label='Standard', color=plotstyle.BLUE, edgecolor=plotstyle.BG)
    ax.hist(div_ent, bins=15, alpha=0.65, label='Diversified', color=plotstyle.AMBER, edgecolor=plotstyle.BG)
    ax.axvline(np.mean(std_ent), color=plotstyle.BLUE, linestyle='--', linewidth=1.5, label=f'Mean std = {np.mean(std_ent):.2f}')
    ax.axvline(np.mean(div_ent), color=plotstyle.AMBER, linestyle='--', linewidth=1.5, label=f'Mean div = {np.mean(div_ent):.2f}')
    ax.set_xlabel('Genre Entropy (higher = more varied)')
    ax.set_ylabel('Number of Users')
    ax.set_title('Mitigation 2 — Diversity Constraint Shifts the Distribution Right')
    ax.legend()
    plt.tight_layout()
    plt.savefig(f'{output_dir}/entropy_comparison.png')
    plt.close()

    return {
        "beta_sweep": result,
        "mean_std_entropy": float(np.mean(std_ent)),
        "mean_div_entropy": float(np.mean(div_ent))
    }
