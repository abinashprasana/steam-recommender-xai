import { once } from '../lib/api';
import type { Page } from '../main';
import { loadMap } from '../world/data';
import { coverageMap, type Coverage } from './coverage';
import { h } from './dom';

type Pair = [number, number];
interface Versus { diff: number; lo: number; hi: number; p: number; p_holm?: number }
interface OffGiants { Popularity: { ndcg: Pair; hit_rate: number; games_shown: number }; EASE: OffGiants['Popularity']; versus_popularity: Versus; players: number; giants: number }
type Split = 'random_split' | 'temporal_split';
/** The parts of results.json this page reads. */
interface Report extends Record<Split, Record<string, Record<string, Pair>>> {
  versus_popularity: Record<Split, Record<string, Versus>>;
  off_giants: Record<Split, OffGiants>;
  temporal_by_history: Record<string, Record<string, number>>;
  protocol: { full: Record<string, number>; sampled_99: Record<string, number> };
  explanations: { n_checked: number; mean_faithfulness: number; faithfulness_ci: number; n_recommendations: number;
    decided_by_library: number; mean_set_size: number; flip_rates: Record<'explanation' | 'random' | 'popular', Record<string, number>> };
  calibration_sweep: Array<{ lambda: number; 'NDCG@10': number; miscalibration: number }>;
  games_shown: Record<string, number>;
  giant_share: number;
  data: { reviews: number; interactions: number; positive: number; players: number; games: number };
}

const NAMES: Record<string, [string, string]> = {
  EASE: ['Waypoint', 'EASE with a small popularity boost'],
  ItemKNN: ['Similar games', 'item-to-item neighbours, boosted'],
  Popularity: ['Most-liked list', 'the same for everybody'],
  Hybrid: ['Factors plus attributes', 'BPR blended with content'],
  BPR: ['Hidden factors', 'BPR matrix factorisation'],
  Calibrated: ['Genre-balanced', 'Waypoint re-ranked, Steck 2018'],
  Content: ['Attributes only', 'genres, tags and price'],
};
const N = 'NDCG@10';
const pct = (v: number, d = 0) => `${(v * 100).toFixed(d)}%`;
const num = (v: number) => v.toLocaleString('en');
const ahead = (v: Versus) => ((v.p_holm ?? v.p) < 0.05 && v.lo > 0 ? 'ahead' : (v.p_holm ?? v.p) < 0.05 && v.hi < 0 ? 'behind' : 'level');

interface Row { name: string; note?: string; mean: number; ci?: number; hot?: boolean; show?: string }

/** A dot with its 95% interval per row, on one shared scale. */
function dots(rows: Row[], max: number, caption: string): HTMLElement {
  return h('figure', { class: 'chart' },
    h('figcaption', {}, caption),
    h('ul', { class: 'dots' }, ...rows.map(r => {
      const ci = r.ci ?? 0, at = (v: number) => `${(v / max * 100).toFixed(2)}%`;
      return h('li', { class: 'dots__row', 'data-hot': !!r.hot, title: `${r.name}: ${r.mean.toFixed(4)}, 95% interval ${(r.mean - ci).toFixed(4)} to ${(r.mean + ci).toFixed(4)}` },
        h('span', { class: 'dots__name' }, r.name, r.note && h('small', {}, r.note)),
        h('span', { class: 'dots__track', 'aria-hidden': 'true' },
          h('span', { class: 'dots__range', style: `left:${at(Math.max(0, r.mean - ci))};width:${at(2 * ci)}` }),
          h('span', { class: 'dots__dot', style: `left:${at(r.mean)}` })),
        h('span', { class: 'dots__value' }, r.mean.toFixed(3)));
    })));
}

function bars(rows: Row[], max: number, caption: string): HTMLElement {
  return h('figure', { class: 'chart' }, h('figcaption', {}, caption),
    h('ul', { class: 'bars' }, ...rows.map(r => h('li', { class: 'bars__row', 'data-hot': !!r.hot },
      h('span', { class: 'dots__name' }, r.name, r.note && h('small', {}, r.note)),
      h('span', { class: 'bars__track', 'aria-hidden': 'true' }, h('span', { class: 'bars__bar', style: `width:${(r.mean / max * 100).toFixed(2)}%` })),
      h('span', { class: 'dots__value' }, r.show ?? r.mean.toFixed(3))))));
}

function table(r: Report, split: Split): HTMLElement {
  const metrics = [N, 'MAP@10', 'Recall@10', 'HitRate@10', 'Coverage', 'Gini'];
  return h('div', { class: 'scroll', tabindex: '0', role: 'region', 'aria-label': split === 'random_split' ? 'All scores, random split' : 'All scores, by date' },
    h('table', {}, h('thead', {}, h('tr', {}, h('th', { scope: 'col' }, 'Model'), ...metrics.map(m => h('th', { scope: 'col' }, m)))),
      h('tbody', {}, ...ranked(r[split]).map(([k, row]) => h('tr', {}, h('th', { scope: 'row' }, NAMES[k]?.[0] ?? k),
        ...metrics.map(m => h('td', {}, row[m][0].toFixed(4), row[m][1] ? h('small', {}, ` ±${row[m][1].toFixed(4)}`) : null)))))));
}

const ranked = (t: Record<string, Record<string, Pair>>) => Object.entries(t).sort((a, b) => b[1][N][0] - a[1][N][0]);

const section = (title: string, ...body: Array<Node | string>) =>
  h('section', { class: 'ev' }, h('h2', {}, title), ...body);
const p = (...text: Array<Node | string>) => h('p', {}, ...text);

export async function mountEvidence(host: HTMLElement): Promise<Page> {
  host.replaceChildren(h('p', { class: 'broken', role: 'status' }, 'Loading the results…'));
  const [r, map] = await Promise.all([once<Report>('/api/results'), loadMap()]);
  const rnd = r.random_split, tmp = r.temporal_split;
  const top = Math.max(...[rnd, tmp].flatMap(t => Object.values(t).map(m => m[N][0] + m[N][1]))) * 1.04;
  const rows = (t: typeof rnd): Row[] => ranked(t).map(([k, m]) =>
    ({ name: NAMES[k]?.[0] ?? k, note: NAMES[k]?.[1], mean: m[N][0], ci: m[N][1], hot: k === 'EASE' }));

  const gain = rnd.EASE[N][0] / rnd.Popularity[N][0] - 1;
  const vr = r.versus_popularity.random_split.EASE, vt = r.versus_popularity.temporal_split.EASE;
  const or = r.off_giants.random_split, ot = r.off_giants.temporal_split;
  const offRows = (o: OffGiants): Row[] => [
    { name: 'Waypoint', note: `${Math.round(o.EASE.games_shown)} games shown`, mean: o.EASE.ndcg[0], ci: o.EASE.ndcg[1], hot: true },
    { name: 'Most-liked list', note: `${Math.round(o.Popularity.games_shown)} games shown`, mean: o.Popularity.ndcg[0], ci: o.Popularity.ndcg[1] }];
  const offTop = Math.max(...[or, ot].flatMap(o => [o.EASE.ndcg[0] + o.EASE.ndcg[1], o.Popularity.ndcg[0] + o.Popularity.ndcg[1]])) * 1.06;
  const says = (v: Versus) => ({ ahead: 'clearly ahead', behind: 'clearly behind', level: 'level, within the margin of error' }[ahead(v)]);
  const ex = r.explanations, flip = ex.flip_rates;
  const cold = r.temporal_by_history.players;

  const maps: Coverage[] = [];
  const cover = (games: number[], title: string) => h('figure', {},
    (maps[maps.push(coverageMap(map, games, `Map with ${games.length} of ${map.ids.length} games coloured`)) - 1]).el,
    h('figcaption', {}, h('strong', {}, `${num(games.length)} games`), ` ${title}`));

  host.replaceChildren(h('article', { class: 'evidence' },
    h('header', { class: 'evidence__head' },
      h('div', {}, h('h1', {}, 'How well it works, and where it does not'),
        p(`Seven ways of recommending were scored on the same ${num(r.data.players)} players and ${num(r.data.games)} games. Each player had games they liked hidden from the model. The score is higher when those games come back near the top of the list.`)),
      h('img', { src: '/prints/survey.webp', alt: '', width: 960, height: 720 })),

    section('A little more accurate than a list of favourites',
      p(`On a random split Waypoint is ${says(vr)} of the most-liked list, by about ${pct(gain)}. Trained on the past and tested on what came later, it is ${says(vt)}. Similar games, a simpler method, scores the same. Waypoint is the one on this site because it reaches more of the map.`),
      h('div', { class: 'two' },
        dots(rows(rnd), top, 'Random split: liked games hidden at random'),
        dots(rows(tmp), top, 'By date: trained on the past, tested on the later reviews')),
      h('p', { class: 'fine' }, 'Score is NDCG@10 against the whole catalogue. Lines show the 95% interval across players.')),

    section('Most of any top ten is the same few games',
      p(`${pct(r.giant_share)} of all plain top-ten places go to the ${or.giants} most-liked games. With those left out, a personal recommendation has to earn its place.`),
      h('div', { class: 'two' }, dots(offRows(or), offTop, `Random split, giants left out: ${says(or.versus_popularity)}`),
        dots(offRows(ot), offTop, `By date, giants left out: ${says(ot.versus_popularity)}`)),
      p(`Finding less famous games is hard for everyone. Only ${pct(or.EASE.hit_rate, 1)} of players on the random split get one of their hidden games in the top ten this way, against ${pct(or.Popularity.hit_rate, 1)} for the list.`)),

    section('The same map, three ways',
      p('Coloured tiles are games that reach at least one player’s top ten. Point at one for its name, or press it to start there.'),
      h('div', { class: 'coverage coverage--three' }, cover(map.shown.popularity, 'from the most-liked list'),
        cover(map.shown.waypoint, 'from Waypoint'), cover(map.shown.waypoint_off_giants, 'from Waypoint, giants left out'))),

    section('The reasons are sums, not stories',
      p(`A game’s score is one weight for each game you like, plus a little for being popular. Take a game away and its weight goes with it, so the map can work out exactly what would change. ${pct(ex.decided_by_library)} of recommendations hang on three or fewer of the player’s own games. The rest say so.`),
      bars([1, 2, 3].flatMap(n => [
        { name: `${n} ${n > 1 ? 'games' : 'game'} removed`, note: 'the ones the reason names', mean: flip.explanation[n], hot: true, show: pct(flip.explanation[n]) },
        { name: '', note: 'the most popular ones', mean: flip.popular[n], show: pct(flip.popular[n]) },
        { name: '', note: 'any at random', mean: flip.random[n], show: pct(flip.random[n]) }]), 1,
      'How often a recommendation drops out of the top ten'),
      p(`There is one shortcut: the map keeps the model’s weights fixed. To check it, ${ex.n_checked} of these claims were repeated with the whole model retrained without the named games. ${pct(ex.mean_faithfulness)} still held.`)),

    section('An old number, explained',
      p(`The first version of this project reported a score of 0.52. It ranked each hidden game against only 99 random others. The same model scores ${r.protocol.sampled_99[N].toFixed(2)} that way and ${r.protocol.full[N].toFixed(2)} against the full catalogue. Every score on this page uses the full catalogue.`),
      bars([{ name: 'Against 99 random games', mean: r.protocol.sampled_99[N], show: r.protocol.sampled_99[N].toFixed(2) },
        { name: 'Against all of them', mean: r.protocol.full[N], hot: true, show: r.protocol.full[N].toFixed(2) }], 0.6, 'One model, two ways of scoring')),

    section('What this cannot tell you',
      h('ul', { class: 'plain' },
        h('li', {}, `The data is ${num(r.data.interactions)} reviews by one group of Australian players, and it ends in 2016. Newer games are not on the map.`),
        h('li', {}, 'Half the players have only a handful of liked games. That is little to go on, and it is why the most-liked list is so hard to beat.'),
        h('li', {}, `With no history there is nothing personal to say. ${cold.without_history} of the ${num(cold.with_history + cold.without_history)} players in the test by date had none, and simply got popular games.`),
        h('li', {}, 'The reasons describe the model. They say what led to a pick, not whether you will enjoy it.'),
        h('li', {}, 'Settings were chosen on separate validation reviews. The different splits are cut from the same data, so a trace of one can reach another.'))),

    section('Method and full scores',
      p(`Kept: the latest review per player and game, for players with at least three they recommend. ${num(r.data.reviews)} reviews became ${num(r.data.interactions)}, ${num(r.data.positive)} of them positive. Every model was tuned the same way. Differences were tested with a paired bootstrap over players and corrected for the number of comparisons.`),
      h('details', {}, h('summary', {}, 'All scores, random split'), table(r, 'random_split')),
      h('details', {}, h('summary', {}, 'All scores, by date'), table(r, 'temporal_split')),
      h('details', {}, h('summary', {}, 'Trading accuracy for a better genre balance'),
        p('Re-ranking can match a player’s usual mix of genres. The closer the match, the lower the accuracy.'),
        h('div', { class: 'scroll', tabindex: '0', role: 'region', 'aria-label': 'Calibration' }, h('table', {},
          h('thead', {}, h('tr', {}, ...['Weight on balance', 'NDCG@10', 'Mismatch (KL)'].map(t => h('th', { scope: 'col' }, t)))),
          h('tbody', {}, ...r.calibration_sweep.map(c => h('tr', {}, h('th', { scope: 'row' }, c.lambda.toFixed(2)), h('td', {}, c[N].toFixed(4)), h('td', {}, c.miscalibration.toFixed(3)))))))),
      p('Built on ', ...linked([['EASE', 'https://arxiv.org/abs/1905.03375'], ['ACCENT explanations', 'https://arxiv.org/abs/2105.05008'],
        ['calibrated recommendations', 'https://doi.org/10.1145/3240323.3240372'], ['BPR done properly', 'https://arxiv.org/abs/2409.14217']]), '.'),
      h('p', { class: 'after__more' }, h('a', { href: '/', 'data-route': true }, 'Back to the map')))));
  return { destroy() { maps.forEach(m => m.destroy()); } };
}

/** Links joined as a sentence would join them. */
function linked(links: Array<[string, string]>): Array<Node | string> {
  return links.flatMap(([text, href], i) => [i === 0 ? '' : i === links.length - 1 ? ' and ' : ', ', h('a', { href }, text)]);
}
