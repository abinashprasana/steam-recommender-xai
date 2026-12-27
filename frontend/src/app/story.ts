import { get } from '../lib/api';
import type { MapData } from '../world/data';
import type { View } from '../world/world';
import { coverageMap } from './coverage';
import { h } from './dom';
import { recommend } from './net';
import type { Answer } from './types';
import { change } from './words';

interface Stagehand { tell(view: View, panel: HTMLElement): void; stop(): void }

// Portal 2, Terraria, Undertale, FTL
const CAST = ['620', '105600', '391540', '212680'];
const OUT = '391540';

const view = (a: Answer): View => ({
  lit: a.liked, places: a.recommendations.map(r => ({ item: r.item_idx, support: r.support.slice(0, 3) })),
});

/** Four steps told on the same map, then the two coverage maps. Every number is read from the data. */
export function mountStory(journey: HTMLElement, host: HTMLElement, map: MapData, stage: Stagehand) {
  const step = (title: string, ...body: Array<Node | string>) =>
    h('section', { class: 'step' }, h('div', { class: 'step__panel' }, h('h2', {}, title), ...body));
  const share = h('span', {}, 'most'), after = h('p', { class: 'step__fact' });
  const steps = [
    step('Some games are mountains',
      h('p', {}, 'The 41 most-liked games stand above the fog. Everyone can see them, and an ordinary top ten is full of them: they take ', share, ' of its places.'),
      h('p', {}, 'So Waypoint names a few in passing and spends its picks on the land below.')),
    step('One beacon reaches a long way',
      h('p', {}, 'Light Portal 2 and beams run to the games its fans also liked. A thicker beam is a stronger link.'),
      h('p', {}, 'Distance on this map only means genre. The games behind a pick are often on the far side of it.')),
    step('Where beams meet, a place rises',
      h('p', {}, 'Each beam adds to a game’s score. The games with the most light are the ones you are shown.')),
    step('Put one out and look again',
      h('p', {}, 'A reason is only worth giving if it changes something. So the map does the sum again without that game.'), after),
  ];
  const story = h('div', { class: 'story', id: 'how' }, ...steps);
  journey.append(story);

  const pair = h('div', { class: 'coverage' });
  const wrap = h('section', { class: 'after' },
    h('h2', {}, 'Two ways to recommend, on the same map'),
    h('p', { class: 'after__text' }, 'Every coloured tile is a game that ends up in at least one player’s top ten.'), pair,
    h('p', { class: 'after__more' }, h('a', { href: '/evidence', 'data-route': true }, 'See how well it works, and where it does not')));
  const figure = (games: number[], title: string, text: string) => h('figure', {},
    coverageMap(map, games, `Map with ${games.length} of ${map.ids.length} games coloured`),
    h('figcaption', {}, h('strong', {}, `${games.length} games`), ` ${title}`, h('span', {}, text)));
  pair.append(
    figure(map.shown.popularity, 'from a most-liked list', 'The same few for everybody.'),
    figure(map.shown.waypoint_off_giants, 'from Waypoint, giants aside', 'Each one has somebody it was chosen for.'));
  host.append(wrap);

  const byId = new Map(map.ids.map((id, i) => [id, i]));
  const cast = CAST.map(id => byId.get(id)!), out = byId.get(OUT)!;
  const views: Array<View | null> = [{ lit: [], places: [] }, null, null, null];
  let now = -1, live = false;

  const tell = () => { if (live && now >= 0 && views[now]) stage.tell(views[now]!, steps[now].firstElementChild as HTMLElement); };
  // A step speaks when it crosses the middle of the screen.
  const watch = new IntersectionObserver(entries => {
    for (const e of entries) {
      const i = steps.indexOf(e.target as HTMLElement);
      if (e.isIntersecting) { now = i; void prepare(); tell(); }
      else if (i === now) { now = -1; if (e.boundingClientRect.top > 0) stage.stop(); }
    }
  }, { rootMargin: '-55% 0px -44% 0px' });
  steps.forEach(s => watch.observe(s));

  let asked = false;
  async function prepare() {
    if (asked) return;
    asked = true;
    try {
      const [one, all, less, results] = await Promise.all([
        recommend([cast[0]], [], 5), recommend(cast, [], 5), recommend(cast.filter(c => c !== out), [out], 5), get<{ giant_share: number }>('/api/results')]);
      views[1] = view(one); views[2] = view(all); views[3] = view(less);
      after.textContent = change(map.names[out], false, all.recommendations, less.recommendations);
      share.textContent = `${Math.round(results.giant_share * 100)}%`;
      tell();
    } catch { asked = false; }
  }

  return {
    ready() { live = true; tell(); },
    destroy() { watch.disconnect(); },
  };
}
