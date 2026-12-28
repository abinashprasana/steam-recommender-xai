import { once } from '../lib/api';
import type { MapData } from '../world/data';
import type { View } from '../world/world';
import { coverageMap } from './coverage';
import { h } from './dom';
import { recommend } from './net';
import type { Answer } from './types';
import { change } from './words';

interface Shot { yaw: number; tilt: number; close?: number }
interface Stagehand { tell(view: View, panel: HTMLElement, shot: Shot): void; stop(): void }

// Portal 2, Terraria, Undertale, FTL
const CAST = ['620', '105600', '391540', '212680'];
const OUT = '391540';
const SHOTS: Shot[] = [{ yaw: -0.35, tilt: 0.5 }, { yaw: 0.3, tilt: 0.66 }, { yaw: -0.12, tilt: 0.95 }, { yaw: 0.12, tilt: 0.8 }];

const view = (a: Answer, out: number[] = []): View => ({
  lit: a.liked, out, places: a.recommendations.map(r => ({ item: r.item_idx, support: r.support.slice(0, 3) })),
});

/** Four steps told on the same map, then a guess and the two coverage maps. Every number is read from the data. */
export function mountStory(journey: HTMLElement, host: HTMLElement, map: MapData, stage: Stagehand) {
  const step = (title: string, ...body: Array<Node | string>) =>
    h('section', { class: 'step' }, h('div', { class: 'step__panel' }, h('h2', {}, title), ...body));
  const share = h('span', {}, 'most'), after = h('p', { class: 'step__fact', 'aria-live': 'polite' });
  const flip = h('button', { class: 'btn', type: 'button', 'aria-pressed': 'false', hidden: true, onclick: () => { dark = !dark; swap(); } }, 'Put Undertale out');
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
      h('p', {}, 'A reason is only worth giving if it changes something. Try it: the map does the sum again without that game.'), flip, after),
  ];
  journey.append(h('div', { class: 'story', id: 'how' }, ...steps));

  /* ------------------------------------------------- the guess and the maps */

  const total = map.ids.length, few = map.shown.popularity.length, many = map.shown.waypoint_off_giants.length;
  const maps = [
    coverageMap(map, map.shown.popularity, `Map with ${few} of ${total} games coloured`, true),
    coverageMap(map, map.shown.waypoint_off_giants, `Map with ${many} of ${total} games coloured`, true)];
  const figure = (el: Node, n: number, title: string, text: string) => h('figure', {}, el,
    h('figcaption', {}, h('strong', {}, `${n} games`), ` ${title}`, h('span', {}, text)));
  const pair = h('div', { class: 'coverage', 'data-waiting': true },
    figure(maps[0].el, few, 'from a most-liked list', 'The same few for everybody.'),
    figure(maps[1].el, many, 'from Waypoint, giants aside', 'Each one has somebody it was chosen for.'));
  let moved = false;
  const amount = h('output', { class: 'guess__n', for: 'guess' }, '?');
  const slider = h('input', { id: 'guess', type: 'range', min: 0, max: total, step: 10, value: total / 2, oninput: () => {
    moved = true; amount.textContent = Number(slider.value).toLocaleString('en');
  } });
  const verdict = h('p', { class: 'guess__verdict', 'aria-live': 'polite' });
  const reveal = h('button', { class: 'btn', type: 'button', onclick: () => {
    const n = Number(slider.value);
    pair.removeAttribute('data-waiting');
    guess.setAttribute('data-done', '');
    maps.forEach(m => m.play());
    verdict.textContent = `${moved ? `You said ${n.toLocaleString('en')}. ` : ''}It is ${few}. Waypoint reaches ${many}.`;
  } }, 'Show me');
  const guess = h('div', { class: 'guess' },
    h('label', { for: 'guess' }, `Guess first: of ${total.toLocaleString('en')} games, how many does a most-liked list ever show anyone?`),
    h('div', { class: 'guess__row' }, slider, amount, reveal), verdict);
  host.append(h('section', { class: 'after' },
    h('h2', {}, 'How much of the map do people ever get to see?'), guess,
    h('p', { class: 'after__text' }, 'Every coloured tile is a game that ends up in at least one player’s top ten. Point at one for its name, or press it to start there.'), pair,
    h('p', { class: 'after__more' }, h('a', { href: '/evidence', 'data-route': true }, 'See how well it works, and where it does not'))));

  /* ------------------------------------------------------------- the steps */

  const byId = new Map(map.ids.map((id, i) => [id, i]));
  const cast = CAST.map(id => byId.get(id)!), out = byId.get(OUT)!;
  const views: Array<View | null> = [{ lit: [], places: [] }, null, null, null];
  let now = -1, live = false, dark = true, full: Answer | null = null, less: Answer | null = null;

  const tell = () => { if (live && now >= 0 && views[now]) stage.tell(views[now]!, steps[now].firstElementChild as HTMLElement, SHOTS[now]); };
  function swap() {
    if (!full || !less) return;
    const name = map.names[out];
    views[3] = dark ? view(less, [out]) : view(full);
    flip.textContent = dark ? `Light ${name} again` : `Put ${name} out`;
    after.textContent = dark ? change(name, false, full.recommendations, less.recommendations) : change(name, true, less.recommendations, full.recommendations);
    if (now === 3) tell();
  }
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
      const [one, all, rest, results] = await Promise.all([
        recommend([cast[0]], [], 5), recommend(cast, [], 5), recommend(cast.filter(c => c !== out), [out], 5),
        once<{ giant_share: number }>('/api/results')]);
      full = all; less = rest;
      views[1] = view(one); views[2] = view(all);
      share.textContent = `${Math.round(results.giant_share * 100)}%`;
      flip.hidden = false;
      swap();
      tell();
    } catch { asked = false; }
  }

  return {
    ready() { live = true; tell(); },
    destroy() { watch.disconnect(); maps.forEach(m => m.destroy()); },
  };
}
