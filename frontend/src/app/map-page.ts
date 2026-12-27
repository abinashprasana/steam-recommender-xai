import { get } from '../lib/api';
import { reducedMotion } from '../lib/motion';
import { loadMap, type MapData } from '../world/data';
import type { World } from '../world/world';
import { h } from './dom';
import type { Answer, Rec } from './types';
import { change, price, reason } from './words';

const COVER = (id: string) => `https://cdn.cloudflare.steamstatic.com/steam/apps/${id}/header.jpg`;
// Portal 2, Terraria, Counter-Strike: GO, Civilization V, Rocket League, Undertale, Fallout: New Vegas, PAYDAY 2
const STARTERS = ['620', '105600', '730', '8930', '252950', '391540', '22380', '218620'];
const FIRST = 5, MORE = 10, MAX = 20;

export async function mountMapPage(host: HTMLElement): Promise<() => void> {
  /** Every chosen game, in order, and whether its beacon is lit. */
  const picks = new Map<number, boolean>();
  let map: MapData | null = null, world: World | null = null;
  let answer: Answer | null = null, showing = FIRST, asked = 0;

  const canvas = h('canvas', { class: 'world__canvas', 'aria-hidden': 'true' });
  const labels = h('div', { class: 'world__labels', 'aria-hidden': 'true' });
  const tip = h('div', { class: 'world__tip', 'aria-hidden': 'true' });
  const status = h('p', { class: 'said', 'aria-live': 'polite', 'aria-atomic': 'true' });
  const starters = h('div', { class: 'starters' });
  const beacons = h('ul', { class: 'beacons' });
  const found = h('ul', { class: 'found', id: 'found', role: 'listbox', 'aria-label': 'Matching games', hidden: true });
  const search = h('input', {
    class: 'search__box', id: 'search', type: 'text', autocomplete: 'off', placeholder: 'Search 2,610 games', role: 'combobox',
    'aria-expanded': 'false', 'aria-controls': 'found', 'aria-autocomplete': 'list',
  });
  const cards = h('ul', { class: 'cards' });
  const shelfTitle = h('h2', { class: 'shelf__title' });
  const giantsRow = h('p', { class: 'shelf__giants' });
  const more = h('button', { class: 'btn btn--quiet', type: 'button', onclick: () => { showing = showing === FIRST ? MORE : FIRST; void ask(null); } });
  const shelf = h('section', { class: 'shelf', 'aria-label': 'Recommendations', hidden: true },
    h('header', { class: 'shelf__head' }, shelfTitle, giantsRow, more), cards);
  const motion = h('button', { class: 'btn btn--icon', type: 'button', 'aria-pressed': 'false' }, 'Pause fog');
  const intro = h('div', { class: 'intro' },
    h('h1', { class: 'intro__title' }, 'Light the games you love. See what comes out of the fog.'),
    h('p', { class: 'intro__text' }, 'Every hexagon is a Steam game. Pick a few you like and the model finds others, then shows you which of yours led there.'));

  const desk = h('div', { class: 'desk' }, intro,
    h('div', { class: 'search' }, h('label', { class: 'search__label', for: 'search' }, 'Find a game you like'), search, found),
    starters, beacons, status);
  const page = h('div', { class: 'stage' },
    h('div', { class: 'world' }, canvas, labels, tip,
      h('div', { class: 'world__tools' },
        h('button', { class: 'btn btn--icon', type: 'button', onclick: () => world?.zoom(0.75) }, 'Closer'),
        h('button', { class: 'btn btn--icon', type: 'button', onclick: () => world?.zoom(1.33) }, 'Further'),
        h('button', { class: 'btn btn--icon', type: 'button', onclick: () => world?.frameAll() }, 'Whole map'),
        motion)),
    desk, shelf);
  host.replaceChildren(page);

  motion.addEventListener('click', () => {
    const off = motion.getAttribute('aria-pressed') !== 'true';
    motion.setAttribute('aria-pressed', String(off));
    motion.textContent = off ? 'Move fog' : 'Pause fog';
    world?.setAmbient(!off);
  });
  if (reducedMotion()) motion.hidden = true;

  /* ------------------------------------------------------------- actions */

  function toggle(item: number) {
    if (picks.has(item)) { picks.set(item, !picks.get(item)); void ask(item); return; }
    if (picks.size >= MAX) { status.textContent = `That is ${MAX} beacons, which is as many as the map holds. Remove one first.`; return; }
    picks.set(item, true);
    void ask(null);
  }

  function remove(item: number) { picks.delete(item); void ask(null); }

  async function ask(switched: number | null) {
    remember();
    drawBeacons();
    const lit = [...picks].filter(([, on]) => on).map(([k]) => k);
    const turn = ++asked;
    if (!lit.length) {
      answer = null; draw();
      status.textContent = picks.size ? 'Every beacon is out. Light one to see where it leads.' : '';
      return;
    }
    // The flame should catch at once, not after the network.
    world?.show({ lit, places: (answer ? places() : []).map(p => ({ ...p, support: p.support.filter(s => lit.includes(s.item_idx)) })) });
    try {
      const next = await get<Answer>('/api/recommend', {
        items: lit, hidden: [...picks.keys()].filter(k => !lit.includes(k)), n: showing, giants: 'split' });
      if (turn !== asked) return;
      const before = answer?.recommendations.slice(0, showing) ?? [];
      answer = next;
      draw();
      if (switched !== null && before.length)
        status.textContent = change(map!.names[switched], !!picks.get(switched), before, next.recommendations.slice(0, showing));
      else status.textContent = lit.length < 3
        ? `${lit.length === 1 ? 'One beacon lit.' : 'Two beacons lit.'} Add ${3 - lit.length === 1 ? 'one' : 'two'} more for picks that fit you better.`
        : 'Put a beacon out to see what it was holding up.';
    } catch (err) {
      if (turn === asked) status.textContent = `The recommendations did not load. ${(err as Error).message}`;
    }
  }

  const places = () => answer!.recommendations.slice(0, showing).map(r => ({ item: r.item_idx, support: r.support.slice(0, 3) }));

  /* ------------------------------------------------------------- drawing */

  function drawBeacons() {
    starters.hidden = picks.size > 0;
    page.toggleAttribute('data-started', picks.size > 0);
    beacons.replaceChildren(...[...picks].map(([item, on]) => {
      const name = map!.names[item];
      return h('li', { class: 'beacon', 'data-on': on },
        h('button', { class: 'beacon__switch', type: 'button', 'aria-pressed': String(on), onclick: () => toggle(item),
          onpointerenter: () => world?.setFocus(item), onpointerleave: () => world?.setFocus(null) },
          h('span', { class: 'beacon__flame', 'aria-hidden': 'true' }), name),
        h('button', { class: 'beacon__remove', type: 'button', 'aria-label': `Remove ${name}`, onclick: () => remove(item) }, '×'));
    }));
  }

  function card(r: Rec, i: number): HTMLElement {
    const why = reason(r), cost = price(r.price);
    const el = h('li', { class: 'card', style: `--i:${i}`,
      onpointerenter: () => world?.setFocus(r.item_idx), onpointerleave: () => world?.setFocus(null),
      onfocusin: () => world?.setFocus(r.item_idx), onfocusout: () => world?.setFocus(null) },
      h('img', { class: 'card__cover', src: COVER(map!.ids[r.item_idx]), alt: '', width: 460, height: 215, loading: 'lazy' }),
      h('h3', { class: 'card__name' }, r.name),
      h('p', { class: 'card__why' }, why.text),
      why.without && h('p', { class: 'card__without' }, `Otherwise: ${why.without}`),
      h('p', { class: 'card__foot' }, cost && h('span', {}, cost),
        h('a', { href: r.steam_url, target: '_blank', rel: 'noopener' }, 'See on Steam')));
    return el;
  }

  /** Tell the scene which part of it the page leaves open. */
  function place() {
    if (!world) return;
    const box = canvas.getBoundingClientRect();
    if (!matchMedia('(min-width: 900px)').matches) { world.setFree(0, 30, box.width, box.height - 10); return; }
    const left = desk.getBoundingClientRect().right - box.left;
    const bottom = shelf.hidden ? box.height - 10 : shelf.getBoundingClientRect().top - box.top;
    world.setFree(left, 66, box.width - 12, Math.min(bottom, innerHeight));
  }

  let framed = '';
  function draw() {
    shelf.hidden = !answer;
    if (!answer) { cards.replaceChildren(); place(); world?.show({ lit: [], places: [] }); world?.frameAll(); framed = ''; return; }
    const recs = answer.recommendations.slice(0, showing);
    shelfTitle.textContent = 'Out of the fog';
    giantsRow.textContent = `Too big to miss: ${answer.giants.map(g => g.name).join(', ')}`;
    more.textContent = showing === FIRST ? 'Show five more' : 'Show five';
    // Cards that stay keep their element, so only what changed moves.
    const old = new Map([...cards.children].map(c => [(c as HTMLElement).dataset.item, c as HTMLElement]));
    cards.replaceChildren(...recs.map((r, i) => {
      const el = card(r, i);
      el.dataset.item = String(r.item_idx);
      if (!old.has(el.dataset.item)) el.classList.add('card--new');
      return el;
    }));
    place();
    const p = places(), lit = [...picks].filter(([, on]) => on).map(([k]) => k);
    world?.show({ lit, places: p });
    const all = [...lit, ...p.map(q => q.item)], key = all.join();
    if (key !== framed) world?.frameItems(all);
    framed = key;
  }

  /* -------------------------------------------------------------- search */

  let marked = -1, matches: number[] = [];
  function lookup() {
    const q = search.value.trim().toLowerCase();
    matches = !q || !map ? [] : map.names
      .map((n, i) => ({ i, at: n.toLowerCase().indexOf(q) })).filter(m => m.at >= 0 && !picks.has(m.i))
      .sort((a, b) => Number(a.at > 0) - Number(b.at > 0) || map!.likes[b.i] - map!.likes[a.i]).slice(0, 7).map(m => m.i);
    marked = matches.length ? 0 : -1;
    drawFound(q);
  }
  function drawFound(q = search.value.trim()) {
    found.hidden = !q;
    search.setAttribute('aria-expanded', String(!!q));
    found.replaceChildren(...(matches.length ? matches.map((item, i) =>
      h('li', { class: 'found__item', role: 'option', id: `found-${i}`, 'aria-selected': String(i === marked),
        onpointerdown: (e: Event) => { e.preventDefault(); choose(item); } }, map!.names[item]))
      : [h('li', { class: 'found__none' }, 'No game by that name. The list ends in 2016.')]));
    if (marked >= 0) search.setAttribute('aria-activedescendant', `found-${marked}`); else search.removeAttribute('aria-activedescendant');
  }
  function choose(item: number) { search.value = ''; matches = []; drawFound(''); toggle(item); }
  search.addEventListener('input', lookup);
  search.addEventListener('blur', () => { found.hidden = true; search.setAttribute('aria-expanded', 'false'); });
  search.addEventListener('focus', () => { if (search.value) lookup(); });
  search.addEventListener('keydown', e => {
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      if (!matches.length) return;
      e.preventDefault();
      marked = (marked + (e.key === 'ArrowDown' ? 1 : -1) + matches.length) % matches.length;
      drawFound();
    } else if (e.key === 'Enter' && marked >= 0) { e.preventDefault(); choose(matches[marked]); }
    else if (e.key === 'Escape') { search.value = ''; matches = []; drawFound(''); }
  });

  /* ------------------------------------------------- address and loading */

  function remember() {
    const code = [...picks].map(([k, on]) => map!.ids[k] + (on ? '' : '-')).join('.');
    history.replaceState(null, '', code ? `?games=${code}` : location.pathname);
  }

  map = await loadMap();
  const byId = new Map(map.ids.map((id, i) => [id, i]));
  starters.replaceChildren(h('p', { class: 'starters__label' }, 'Or start with one of these'),
    ...STARTERS.flatMap(id => { const i = byId.get(id); return i === undefined ? [] : [h('button', { class: 'chip', type: 'button', onclick: () => toggle(i) }, map!.names[i])]; }));
  for (const part of (new URLSearchParams(location.search).get('games') ?? '').split('.').slice(0, MAX)) {
    const i = byId.get(part.replace('-', ''));
    if (i !== undefined) picks.set(i, !part.endsWith('-'));
  }

  const { World: Engine } = await import('../world/world');
  world = new Engine(canvas, map, {
    labels, still: reducedMotion(), onPick: toggle,
    onHover: (i, x, y) => {
      tip.toggleAttribute('data-on', i !== null);
      if (i === null) return;
      const n = map!.likes[i], box = canvas.getBoundingClientRect();
      tip.textContent = `${map!.names[i]}, liked by ${n.toLocaleString('en')} ${n === 1 ? 'player' : 'players'}`;
      tip.style.transform = `translate(${Math.min(x - box.left + 14, box.width - tip.offsetWidth - 8)}px, ${y - box.top + 18}px)`;
    },
  });
  addEventListener('resize', place);
  place();
  page.setAttribute('data-ready', '');
  if (picks.size) void ask(null); else world.frameAll(true);
  (window as unknown as { __world: World }).__world = world;
  return () => { removeEventListener('resize', place); world?.destroy(); };
}
