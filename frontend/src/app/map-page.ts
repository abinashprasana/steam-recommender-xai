import type { Page } from '../main';
import { loadMap, type MapData } from '../world/data';
import type { Options, View, World } from '../world/world';
import { h, list } from './dom';
import { icon, key } from './icons';
import { bestOf, library, players, recommend, type Region } from './net';
import { mountStory } from './story';
import type { Answer, Rec } from './types';
import { change, reason } from './words';

const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches;

/** Three ways in, one address each. */
export type Way = 'games' | 'region' | 'player';
export const PATHS: Record<Way, string> = { games: '/', region: '/new-player', player: '/recommend' };

const COVER = (id: string) => `https://cdn.cloudflare.steamstatic.com/steam/apps/${id}/header.jpg`;
/** Set to false to show no Steam artwork; the region prints take its place. */
const STEAM_COVERS = true;
// Portal 2, Terraria, Counter-Strike: GO, Civilization V, Rocket League, Undertale, Fallout: New Vegas, PAYDAY 2
const STARTERS = ['620', '105600', '730', '8930', '252950', '391540', '22380', '218620'];
/** Three games from different corners of the map, drawn from the better-known ones. */
function threeAtRandom(map: MapData): number[] {
  const pool = map.giants.concat(map.likes.flatMap((n, i) => (n >= 40 && n < 100 ? [i] : [])));
  const out: number[] = [], seen = new Set<number>();
  while (out.length < 3) {
    const i = pool[Math.floor(Math.random() * pool.length)];
    if (seen.has(map.region[i])) continue;
    seen.add(map.region[i]);
    out.push(i);
  }
  return out;
}

const FIRST = 5, MORE = 10, MAX = 20;

/** The one map, kept between pages. */
let shared: { world: World; canvas: HTMLCanvasElement; labels: HTMLElement } | null = null;

export const slug = (region: string) => region.toLowerCase().replace(/\W+/g, '-');

export async function mountMapPage(host: HTMLElement, way: Way): Promise<Page> {
  /** Every chosen game, in order, and whether its beacon is lit. */
  const picks = new Map<number, boolean>();
  /** Games a sample player already knows and did not like. Never suggested. */
  let known: number[] = [];
  const regions = new Set<string>();
  let map!: MapData, world: World | null = null, ended = false;
  let answer: Answer | null = null, best: Region[] = [], showing = FIRST, asked = 0, withGiants = false;
  let telling = false;                                  // the story has the map

  const out = () => [...picks].filter(([, on]) => !on).map(([k]) => k);
  const lit = () => [...picks].filter(([, on]) => on).map(([k]) => k);

  /* ----------------------------------------------------------- the page */

  const canvas = shared?.canvas ?? h('canvas', { class: 'world__canvas', 'aria-hidden': 'true' });
  const labels = shared?.labels ?? h('div', { class: 'world__labels', 'aria-hidden': 'true' });
  const tip = h('div', { class: 'world__tip', 'aria-hidden': 'true' });
  const status = h('p', { class: 'said', 'aria-live': 'polite', 'aria-atomic': 'true' });
  const starters = h('div', { class: 'starters' });
  const beacons = h('ul', { class: 'beacons' });
  const found = h('ul', { class: 'found', id: 'found', role: 'listbox', 'aria-label': 'Matching games', hidden: true });
  const search = h('input', {
    class: 'search__box', id: 'search', type: 'text', autocomplete: 'off', placeholder: 'Portal, Civilization, FTL…', role: 'combobox',
    'aria-expanded': 'false', 'aria-controls': 'found', 'aria-autocomplete': 'list',
  });
  const searchField = h('div', { class: 'search' },
    h('label', { class: 'search__label', for: 'search' }, 'Find a game you like'), search, found);
  const chooser = h('div', { class: 'chooser', hidden: true });
  const cards = h('ol', { class: 'cards' });
  const shelfTitle = h('h2', { class: 'shelf__title' }, 'Out of the fog');
  const giantsRow = h('p', { class: 'shelf__giants' });
  const more = h('button', { class: 'btn btn--small', type: 'button', onclick: () => { showing = showing === FIRST ? MORE : FIRST; void ask(null); } });
  const giantsBox = h('input', { type: 'checkbox', onchange: () => { withGiants = giantsBox.checked; void ask(null); } });
  const giantsToggle = h('label', { class: 'check' }, giantsBox, 'Mix in the giants');
  const copy = h('button', { class: 'btn btn--small btn--link', type: 'button', onclick: share }, icon.link(), 'Copy link');
  const shelf = h('section', { class: 'shelf', 'aria-label': 'Recommendations', hidden: true },
    h('header', { class: 'shelf__head' }, shelfTitle, giantsRow, h('div', { class: 'shelf__tools' }, giantsToggle, more, copy)), cards);

  const tool = (name: string, mark: SVGElement, act: () => void) =>
    h('button', { class: 'tool', type: 'button', 'aria-label': name, title: name, onclick: act }, mark);
  const compass = icon.compass();
  const motion = tool('Pause the fog', icon.pause(), () => {
    const off = motion.dataset.off === undefined;
    motion.toggleAttribute('data-off', off);
    motion.replaceChildren(off ? icon.play() : icon.pause());
    const name = off ? 'Move the fog' : 'Pause the fog';
    motion.setAttribute('aria-label', name); motion.title = name;
    world?.setAmbient(!off);
  });
  motion.hidden = reducedMotion();

  const legend = h('ul', { class: 'legend', 'aria-label': 'How to read the map' },
    ...([[key.mountain, 'The 41 most-liked games'], [key.land, 'Everything else, by genre'],
      [key.beacon, 'A game you like'], [key.beam, 'What it leads to']] as Array<[() => SVGElement, string]>)
      .map(([mark, words]) => h('li', {}, mark(), words)));

  const title = { games: 'Light the games you love. See what comes out of the fog.',
    region: 'New here? Pick the land you like the look of.', player: 'See the map through someone else’s library.' }[way];
  const words = { games: 'Every hexagon is a Steam game. Pick a few you like and the model finds others, then shows which of yours led there.',
    region: 'With no games to go on, the best guide is what other players thought. Choose one or more genres.',
    player: 'These are real players from the data, under made-up names. Pick one, then put their beacons out one by one.' }[way];
  const ways = h('nav', { class: 'ways', 'aria-label': 'Ways to start' },
    ...([['games', 'My games'], ['region', 'A genre'], ['player', 'Sample player']] as Array<[Way, string]>).map(([w, name]) =>
      h('a', { href: PATHS[w], 'data-route': true, 'aria-current': w === way ? 'page' : undefined }, name)));
  const desk = h('div', { class: 'desk' },
    h('div', { class: 'intro' }, h('h1', { class: 'intro__title' }, title), h('p', { class: 'intro__text' }, words)),
    ways, way === 'games' ? searchField : chooser, starters, beacons, status);
  const stage = h('div', { class: 'stage' }, desk, shelf);
  const journey = h('div', { class: 'journey' },
    h('div', { class: 'world' }, canvas, labels, tip, legend,
      h('div', { class: 'world__tools' },
        tool('Zoom in', icon.closer(), () => world?.zoom(0.75)), tool('Zoom out', icon.further(), () => world?.zoom(1.33)),
        tool('Show the whole map', compass, () => world?.frameAll()), motion)),
    stage);
  host.replaceChildren(journey);

  /* ------------------------------------------------------------- actions */

  function toggle(item: number) {
    if (way === 'region') return;
    if (telling) scrollTo({ top: 0 });
    if (picks.has(item)) { picks.set(item, !picks.get(item)); void ask(item); return; }
    if (picks.size >= MAX) { status.textContent = `That is ${MAX} beacons, as many as the map holds. Remove one first.`; return; }
    picks.set(item, true);
    void ask(null);
  }

  function remove(item: number) {
    const at = [...picks.keys()].indexOf(item);
    picks.delete(item);
    void ask(null);
    // The button is gone, so put the keyboard somewhere sensible.
    const left = beacons.querySelectorAll<HTMLElement>('.beacon__remove');
    (left[Math.min(at, left.length - 1)] ?? search).focus();
  }

  /** Take a recommendation up as a beacon of your own. */
  function adopt(item: number) {
    if (way !== 'region') { toggle(item); return; }
    const a = h('a', { href: `/?games=${map.ids[item]}`, 'data-route': true });
    host.append(a);
    a.click();
  }

  function visit(item: number) {
    world?.visit(item);
    framed = '-';
    if (!wide.matches) return;
    scrollTo({ top: 0 });
  }

  async function ask(switched: number | null) {
    remember();
    drawBeacons();
    const on = lit(), turn = ++asked;
    if (way === 'region') return askRegions(turn);
    if (!on.length) {
      answer = null; draw();
      status.textContent = picks.size ? 'Every beacon is out. Light one to see where it leads.' : '';
      return;
    }
    // The flame should catch at once, not after the network.
    if (!telling) world?.show({ lit: on, out: out(), places: places().map(p => ({ ...p, support: p.support.filter(s => on.includes(s.item_idx)) })) });
    try {
      const off = [...picks.keys()].filter(k => !picks.get(k));
      const next = await recommend(on, [...off, ...known], showing, withGiants);
      if (turn !== asked || ended) return;
      const before = answer?.recommendations ?? [];
      answer = next;
      draw();
      status.textContent = switched !== null && before.length ? change(map.names[switched], !!picks.get(switched), before, next.recommendations)
        : on.length < 3 ? `${on.length === 1 ? 'One beacon is' : 'Two beacons are'} lit. Add ${on.length === 2 ? 'one' : 'two'} more for picks that fit you better.`
        : 'Put a beacon out to see what it was holding up.';
    } catch (err) {
      if (turn === asked) status.textContent = `The recommendations did not load. ${(err as Error).message}`;
    }
  }

  async function askRegions(turn: number) {
    if (!regions.size) { best = []; draw(); status.textContent = ''; return; }
    try {
      const games = await bestOf([...regions]);
      if (turn !== asked || ended) return;
      best = games;
      draw();
      status.textContent = regions.size > 1 ? `Games in ${list([...regions])} come first when they match more than one.` : 'Know one of these already? Start from it under My games.';
    } catch (err) {
      if (turn === asked) status.textContent = `The games did not load. ${(err as Error).message}`;
    }
  }

  async function loadPlayer(id: string) {
    const turn = ++asked;
    chooser.querySelectorAll('[data-player]').forEach(b => b.setAttribute('aria-pressed', String((b as HTMLElement).dataset.player === id)));
    try {
      const lib = await library(id);
      if (turn !== asked || ended) return;
      picks.clear();
      lib.liked.slice(0, MAX).forEach(i => picks.set(i, true));
      known = lib.history.map(g => g.idx).filter(i => !lib.liked.includes(i));
      history.replaceState(null, '', `?player=${encodeURIComponent(id)}`);
      void ask(null);
    } catch (err) { if (turn === asked) status.textContent = `That player did not load. ${(err as Error).message}`; }
  }

  async function share() {
    try { await navigator.clipboard.writeText(location.href); copy.lastChild!.textContent = 'Copied'; }
    catch { copy.lastChild!.textContent = 'Copy it from the address bar'; }
    setTimeout(() => { copy.lastChild!.textContent = 'Copy link'; }, 2200);
  }

  const places = (): View['places'] => (way === 'region'
    ? best.slice(0, showing).map(g => ({ item: g.item_idx, support: [] }))
    : (answer?.recommendations ?? []).map(r => ({ item: r.item_idx, support: r.support.slice(0, 3) })));

  /* ------------------------------------------------------------- drawing */

  const point = (item: number) => ({
    onpointerenter: () => { if (!telling) world?.setFocus(item); }, onpointerleave: () => { if (!telling) world?.setFocus(null); },
    onfocusin: () => { if (!telling) world?.setFocus(item); }, onfocusout: () => { if (!telling) world?.setFocus(null); },
  });

  function drawBeacons() {
    starters.hidden = way !== 'games' || picks.size > 0;
    stage.toggleAttribute('data-started', picks.size > 0 || regions.size > 0);
    const held = document.activeElement?.closest<HTMLElement>('.beacon')?.dataset.item;
    beacons.replaceChildren(...[...picks].map(([item, on]) => {
      const name = map.names[item];
      return h('li', { class: 'beacon', 'data-on': on, 'data-item': item, ...point(item) },
        h('button', { class: 'beacon__switch', type: 'button', 'aria-pressed': String(on), onclick: () => toggle(item) },
          h('span', { class: 'beacon__flame', 'aria-hidden': 'true' }), name),
        h('button', { class: 'beacon__remove', type: 'button', 'aria-label': `Remove ${name}`, onclick: () => remove(item) }, '×'));
    }));
    if (held) beacons.querySelector<HTMLElement>(`[data-item="${held}"] .beacon__switch`)?.focus();
  }

  function card(item: number, name: string, i: number, body: Node[], url: string): HTMLElement {
    const region = map.regions[map.region[item]], steam = STEAM_COVERS && !map.no_cover.includes(item);
    const own = region === 'Other' ? 'adventure' : slug(region);
    return h('li', { class: 'card', style: `--i:${i}`, 'data-item': item, ...point(item) },
      h('div', { class: 'card__top' },
        h('img', { class: 'card__cover', src: steam ? COVER(map.ids[item]) : `/prints/${own}.webp`, alt: '', width: 460, height: 215, decoding: 'async' }),
        h('button', { class: 'card__find', type: 'button', 'aria-label': `Find ${name} on the map`, title: 'Find on the map', onclick: () => visit(item) }, icon.find())),
      h('h3', { class: 'card__name' }, name), h('div', { class: 'card__body' }, ...body),
      h('div', { class: 'card__foot' },
        h('button', { class: 'card__like', type: 'button', 'aria-label': `I like this too: ${name}`, onclick: () => adopt(item) }, icon.flame(), 'I like this too'),
        h('a', { href: url, target: '_blank', rel: 'noopener', 'aria-label': `Steam page for ${name}` }, 'Steam')));
  }

  function recCard(r: Rec, i: number) {
    const why = reason(r);
    return card(r.item_idx, r.name, i, [h('p', {}, why.text),
      ...(why.without ? [h('p', { class: 'card__without' }, `Otherwise: ${why.without}`)] : [])], r.steam_url);
  }

  let settle = 0;
  function onResize() { clearTimeout(settle); settle = window.setTimeout(resized, 120); }

  let framed = '';
  function draw() {
    const shown = way === 'region' ? best.slice(0, showing).map((g, i) => card(g.item_idx, g.name, i,
      [h('p', {}, `${g.sentiment || 'Few'} reviews when the data was collected.`)], `https://store.steampowered.com/app/${map.ids[g.item_idx]}/`))
      : (answer?.recommendations ?? []).map(recCard);
    shelf.hidden = !shown.length;
    legend.hidden = !!shown.length;
    shelfTitle.textContent = way === 'region' ? `Best of ${list([...regions])}` : 'Out of the fog';
    giantsRow.hidden = way === 'region' || withGiants;
    giantsRow.textContent = answer?.giants ? `Too big to miss: ${answer.giants.map(g => g.name).join(', ')}` : '';
    giantsToggle.hidden = way === 'region';
    more.textContent = showing === FIRST ? 'Show ten' : 'Show five';
    const old = new Set([...cards.children].map(c => (c as HTMLElement).dataset.item));
    shown.forEach(el => { if (!old.has(el.dataset.item)) el.classList.add('card--new'); });
    cards.replaceChildren(...shown);
    if (!telling) aim();
  }

  /** Point the map at the visitor's own answer. */
  function aim() {
    place();
    const p = places(), on = lit();
    world?.show({ lit: on, out: out(), places: p });
    const all = [...on, ...p.map(q => q.item)], now = all.join();
    if (now !== framed) { if (all.length) world?.frameItems(all); else world?.frameAll(); }
    framed = now;
  }

  const wide = matchMedia('(min-width: 900px)');
  /** Tell the scene which part of it the page leaves open. */
  function place(panel: HTMLElement | null = null) {
    if (!world) return;
    const w = canvas.clientWidth, tall = canvas.clientHeight;
    if (!wide.matches) { world.setFree(0, 64, w, tall - 8); return; }
    const left = (panel ?? desk).getBoundingClientRect().right - canvas.getBoundingClientRect().left;
    const cut = panel || shelf.hidden ? tall - 10 : shelf.offsetTop;
    world.setFree(left + 8, 74, w - 12, Math.max(tall * 0.5, Math.min(cut, tall)));
  }

  /* -------------------------------------------------------------- search */

  let marked = -1, matches: number[] = [];
  function lookup() {
    const q = search.value.trim().toLowerCase();
    // A match at the start of any word beats one inside a word; then the better known game.
    matches = !q ? [] : map.names.flatMap((n, i) => {
      const at = n.toLowerCase().indexOf(q);
      return at < 0 || picks.has(i) ? [] : [{ i, inside: at > 0 && /[a-z0-9]/i.test(n[at - 1]) }];
    }).sort((x, y) => Number(x.inside) - Number(y.inside) || map.likes[y.i] - map.likes[x.i]).slice(0, 7).map(m => m.i);
    marked = matches.length ? 0 : -1;
    drawFound(q);
  }
  function drawFound(q = search.value.trim()) {
    found.hidden = !q;
    search.setAttribute('aria-expanded', String(!!q));
    found.replaceChildren(...(matches.length ? matches.map((item, i) =>
      h('li', { class: 'found__item', role: 'option', id: `found-${i}`, 'aria-selected': String(i === marked),
        onpointerdown: (e: Event) => { e.preventDefault(); choose(item); } }, map.names[item]))
      : [h('li', { class: 'found__none' }, 'No game by that name. The data ends in 2016.')]));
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
    if (way === 'games') {
      const code = [...picks].map(([k, on]) => map.ids[k] + (on ? '' : '-')).join('.');
      history.replaceState(null, '', code ? `?games=${code}` : location.pathname);
    } else if (way === 'region') {
      const code = [...regions].map(r => `genre=${encodeURIComponent(r)}`).join('&');
      history.replaceState(null, '', code ? `?${code}` : location.pathname);
    }
  }

  map = await loadMap();
  if (!host.isConnected) return { destroy() {} };
  const query = new URLSearchParams(location.search);
  if (way === 'games') {
    const byId = new Map(map.ids.map((id, i) => [id, i]));
    starters.replaceChildren(h('p', { class: 'starters__label' }, 'Or start with one of these'),
      ...STARTERS.flatMap(id => { const i = byId.get(id); return i === undefined ? [] : [h('button', { class: 'chip', type: 'button', onclick: () => toggle(i) }, map.names[i])]; }),
      h('button', { class: 'chip chip--dark', type: 'button', onclick: () => { threeAtRandom(map).forEach(i => picks.set(i, true)); void ask(null); } }, 'Light three for me'));
    for (const part of (query.get('games') ?? '').split('.').slice(0, MAX)) {
      const i = byId.get(part.replace('-', ''));
      if (i !== undefined) picks.set(i, !part.endsWith('-'));
    }
  } else if (way === 'region') {
    chooser.hidden = false; chooser.classList.add('chooser--prints');
    query.getAll('genre').filter(g => map.regions.includes(g) && g !== 'Other').forEach(g => regions.add(g));
    chooser.replaceChildren(...map.regions.filter(r => r !== 'Other').map(r => {
      const b = h('button', { class: 'print', type: 'button', 'aria-pressed': String(regions.has(r)), onclick: () => {
        if (!regions.delete(r)) regions.add(r);
        b.setAttribute('aria-pressed', String(regions.has(r)));
        void ask(null);
      } }, h('img', { src: `/prints/${slug(r)}.webp`, alt: '', width: 320, height: 240, loading: 'lazy' }), h('span', {}, r));
      return b;
    }));
  } else {
    chooser.hidden = false;
    void players().then(ps => chooser.replaceChildren(...ps.map(p =>
      h('button', { class: 'person', type: 'button', 'data-player': p.id, 'aria-pressed': String(p.id === query.get('player')), onclick: () => void loadPlayer(p.id) },
        h('strong', {}, p.display), h('span', {}, `${p.taste.replace(' · ', ', ')}. ${p.history_size} games`)))))
      .catch(err => { status.textContent = `The players did not load. ${(err as Error).message}`; });
  }

  // The words are usable before the scene arrives.
  drawBeacons();
  const story = way === 'games' ? mountStory(journey, host, map, {
    tell(view, panel, shot) {
      telling = legend.hidden = true;
      place(panel);
      world?.show(view);
      const all = [...view.lit, ...view.places.map(p => p.item)];
      if (all.length) world?.frameItems(all); else world?.frameAll();
      world?.angle(shot.yaw, shot.tilt);
    },
    stop() { if (!telling) return; telling = false; framed = '-'; world?.angle(0, 0.86); draw(); },
  }) : null;

  const destroy = () => {
    ended = true;
    removeEventListener('resize', onResize);
    story?.destroy();
    world?.rest();
  };
  const { World: Engine } = await import('../world/world');
  if (!host.isConnected) { story?.destroy(); return { destroy() {} }; }
  const options: Options = {
    labels, still: reducedMotion(), onPick: toggle,
    onTurn: yaw => { compass.style.transform = `rotate(${yaw}rad)`; },
    onHover: (i, x, y) => {
      tip.toggleAttribute('data-on', i !== null);
      if (i === null) return;
      const n = map.likes[i], box = canvas.getBoundingClientRect();
      tip.textContent = `${map.names[i]}, liked by ${n.toLocaleString('en')} ${n === 1 ? 'player' : 'players'}`;
      tip.style.transform = `translate(${Math.min(x - box.left + 14, box.width - tip.offsetWidth - 8)}px, ${y - box.top + 18}px)`;
    },
  };
  const first = !shared;
  try {
    shared ??= { world: new Engine(canvas, map, options), canvas, labels };
    world = shared.world;
    world.bind(options);
  }
  catch {
    // No WebGL. Everything but the picture still works.
    desk.append(h('p', { class: 'flat' }, 'This browser cannot draw the 3D map. The recommendations and reasons below are the same.'));
  }
  function resized() { place(); if (!telling) { framed = '-'; aim(); } }
  addEventListener('resize', onResize);
  place();
  if (first) world?.arrive(); else world?.frameAll();
  if (way === 'player' && query.get('player')) void loadPlayer(query.get('player')!);
  else if (picks.size || regions.size) void ask(null);
  story?.ready();
  await world?.ready;
  journey.setAttribute('data-ready', '');
  if (import.meta.env.MODE !== 'production' || location.hostname === 'localhost') Object.assign(window, { __world: world });
  return { destroy };
}
