import '@fontsource-variable/national-park/index.css';
import '@fontsource-variable/atkinson-hyperlegible-next/index.css';
import './styles/site.css';

export interface Page { destroy(): void }
interface Route { title: string; mount(host: HTMLElement): Promise<Page> }

const map = (way: 'games' | 'region' | 'player') => (host: HTMLElement) =>
  import('./app/map-page').then(m => m.mountMapPage(host, way));

const ROUTES: Record<string, Route> = {
  '/': { title: 'Waypoint: see which Steam games come out of the fog', mount: map('games') },
  '/new-player': { title: 'Start from a genre · Waypoint', mount: map('region') },
  '/recommend': { title: 'Sample players · Waypoint', mount: map('player') },
  '/evidence': { title: 'How well it works · Waypoint', mount: host => import('./app/evidence').then(m => m.mountEvidence(host)) },
};

const app = document.getElementById('app')!;
const links = [...document.querySelectorAll<HTMLAnchorElement>('.nav__link')];
let page: Page | null = null, turn = 0, shown = '';

async function go(path: string) {
  const mine = ++turn, at = path in ROUTES ? path : '/';
  page?.destroy();
  page = null;
  shown = at;
  document.title = ROUTES[at].title;
  document.body.dataset.page = at === '/evidence' ? 'evidence' : 'map';
  links.forEach(a => a.toggleAttribute('data-here', at === '/evidence' ? a.pathname === at : a.pathname === '/'));
  links.forEach(a => (a.hasAttribute('data-here') ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  app.replaceChildren();
  try {
    const next = await ROUTES[at].mount(app);
    if (mine === turn) page = next; else next.destroy();
  } catch (err) {
    if (mine !== turn) return;
    const p = document.createElement('p');
    p.className = 'broken';
    p.textContent = `This page did not load. ${(err as Error).message}`;
    app.replaceChildren(p);
  }
}

document.addEventListener('click', e => {
  const a = (e.target as Element).closest<HTMLAnchorElement>('a[data-route]');
  if (!a || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey || e.button) return;
  e.preventDefault();
  history.pushState(null, '', a.href);
  scrollTo({ top: 0, behavior: 'instant' });
  void go(a.pathname);
  app.focus({ preventScroll: true });
});
addEventListener('popstate', () => { if (location.pathname !== shown || shown === '/') void go(location.pathname); });

void go(location.pathname);
