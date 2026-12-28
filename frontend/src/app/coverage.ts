import { Cells, cellAt, hexX, hexZ, type MapData } from '../world/data';
import { LAND } from '../world/inks';
import { h } from './dom';

export interface Coverage { el: HTMLElement; play(): void; destroy(): void }

/**
 * The catalogue seen from above, with only the given games coloured in.
 * Point at a tile for its name; press it to start from that game.
 */
export function coverageMap(map: MapData, games: number[], label: string, waiting = false): Coverage {
  const canvas = h('canvas', { class: 'coverage__map', role: 'img', 'aria-label': label });
  const tip = h('span', { class: 'world__tip', 'aria-hidden': 'true' });
  const el = h('div', { class: 'coverage__box' }, canvas, tip);
  const xs = map.q.map((q, i) => hexX(q, map.r[i])), zs = map.r.map(hexZ);
  const x0 = Math.min(...xs) - 2, x1 = Math.max(...xs) + 2, z0 = Math.min(...zs) - 2, z1 = Math.max(...zs) + 2;
  const mx = (x0 + x1) / 2, mz = (z0 + z1) / 2, far = Math.hypot(x1 - mx, z1 - mz);
  // Tiles turn up from the middle outwards.
  const when = new Map(games.map(i => [i, Math.hypot(xs[i] - mx, zs[i] - mz) / far * 0.75]));
  const at = new Cells(map);
  canvas.style.aspectRatio = `${x1 - x0} / ${z1 - z0}`;
  let shown = waiting ? 0 : 1, hover = -1, raf = 0, base: HTMLCanvasElement | null = null;

  const hex = (c: CanvasRenderingContext2D, i: number, r: number, k: number) => {
    c.beginPath();
    for (let a = 0; a < 6; a++) {
      const t = a * Math.PI / 3;
      c.lineTo((xs[i] - x0 + Math.sin(t) * r) * k, (zs[i] - z0 + Math.cos(t) * r) * k);
    }
    c.closePath();
  };
  const draw = () => {
    const w = canvas.clientWidth;
    if (!w) return;
    const dpr = Math.min(devicePixelRatio || 1, 2), k = w * dpr / (x1 - x0), W = Math.round(w * dpr), H = Math.round((z1 - z0) * k);
    if (!base || canvas.width !== W) {
      canvas.width = W; canvas.height = H;
      base = document.createElement('canvas'); base.width = W; base.height = H;
      const b = base.getContext('2d')!;
      for (const [ink, r] of [['#b3c1ca', 1.35], ['#f7fafa', 1.06]] as const) { b.fillStyle = ink; xs.forEach((_, i) => { hex(b, i, r, k); b.fill(); }); }
    }
    const c = canvas.getContext('2d')!;
    c.clearRect(0, 0, W, H);
    c.drawImage(base, 0, 0);
    c.strokeStyle = '#16243b'; c.lineWidth = Math.max(1, 0.3 * k);
    for (const [i, t] of when) {
      const p = Math.min(1, Math.max(0, (shown - t) / 0.25));
      if (!p) continue;
      hex(c, i, (i === hover ? 2.3 : 1.25) * (1 - Math.pow(1 - p, 3)), k);
      c.fillStyle = LAND[map.region[i]]; c.fill(); c.stroke();
    }
  };
  const find = (e: PointerEvent | MouseEvent) => {
    const b = canvas.getBoundingClientRect(), k = (x1 - x0) / b.width;
    const [q, r] = cellAt((e.clientX - b.left) * k + x0, (e.clientY - b.top) * k + z0);
    for (const [dq, dr] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [1, -1], [-1, 1]]) {
      const i = at.get(q + dq, r + dr);
      if (i !== undefined && when.has(i) && shown === 1) return i;
    }
    return -1;
  };
  canvas.addEventListener('pointermove', e => {
    const i = find(e), b = canvas.getBoundingClientRect();
    if (i !== hover) { hover = i; draw(); canvas.style.cursor = i < 0 ? '' : 'pointer'; tip.toggleAttribute('data-on', i >= 0); if (i >= 0) tip.textContent = map.names[i]; }
    if (i >= 0) tip.style.transform = `translate(${Math.min(e.clientX - b.left + 12, b.width - tip.offsetWidth)}px, ${e.clientY - b.top + 16}px)`;
  });
  canvas.addEventListener('pointerleave', () => { hover = -1; tip.removeAttribute('data-on'); draw(); });
  const link = h('a', { href: '/', 'data-route': true, hidden: true, tabindex: '-1', 'aria-hidden': 'true' });
  el.append(link);
  canvas.addEventListener('click', e => { const i = find(e); if (i >= 0) { link.href = `/?games=${map.ids[i]}`; link.click(); } });

  // Drawn only when it is about to be seen, so it never slows the first screen.
  const size = new ResizeObserver(draw);
  const near = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) { near.disconnect(); size.observe(canvas); } }, { rootMargin: '600px' });
  near.observe(canvas);
  return {
    el,
    play() {
      cancelAnimationFrame(raf);
      if (matchMedia('(prefers-reduced-motion: reduce)').matches) { shown = 1; draw(); return; }
      const t0 = performance.now();
      const run = (t: number) => { shown = Math.min(1, (t - t0) / 1100); draw(); if (shown < 1) raf = requestAnimationFrame(run); };
      raf = requestAnimationFrame(run);
    },
    destroy() { cancelAnimationFrame(raf); size.disconnect(); near.disconnect(); },
  };
}
