import { hexX, hexZ, type MapData } from '../world/data';
import { LAND } from '../world/inks';
import { h } from './dom';

/** The catalogue seen from above, with only the given games coloured in. */
export function coverageMap(map: MapData, games: number[], label: string): HTMLCanvasElement {
  const canvas = h('canvas', { class: 'coverage__map', role: 'img', 'aria-label': label });
  const on = new Set(games);
  const xs = map.q.map((q, i) => hexX(q, map.r[i])), zs = map.r.map(hexZ);
  const x0 = Math.min(...xs) - 2, x1 = Math.max(...xs) + 2, z0 = Math.min(...zs) - 2, z1 = Math.max(...zs) + 2;
  canvas.style.aspectRatio = `${x1 - x0} / ${z1 - z0}`;
  const draw = () => {
    const w = canvas.clientWidth;
    if (!w) return;
    const dpr = Math.min(devicePixelRatio || 1, 2), k = w * dpr / (x1 - x0);
    canvas.width = w * dpr; canvas.height = (z1 - z0) * k;
    const c = canvas.getContext('2d')!;
    const hex = (i: number, r: number) => {
      c.beginPath();
      for (let a = 0; a < 6; a++) {
        const t = a * Math.PI / 3;
        c.lineTo((xs[i] - x0 + Math.sin(t) * r) * k, (zs[i] - z0 + Math.cos(t) * r) * k);
      }
      c.closePath();
    };
    c.fillStyle = '#b3c1ca';
    xs.forEach((_, i) => { hex(i, 1.35); c.fill(); });
    c.fillStyle = '#f7fafa';
    xs.forEach((_, i) => { hex(i, 1.06); c.fill(); });
    c.strokeStyle = '#16243b'; c.lineWidth = Math.max(1, 0.3 * k);
    for (const i of on) { hex(i, 1.25); c.fillStyle = LAND[map.region[i]]; c.fill(); c.stroke(); }
  };
  new ResizeObserver(draw).observe(canvas);
  return canvas;
}
