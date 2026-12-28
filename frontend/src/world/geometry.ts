import {
  BoxGeometry, BufferAttribute, BufferGeometry, ConeGeometry, CylinderGeometry,
  ExtrudeGeometry, IcosahedronGeometry, Path, Shape, TorusGeometry,
} from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { INK, rgb } from './inks';

/** Small models built from primitives. Each part carries its ink as a vertex colour. */
type Part = [BufferGeometry, string, (g: BufferGeometry) => unknown, Move?];
/** How a part moves in the wind: turn or flutter, and the point it hangs from. */
type Move = [kind: 1 | 2, x: number, y: number];

function assemble(parts: Part[]): BufferGeometry {
  const ready = parts.map(([g, ink, move, wind]) => {
    const flat = g.index ? g.toNonIndexed() : g;
    move(flat);
    flat.deleteAttribute('uv');
    const n = flat.attributes.position.count;
    const c = rgb(ink);
    const colours = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) colours.set(c, i * 3);
    flat.setAttribute('color', new BufferAttribute(colours, 3));
    const sway = new Float32Array(n * 4);
    if (wind) for (let i = 0; i < n; i++) sway.set(wind, i * 4);
    flat.setAttribute('aMove', new BufferAttribute(sway, 4));
    return flat;
  });
  const out = mergeGeometries(ready);
  ready.forEach(g => g.dispose());
  return out;
}

const box = (w: number, h: number, d: number) => new BoxGeometry(w, h, d);
const rod = (top: number, bottom: number, h: number, sides = 6) => new CylinderGeometry(top, bottom, h, sides);
const cone = (r: number, h: number, sides = 6) => new ConeGeometry(r, h, sides);
const at = (x: number, y: number, z: number) => (g: BufferGeometry) => g.translate(x, y, z);

/** A rod between two points, for legs and spars. */
function strut(a: number[], b: number[], r: number, ink: string): Part {
  const [dx, dy, dz] = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
  const len = Math.hypot(dx, dy, dz);
  return [rod(r, r, len, 5), ink, g => {
    g.rotateX(Math.acos(dy / len));
    g.rotateY(Math.atan2(dx, dz));
    g.translate((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2);
  }];
}

const PINE = '#3f6b57', LEAF = '#7f9a4e', STONE = '#9aa5ae', SAND = '#d9c08a', CLOTH = '#e8dfc8', BRICK = '#a9634a';

/** One prop per region, in the order of REGIONS. About 1.6 units tall, base at y = 0. */
export function props(): BufferGeometry[] {
  return [
    // Racing: finish gantry with a chequered board
    assemble([
      [rod(0.06, 0.06, 1.5), INK.slate, at(-0.6, 0.75, 0)], [rod(0.06, 0.06, 1.5), INK.slate, at(0.6, 0.75, 0)],
      ...[0, 1, 2, 3, 4, 5].flatMap(i => [0, 1].map(j => [box(0.22, 0.2, 0.08),
        (i + j) % 2 ? INK.snow : INK.ink, at(-0.55 + i * 0.22, 1.3 + j * 0.2, 0)] as Part)),
    ]),
    // Sports: floodlight mast
    assemble([
      [rod(0.05, 0.09, 1.7), INK.slate, at(0, 0.85, 0)], [box(0.8, 0.42, 0.1), INK.ink, at(0, 1.75, 0)],
      ...[-0.24, 0, 0.24].map(x => [box(0.17, 0.28, 0.06), INK.snow, at(x, 1.75, 0.08)] as Part),
    ]),
    // Massively multiplayer: a camp of tents
    assemble([
      [cone(0.62, 0.95, 4), CLOTH, at(-0.25, 0.47, 0.1)], [cone(0.42, 0.7, 4), CLOTH, at(0.5, 0.35, -0.2)],
      [rod(0.02, 0.02, 0.5, 4), INK.ink, at(-0.25, 1.1, 0.1)], [new BoxGeometry(0.4, 0.17, 0.02, 4), BRICK, at(-0.05, 1.26, 0.1), [2, -0.25, 1.26]],
    ]),
    // Strategy: a keep with a banner
    assemble([
      [box(0.85, 1.05, 0.85), STONE, at(0, 0.52, 0)],
      ...[[-1, -1], [-1, 1], [1, -1], [1, 1]].map(([x, z]) => [box(0.24, 0.24, 0.24), STONE, at(x * 0.31, 1.15, z * 0.31)] as Part),
      [rod(0.025, 0.025, 0.8, 4), INK.ink, at(0, 1.4, 0)], [new BoxGeometry(0.6, 0.27, 0.02, 5), BRICK, at(0.31, 1.66, 0), [2, 0, 1.66]],
    ]),
    // Simulation: windmill
    assemble([
      [rod(0.28, 0.46, 1.2, 8), CLOTH, at(0, 0.6, 0)], [cone(0.36, 0.4, 8), BRICK, at(0, 1.4, 0)],
      ...[0, 1, 2, 3].map(i => [box(0.12, 0.85, 0.03), INK.snow,
        g => g.translate(0, 0.5, 0).rotateZ(i * Math.PI / 2 + 0.4).translate(0, 1.2, 0.42), [1, 0, 1.2]] as Part),
    ]),
    // RPG: a broken arch
    assemble([
      [box(0.28, 1.35, 0.3), STONE, at(-0.45, 0.67, 0)], [box(0.28, 0.95, 0.3), STONE, at(0.45, 0.47, 0)],
      [box(0.75, 0.24, 0.32), STONE, g => g.rotateZ(-0.12).translate(-0.2, 1.42, 0)],
      [box(0.34, 0.24, 0.3), STONE, g => g.rotateY(0.6).translate(0.75, 0.12, 0.35)],
    ]),
    // Casual: round trees
    assemble([
      [rod(0.07, 0.09, 0.6), INK.wood, at(-0.2, 0.3, 0)], [new IcosahedronGeometry(0.48, 1), LEAF, at(-0.2, 0.95, 0)],
      [rod(0.05, 0.07, 0.4), INK.wood, at(0.45, 0.2, 0.2)], [new IcosahedronGeometry(0.32, 1), LEAF, at(0.45, 0.62, 0.2)],
    ]),
    // Adventure: pines
    assemble([
      [rod(0.07, 0.09, 0.4), INK.wood, at(0, 0.2, 0)], [cone(0.52, 0.9), PINE, at(0, 0.75, 0)], [cone(0.36, 0.75), PINE, at(0, 1.25, 0)],
      [rod(0.05, 0.07, 0.3), INK.wood, at(0.55, 0.15, 0.25)], [cone(0.34, 0.85), PINE, at(0.55, 0.65, 0.25)],
    ]),
    // Action: red rock stacks
    assemble([
      [rod(0.24, 0.42, 1.3, 5), BRICK, at(-0.15, 0.65, 0)], [rod(0.36, 0.28, 0.3, 5), '#c98a63', at(-0.15, 1.42, 0)],
      [rod(0.16, 0.28, 0.7, 5), BRICK, at(0.45, 0.35, 0.2)],
    ]),
    // Indie: mushrooms
    assemble([
      [rod(0.1, 0.14, 0.8), CLOTH, at(-0.1, 0.4, 0)], [cone(0.5, 0.48, 9), '#7d6fa6', at(-0.1, 0.98, 0)],
      [rod(0.06, 0.09, 0.45), CLOTH, at(0.48, 0.22, 0.15)], [cone(0.3, 0.3, 9), '#7d6fa6', at(0.48, 0.58, 0.15)],
    ]),
    // Other: standing stones
    assemble([
      [box(0.34, 1.15, 0.22), STONE, g => g.rotateZ(0.08).translate(-0.3, 0.57, 0)],
      [box(0.3, 0.8, 0.22), SAND, g => g.rotateZ(-0.1).translate(0.35, 0.4, 0.15)],
    ]),
  ];
}

/** Mountain, unit height and unit radius. The shader adds the snow line. */
export function mountain(variant: number): BufferGeometry {
  const g = new ConeGeometry(1, 1, 11, 6).toNonIndexed();
  g.translate(0, 0.5, 0);
  const p = g.attributes.position;
  const ridges = [3, 4, 5][variant];
  for (let i = 0; i < p.count; i++) {
    const [x, y, z] = [p.getX(i), p.getY(i), p.getZ(i)];
    const a = Math.atan2(z, x), r = Math.hypot(x, z);
    if (r < 1e-4) { p.setXYZ(i, 0.09 * Math.sin(variant * 2.1), y, 0.07 * Math.cos(variant * 1.7)); continue; }
    const ridge = 1 + 0.2 * Math.cos(a * ridges + y * 3 + variant) + 0.1 * Math.sin(a * 7 + y * 9 + variant * 2);
    const slope = Math.pow(1 - y, 1.28) / Math.max(1 - y, 1e-3);     // concave, as eroded peaks are
    p.setXYZ(i, x * ridge * slope, y + 0.045 * Math.sin(a * 5 + variant * 3) * (1 - y), z * ridge * slope);
  }
  const n = p.count, c = rgb(INK.rock), colours = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) colours.set(c, i * 3);
  g.setAttribute('color', new BufferAttribute(colours, 3));
  g.deleteAttribute('uv');
  smoothNormals(g);
  return g;
}

/** Normals shared between coincident corners, so an outline shell has no gaps. */
export function smoothNormals(g: BufferGeometry): void {
  const p = g.attributes.position;
  const key = (i: number) => `${p.getX(i).toFixed(3)},${p.getY(i).toFixed(3)},${p.getZ(i).toFixed(3)}`;
  g.computeVertexNormals();
  const n = g.attributes.normal;
  const sum = new Map<string, number[]>();
  for (let i = 0; i < p.count; i++) {
    const s = sum.get(key(i)) ?? [0, 0, 0];
    s[0] += n.getX(i); s[1] += n.getY(i); s[2] += n.getZ(i);
    sum.set(key(i), s);
  }
  for (let i = 0; i < p.count; i++) {
    const [x, y, z] = sum.get(key(i))!;
    const l = Math.hypot(x, y, z) || 1;
    n.setXYZ(i, x / l, y / l, z / l);
  }
}

/** Fire beacon: three timber legs, a mast and an iron basket. The basket rim is at y = FIRE. */
export const FIRE = 4.5;
export function beacon(): BufferGeometry {
  const legs = [0, 1, 2].map(i => {
    const a = i * Math.PI * 2 / 3 + 0.5;
    return strut([Math.cos(a) * 1.15, 0, Math.sin(a) * 1.15], [0, 3.3, 0], 0.1, INK.wood);
  });
  const ties = [0, 1, 2].map(i => {
    const a = i * Math.PI * 2 / 3 + 0.5, b = a + Math.PI * 2 / 3;
    return strut([Math.cos(a) * 0.72, 1.25, Math.sin(a) * 0.72], [Math.cos(b) * 0.72, 1.25, Math.sin(b) * 0.72], 0.06, INK.wood);
  });
  const ribs = Array.from({ length: 8 }, (_, i) => {
    const a = i * Math.PI / 4;
    return strut([Math.cos(a) * 0.26, 3.55, Math.sin(a) * 0.26], [Math.cos(a) * 0.62, FIRE, Math.sin(a) * 0.62], 0.05, INK.ink);
  });
  const g = assemble([
    ...legs, ...ties, ...ribs,
    [rod(0.09, 0.09, 1.4), INK.wood, at(0, 2.9, 0)],
    [rod(0.3, 0.2, 0.14, 8), INK.ink, at(0, 3.55, 0)],
    [new TorusGeometry(0.62, 0.06, 4, 12), INK.ink, t => t.rotateX(Math.PI / 2).translate(0, FIRE, 0)],
    [new TorusGeometry(0.46, 0.045, 4, 12), INK.ink, t => t.rotateX(Math.PI / 2).translate(0, 4.05, 0)],
  ]);
  return g;
}

/** A small sailing boat, bow along +x, waterline at y = 0. */
export function boat(): BufferGeometry {
  return assemble([
    [new ConeGeometry(0.62, 3, 4), INK.wood, g => g.rotateZ(-Math.PI / 2).scale(1, 0.55, 0.9).translate(0.2, 0.25, 0)],
    [rod(0.05, 0.06, 2.9), INK.ink, at(0, 1.6, 0)],
    [new ConeGeometry(1, 2.4, 3), INK.snow, g => g.scale(0.85, 1, 0.08).translate(-0.5, 1.75, 0)],
    [new ConeGeometry(0.6, 1.8, 3), CLOTH, g => g.scale(0.9, 1, 0.08).translate(0.75, 1.4, 0)],
  ]);
}

/** Two wings meeting at the body, one unit each way. */
export function bird(): BufferGeometry {
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array([
    0, 0, 0.34, 0, 0, -0.3, 1, 0, -0.32, 0, 0, 0.34, -1, 0, -0.32, 0, 0, -0.3]), 3));
  return g;
}

/** The Waypoint mark (public/favicon.svg) as a solid, its point at the origin. */
export function pin(): BufferGeometry {
  const y = (v: number) => (22.2 - v) / 10, x = (v: number) => (v - 12) / 10;
  const frame = new Shape([[12, 22.2], [21.2, 4.6], [2.8, 4.6]].map(([a, b]) => ({ x: x(a), y: y(b) }) as never));
  frame.holes.push(new Path([[12, 15.29], [8.08, 7.8], [15.92, 7.8]].map(([a, b]) => ({ x: x(a), y: y(b) }) as never)));
  const point = new Shape().absarc(0, y(10.17), 0.13, 0, Math.PI * 2);
  const solid = (s: Shape) => new ExtrudeGeometry(s, { depth: 0.34, bevelEnabled: false, curveSegments: 6 }).translate(0, 0, -0.17);
  const g = assemble([[solid(frame), INK.signal, () => 0], [solid(point), INK.signal, () => 0]]);
  smoothNormals(g);
  return g;
}
