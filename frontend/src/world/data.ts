import { get } from '../lib/api';

/** static/map.json, written by core/worldmap.py. Arrays are indexed by item_idx. */
export interface MapData {
  regions: string[];
  q: number[]; r: number[];
  region: number[];
  likes: number[];
  ids: string[];
  names: string[];
  giants: number[];
  no_cover: number[];
  shown: Record<'popularity' | 'waypoint' | 'waypoint_off_giants', number[]>;
}

export const loadMap = () => get<MapData>('/static/map.json');

export const hexX = (q: number, r: number) => Math.sqrt(3) * (q + r / 2);
export const hexZ = (r: number) => 1.5 * r;

/** Axial cell under a point on the ground. */
export function cellAt(x: number, z: number): [number, number] {
  const r = z / 1.5;
  const q = x / Math.sqrt(3) - r / 2;
  let a = Math.round(q), b = Math.round(r);
  const c = Math.round(-q - r);
  const da = Math.abs(a - q), db = Math.abs(b - r), dc = Math.abs(c + q + r);
  if (da > db && da > dc) a = -b - c;
  else if (db > dc) b = -a - c;
  return [a, b];
}

/** Ground height of an ordinary game: how many players liked it, on a log scale. */
export const landHeight = (likes: number) => 0.5 + 2.4 * Math.min(1, Math.log1p(likes) / Math.log1p(100));

/** Height of a mountain, from the least to the most liked giant. */
export const peakHeight = (likes: number) => 8 + 7 * Math.log(likes / 100) / Math.log(13);
