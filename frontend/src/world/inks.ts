/** The printing inks. Mirrors styles/tokens.css; kept as numbers for the shaders. */
export const INK = {
  mist: '#dde6ea', snow: '#f7fafa', ink: '#16243b', slate: '#50627a',
  signal: '#e2401c', sun: '#f2b632', rock: '#8593a1', wood: '#6b5340',
};

/** One land ink per region, in the order of core/worldmap.py REGIONS. */
export const LAND = [
  '#c99a5e', '#86ad68', '#74a097', '#b9b266', '#d8bb6c', '#8b9b58',
  '#cba3a6', '#6c9b7b', '#b98a6c', '#9a92b4', '#a8b3ba',
];

export const rgb = (hex: string): [number, number, number] =>
  [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255) as [number, number, number];
