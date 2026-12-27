import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { change, price, reason } from '../src/app/words';
import type { Rec } from '../src/app/types';
import { cellAt, hexX, hexZ } from '../src/world/data';
import { INK, rgb } from '../src/world/inks';

const rec = (over: Partial<Rec>): Rec => ({
  item_idx: 1, name: 'X', genres: [], price: null, steam_url: '', influences: [], counterfactual: null,
  history_share: 0.9, support: [], ...over });
const game = (name: string, item_idx = 0) => ({ name, item_idx });

describe('reasons', () => {
  it('says because only when the named games decide it', () => {
    const r = reason(rec({ counterfactual: { removed: [game('A'), game('B')], replacement: game('C') } }));
    expect(r).toEqual({ text: 'Because you like A and B.', without: 'C' });
    const loose = reason(rec({ influences: [{ ...game('A'), rank_delta: 1, score_delta: 1 }] }));
    expect(loose.text).not.toContain('Because'); expect(loose.without).toBeNull();
    expect(reason(rec({ history_share: 0.2 })).text).toContain('many people like it');
  });
  it('describes exactly what moved', () => {
    const before = [rec({ item_idx: 1, name: 'One' }), rec({ item_idx: 2, name: 'Two' })];
    const after = [rec({ item_idx: 2, name: 'Two' }), rec({ item_idx: 3, name: 'Three' })];
    expect(change('Rust', false, before, after)).toBe('Without Rust, One sinks back and Three rises.');
    expect(change('Rust', false, before, before)).toContain('the same places stay');
  });
  it('shows a price only when there is one', () => {
    expect([price(9.99), price(0), price('Free to Play'), price('Install Now'), price(null)]).toEqual(['$9.99', 'Free', 'Free', '', '']);
  });
});

it('finds the hexagon under any point near its centre', () => {
  for (let q = -30; q <= 30; q += 3) for (let r = -30; r <= 30; r += 3)
    for (const [dx, dz] of [[0, 0], [0.5, 0.3], [-0.6, 0.2], [0, -0.7]])
      expect(cellAt(hexX(q, r) + dx, hexZ(r) + dz).map(v => v + 0)).toEqual([q, r]);
});

describe('colours', () => {
  const css = readFileSync(new URL('../src/styles/site.css', import.meta.url), 'utf8');
  const token = (name: string) => new RegExp(`--${name}: (#[0-9a-f]{6})`).exec(css)![1];
  const light = (hex: string) => {
    const [r, g, b] = rgb(hex).map(v => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  };
  const contrast = (a: string, b: string) => {
    const [x, y] = [light(token(a)), light(token(b))].sort((p, q) => q - p);
    return (x + 0.05) / (y + 0.05);
  };
  it('match between the page and the scene', () => {
    for (const name of ['mist', 'snow', 'ink', 'slate', 'signal', 'sun'] as const) expect(token(name)).toBe(INK[name]);
  });
  it.each([['ink', 'mist'], ['ink', 'snow'], ['ink', 'sun'], ['slate', 'mist'], ['slate', 'snow'], ['signal-dark', 'mist'],
    ['signal-dark', 'snow'], ['snow', 'ink']])('%s on %s is readable as text', (a, b) => expect(contrast(a, b)).toBeGreaterThanOrEqual(4.5));
  it('flames and beams stand out from the ground', () => expect(contrast('signal', 'mist')).toBeGreaterThanOrEqual(3));
});
