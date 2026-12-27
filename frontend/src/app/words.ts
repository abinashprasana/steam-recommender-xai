import { list } from './dom';
import type { Rec } from './types';

/** The reason on a card. Says "because" only when the listed games decide it. */
export function reason(r: Rec): { text: string; without: string | null } {
  if (r.counterfactual) {
    const names = r.counterfactual.removed.map(g => g.name);
    return { text: `Because you like ${list(names)}.`, without: r.counterfactual.replacement.name };
  }
  const names = r.influences.map(g => g.name).slice(0, 2);
  if (!names.length || r.history_share < 0.5) return { text: 'Mostly here because many people like it.', without: null };
  return { text: `Held up by several of your games, ${list(names)} most of all.`, without: null };
}

/** What changed after a beacon went out or came back. */
export function change(name: string, on: boolean, before: Rec[], after: Rec[]): string {
  const ids = (rs: Rec[]) => new Set(rs.map(r => r.item_idx));
  const [was, is] = [ids(before), ids(after)];
  const gone = before.filter(r => !is.has(r.item_idx)).map(r => r.name);
  const come = after.filter(r => !was.has(r.item_idx)).map(r => r.name);
  const lead = on ? `With ${name} lit again` : `Without ${name}`;
  if (!gone.length) return `${lead}, the same places stay. Your other games hold them up.`;
  return `${lead}, ${list(gone)} ${gone.length > 1 ? 'sink' : 'sinks'} back and ${list(come)} ${come.length > 1 ? 'rise' : 'rises'}.`;
}

export function price(p: Rec['price']): string {
  if (typeof p === 'number') return p === 0 ? 'Free' : `$${p.toFixed(2)}`;
  return p && /free/i.test(p) ? 'Free' : '';
}
