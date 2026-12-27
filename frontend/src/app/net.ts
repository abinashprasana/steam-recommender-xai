import { get } from '../lib/api';
import type { Answer } from './types';

export interface Player { id: string; display: string; taste: string; history_size: number }
export interface Region { item_idx: number; name: string; genres: string[]; sentiment: string; price: number | string | null }

export const recommend = (items: number[], hidden: number[], n: number, withGiants = false) =>
  get<Answer>('/api/recommend', { items, hidden: hidden.slice(0, 50), n, giants: withGiants ? 'show' : 'split' });
export const players = () => get<{ users: Player[] }>('/api/users').then(r => r.users);
export const library = (id: string) => get<Answer>(`/api/recommend/${encodeURIComponent(id)}?giants=split`);
export const bestOf = (genres: string[]) =>
  get<{ games: Region[] }>('/api/cold-start?' + genres.map(g => `genre=${encodeURIComponent(g)}`).join('&')).then(r => r.games);
