export interface Pick { item_idx: number; name: string }

export interface Rec extends Pick {
  genres: string[];
  price: number | string | null;
  steam_url: string;
  influences: Array<Pick & { rank_delta: number; score_delta: number }>;
  counterfactual: { removed: Pick[]; replacement: Pick } | null;
  history_share: number;
  support: Array<{ item_idx: number; weight: number }>;
}

export interface Answer { liked: number[]; history: Array<{ idx: number; name: string }>; recommendations: Rec[]; giants: Rec[] }
