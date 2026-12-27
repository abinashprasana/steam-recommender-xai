# UI follow-ups from the backend overhaul

The front end was not touched. It runs against the new backend, but these fixed
texts no longer match the data and must change before the branch is released.

## Statements that are now wrong
| Where | Says | Now |
|---|---|---|
| `report.ts:78` | 6,684 players · 2,758 games | 5,794 · 2,610 (`results.data`) |
| `report.ts:79` | "The best model was the one that recommends almost nothing" | EASE with a small popularity boost scores highest on both splits |
| `report.ts:133, 221, 309` | 2,758 games | 2,610 |
| `report.ts:134, 221` | sampled scoring flatters "roughly four times" | about three times (0.4995 against 0.1631) |
| `report.ts:146-153` | A non-personalised baseline won | It no longer does. On the time-based split the lead is not statistically significant |
| `report.ts:157, 167` | Popularity is "the best in the table"; the hybrid is the project's model | EASE is best and is what the site serves |
| `report.ts:168` | Hybrid is below plain BPR | Hybrid is above BPR on the random split, level on the temporal one |
| `report.ts:235-238` | Each counterfactual re-fits the user's latent vector | Exact arithmetic on item weights; nothing is refitted per request |
| `report.ts:300` | Every model falls, and the personalised ones fall furthest | Every model falls by a similar share |
| `report.ts:324-327` | "Roughly half hold" | 94.7% of claims survive retraining the model without the named games |
| `report.ts:391-394` | 31,799 kept; 27,506 dropped; 6,684 × 2,758; 0.17% | 28,233 kept; 31,072 dropped; 5,794 × 2,610; 0.19% |
| `report.ts:395-396` | 64 latent factors; the hero shows BPR vectors | The served model is a 2,610 × 2,610 weight table; the hero projects vectors derived from it |
| `flow.ts:86` | 27,506 discarded | 31,072 |
| `bars.ts:79` | "(deterministic)" when there is no interval | Every model has an interval now, across players |
| `recommend.ts:34-35` | "Remove those and the model suggests something else" | True for about 61% of recommendations; the text on each card says which |

## Worth using
- `counterfactual` gives the deciding games and the replacement. The influence
  bars draw `rank_delta`, which can be 0 for a game that only matters together
  with another; `score_delta` is the better bar length.
- `history_share`, `price` and `steam_url` are on every recommendation.
- `GET /api/games?q=` and `POST /api/recommend` support "pick games you like".

## Bugs found in the audit, still open
- `--warn` is never defined, so chart lines and warning colours are missing.
- The hero has no side margin at 1180px and below, and is cut off on phones.
- API text is inserted as HTML without escaping. The backend no longer echoes
  input, but the page should escape it anyway.
- Page listeners and animation loops are never cleaned up on navigation.
- Results load below the fold after picking a player.
