import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from core.worldmap import REGIONS, land, region_of


def test_land_is_one_piece_without_repeats():
    cells = {tuple(c) for c in land(600).tolist()}
    assert len(cells) == 600
    seen, todo = set(), [next(iter(cells))]
    while todo:
        q, r = todo.pop()
        if (q, r) in seen or (q, r) not in cells:
            continue
        seen.add((q, r))
        todo += [(q + 1, r), (q - 1, r), (q, r + 1), (q, r - 1), (q + 1, r - 1), (q - 1, r + 1)]
    assert seen == cells


def test_region_prefers_the_telling_genre():
    assert REGIONS[region_of(['Action', 'Indie', 'Racing'])] == 'Racing'
    assert REGIONS[region_of([])] == 'Other'


def test_published_map_matches_the_served_catalogue():
    with open(os.path.join(ROOT, 'static', 'map.json'), encoding='utf-8') as f:
        m = json.load(f)
    with open(os.path.join(ROOT, 'artifacts', 'catalog.json'), encoding='utf-8') as f:
        catalog = json.load(f)
    assert m['ids'] == [g['id'] for g in catalog]
    assert m['likes'] == [g['liked'] for g in catalog]
    assert len(set(zip(m['q'], m['r']))) == len(catalog)
    at = {c: i for i, c in enumerate(zip(m['q'], m['r']))}
    same = [m['region'][i] == m['region'][at[(q + dq, r + dr)]]
            for (q, r), i in at.items() for dq, dr in ((1, 0), (0, 1), (1, -1)) if (q + dq, r + dr) in at]
    assert np.mean(same) > 0.85      # genre regions, not confetti
    assert not set(m['giants']) & set(m['shown']['waypoint_off_giants'])
