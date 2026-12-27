"""Find which games have no cover image on Steam.

    python -m core.covers

Writes static/covers.json, read by core/worldmap.py. Run it when the catalogue
changes; the site itself never has to guess.
"""
import json
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from core.persistence import load_model
from core.worldmap import COVERS_PATH

COVER_URL = 'https://cdn.cloudflare.steamstatic.com/steam/apps/{}/header.jpg'


def has_cover(app_id):
    request = urllib.request.Request(COVER_URL.format(app_id), method='HEAD')
    try:
        with urllib.request.urlopen(request, timeout=20) as res:
            return res.status == 200
    except urllib.error.HTTPError as err:
        if err.code == 404:
            return False
        raise


if __name__ == '__main__':
    ids = [g['id'] for g in load_model()['catalog']]
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(has_cover, ids))
    missing = [i for i, ok in zip(ids, found) if not ok]
    with open(COVERS_PATH, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'checked': len(ids), 'missing': missing}, f)
    print(f'{len(ids)} checked, {len(missing)} without a cover')
