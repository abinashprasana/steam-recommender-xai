"""Flask backend: JSON API plus static host for the built front end.

Routing, validation, caching and compression only. What the API answers lives in
core/serving.py.
"""
import gzip
import hashlib
import mimetypes
import os
import threading

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.utils import safe_join

from core.persistence import load_model
from core.serving import Recommender

ROOT = os.path.dirname(os.path.abspath(__file__))
DIST_DIR = os.path.join(ROOT, 'frontend', 'dist')
STATIC_DIR = os.path.join(ROOT, 'static')
RESULTS_FILE = os.path.join(ROOT, 'results.json')
ARTIFACTS = os.path.join(ROOT, 'artifacts')

MAX_RECOMMENDATIONS = 20
MAX_PICKS = 50
COMPRESSIBLE = {'application/json', 'application/javascript', 'text/javascript', 'image/svg+xml'}

# Python only knows .webp from 3.13, and .woff2 not at all.
mimetypes.add_type('image/webp', '.webp')
mimetypes.add_type('font/woff2', '.woff2')

app = Flask(__name__, static_folder=None)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024

# Origins allowed to call the API cross-origin, comma-separated, or '*' for local
# testing. Empty by default: when Flask serves both the API and the bundle no CORS
# header is needed and none is sent.
_ALLOWED_ORIGINS = [o.strip() for o in os.environ.get('ALLOWED_ORIGIN', '').split(',') if o.strip()]

_recommender = None
_load_lock = threading.Lock()


class ModelUnavailable(Exception):
    pass


def get_recommender():
    """Load the model on first use.

    Published only once complete, so a request arriving mid-load waits instead of
    seeing half of it. A failed load is not remembered: the next request retries.
    """
    global _recommender
    if _recommender is None:
        with _load_lock:
            if _recommender is None:
                try:
                    _recommender = Recommender(load_model(ARTIFACTS))
                except FileNotFoundError:
                    raise ModelUnavailable("No trained model found. Run 'python train.py' first.")
    return _recommender


@app.errorhandler(ModelUnavailable)
def model_unavailable(err):
    return jsonify({'error': str(err)}), 503


def bad_request(message):
    return jsonify({'error': message}), 400


def parse_count(value):
    """n as an int within limits, or None if it is not a whole number."""
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        return max(1, min(int(value), MAX_RECOMMENDATIONS))
    except ValueError:
        return None


def parse_giants(value):
    """'show' (default) mixes the most-liked games in, 'split' lists them apart."""
    return {'show': False, 'split': True}.get(value) if isinstance(value, str) else None


# ----------------------------------------------------------------- API

@app.errorhandler(HTTPException)
def http_error(err):
    """API clients always get JSON, including for 404, 405 and oversized bodies."""
    if request.path.startswith('/api/'):
        return jsonify({'error': err.description}), err.code
    return err


@app.get('/api/results')
def api_results():
    """The evaluation report written by train.py."""
    if not os.path.isfile(RESULTS_FILE):
        return jsonify({'error': 'results.json missing. Run python train.py.'}), 404
    return cached_file(RESULTS_FILE, 'application/json')


@app.get('/api/users')
def api_users():
    """Sample players, described by what they actually play."""
    return jsonify({'users': get_recommender().players})


@app.get('/api/recommend/<user_id>')
def api_recommend(user_id):
    """Top-n for a player in the dataset, each with its explanation."""
    n = parse_count(request.args.get('n', '10'))
    if n is None:
        return bad_request('n must be a whole number.')
    split = parse_giants(request.args.get('giants', 'show'))
    if split is None:
        return bad_request('giants must be "show" or "split".')
    body = get_recommender().for_player(user_id, n, split)
    if body is None:
        # The id is not repeated back: the page inserts this message as HTML.
        return jsonify({'error': 'That player is not in the training data.'}), 404
    return jsonify(body)


@app.post('/api/recommend')
def api_recommend_from_games():
    """Top-n for any list of games: {"items": [item_idx, ...], "n": 10}.

    Optional: "hidden", games never to suggest, and "giants": "split".
    """
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return bad_request('Send a JSON object with an "items" list.')
    n = parse_count(body.get('n', 10))
    if n is None:
        return bad_request('n must be a whole number.')
    items = body.get('items')
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_PICKS:
        return bad_request(f'items must list between 1 and {MAX_PICKS} games.')
    hidden = body.get('hidden', [])
    if not isinstance(hidden, list) or len(hidden) > MAX_PICKS:
        return bad_request(f'hidden must be a list of up to {MAX_PICKS} games.')
    split = parse_giants(body.get('giants', 'show'))
    if split is None:
        return bad_request('giants must be "show" or "split".')
    rec = get_recommender()
    if not all(type(i) is int and 0 <= i < len(rec.catalog) for i in items + hidden):
        return bad_request('items and hidden must be item_idx values from /api/games.')
    return jsonify(rec.for_games(items, n, hidden, split))


@app.get('/api/games')
def api_games():
    """Search the catalogue by name."""
    q = request.args.get('q', '').strip()
    if not q:
        return bad_request('Give a search term in q.')
    return jsonify({'games': get_recommender().search(q)})


@app.get('/api/cold-start')
def api_cold_start():
    """Best-reviewed games in the chosen genres, for a player with no history."""
    rec = get_recommender()
    selected = request.args.getlist('genre')
    if not selected:
        return jsonify({'available_genres': rec.genres, 'games': []})
    games = rec.cold_start(selected)
    if not games:
        return jsonify({'available_genres': rec.genres, 'games': [],
                        'message': 'No games matched those genres.'})
    return jsonify({'available_genres': rec.genres, 'selected': selected, 'games': games})


# ------------------------------------------------- static files + SPA

_files = {}


def cached_file(path, mimetype, max_age=0):
    """A text file, compressed once and kept in memory until it changes on disk."""
    stat = os.stat(path)
    key = (stat.st_mtime_ns, stat.st_size)
    entry = _files.get(path)
    if entry is None or entry[0] != key:
        with open(path, 'rb') as f:
            raw = f.read()
        entry = _files[path] = (key, raw, gzip.compress(raw, 6, mtime=0), hashlib.sha1(raw).hexdigest())
    _, raw, packed, digest = entry

    use_gzip = 'gzip' in request.accept_encodings
    resp = Response(packed if use_gzip else raw, mimetype=mimetype)
    if use_gzip:
        resp.headers['Content-Encoding'] = 'gzip'
    resp.vary.add('Accept-Encoding')
    resp.set_etag(digest + ('-gz' if use_gzip else ''))
    resp.cache_control.public = True
    if max_age:
        resp.cache_control.max_age = max_age
    else:
        resp.cache_control.no_cache = True      # keep a copy, but check it is current
    return resp.make_conditional(request)


def serve_file(folder, name, max_age=0):
    resp = send_from_directory(folder, name, max_age=max_age or None)
    if resp.status_code == 200 and (resp.mimetype.startswith('text/') or resp.mimetype in COMPRESSIBLE):
        resp.close()
        return cached_file(safe_join(folder, name), resp.mimetype, max_age)
    return resp


@app.after_request
def cors(resp):
    """Allow a separately hosted front end. A no-op unless ALLOWED_ORIGIN is set."""
    if not _ALLOWED_ORIGINS:
        return resp
    origin = request.headers.get('Origin', '')
    if origin and (origin in _ALLOWED_ORIGINS or '*' in _ALLOWED_ORIGINS):
        resp.headers['Access-Control-Allow-Origin'] = origin
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type'
        resp.vary.add('Origin')
    return resp


@app.after_request
def compress_json(resp):
    """Gzip API answers. Files are handled by cached_file."""
    if (resp.mimetype != 'application/json' or resp.status_code != 200 or resp.direct_passthrough
            or 'Content-Encoding' in resp.headers or 'gzip' not in request.accept_encodings):
        return resp
    data = resp.get_data()
    if len(data) >= 1024:            # below this the header costs more than it saves
        resp.set_data(gzip.compress(data, 6))
        resp.headers['Content-Encoding'] = 'gzip'
        resp.vary.add('Accept-Encoding')
    return resp


@app.get('/static/<path:filename>')
def generated_static(filename):
    """Figures and the embedding projection written by train.py."""
    return serve_file(STATIC_DIR, filename)


@app.get('/api/<path:_>')
def unknown_api(_):
    return jsonify({'error': 'No such endpoint.'}), 404


@app.get('/')
@app.get('/<path:path>')
def spa(path=''):
    """Serve the built front end, falling back to index.html for client routes."""
    if not os.path.isdir(DIST_DIR):
        return (
            "<h1>Front end not built</h1>"
            "<p>Run <code>npm install &amp;&amp; npm run build</code> in <code>frontend/</code>.</p>",
            503,
        )
    candidate = safe_join(DIST_DIR, path) if path else None
    if candidate and os.path.isfile(candidate):
        # Vite puts a content hash in these names, so they never change in place.
        return serve_file(DIST_DIR, path, 31536000 if path.startswith('assets/') else 0)
    return serve_file(DIST_DIR, 'index.html')


if __name__ == '__main__':
    app.run(debug=os.environ.get('FLASK_DEBUG') == '1',
            port=int(os.environ.get('PORT', 5000)))
