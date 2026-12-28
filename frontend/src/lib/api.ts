/**
 * Where the API lives. Empty by default: Flask serves both the API and this
 * bundle, so requests stay relative. Set VITE_API_BASE at build time to point at
 * a Flask instance hosted elsewhere, and ALLOWED_ORIGIN there to let it answer.
 */
const API_BASE = (import.meta.env.VITE_API_BASE ?? '').replace(/\/$/, '');

/** GET, or POST when a body is given. */
export async function get<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(API_BASE + path, body === undefined ? undefined : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!res.ok) {
    const problem = await res.json().catch(() => ({}));
    throw new Error((problem as { error?: string }).error ?? `The server answered ${res.status}.`);
  }
  return res.json() as Promise<T>;
}

const kept = new Map<string, Promise<unknown>>();

/** GET something that does not change during a visit. A failure is not remembered. */
export function once<T>(path: string): Promise<T> {
  let p = kept.get(path) as Promise<T> | undefined;
  if (!p) {
    p = get<T>(path);
    kept.set(path, p);
    p.catch(() => kept.delete(path));
  }
  return p;
}
