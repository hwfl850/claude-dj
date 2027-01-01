// Small helpers shared by every module. Server text only ever goes through textContent.
export const $ = (id) => document.getElementById(id);
export const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
export const lerp = (a, b, t) => a + (b - a) * t;
export const smooth = (t) => { t = clamp(t); return t * t * (3 - 2 * t); };
export const num = (v, d = 0) => (Number.isFinite(v) ? v : d);

export function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k.startsWith('on')) el.addEventListener(k.slice(2), v);
    else if (k in el && typeof v !== 'string') el[k] = v;
    else el.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids.flat()) if (kid != null && kid !== false) el.append(kid);
  return el;
}

export function setText(el, text) {
  const s = text == null ? '' : String(text);
  if (el.textContent !== s) el.textContent = s;
}

const ICONS = {
  play: 'M7 4.5v15l12-7.5z',
  pause: 'M6.5 4.5h4v15h-4zM13.5 4.5h4v15h-4z',
  up: 'M12 6l7 8H5z',
  down: 'M12 18l-7-8h14z',
  next: 'M4 5h16v3H4zM12 10l7 8H5z',
  close: 'M5.6 4.2 12 10.6l6.4-6.4 1.4 1.4L13.4 12l6.4 6.4-1.4 1.4L12 13.4l-6.4 6.4-1.4-1.4L10.6 12 4.2 5.6z',
};
export function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('aria-hidden', 'true');
  const p = document.createElementNS(ns, 'path');
  p.setAttribute('d', ICONS[name]);
  svg.append(p);
  return svg;
}

export const clock = (s) => {
  s = Math.max(0, Math.round(num(s)));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};
export const sentence = (s) => (s ? String(s).charAt(0).toUpperCase() + String(s).slice(1) : '');
export const bpmText = (b) => (Number.isFinite(b) ? String(Math.round(b * 10) / 10) : '');

export async function api(path, body) {
  let res;
  try {
    res = await fetch(path, body === undefined ? undefined : {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  } catch {
    throw new Error("Can't reach the DJ right now.");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw Object.assign(new Error(data.error || `The DJ couldn't do that (${res.status}).`), { status: res.status });
  return data;
}

// Album art. A missing cover is remembered so it is only asked for once.
const noArt = new Set();
export function art(url) {
  const box = h('span', { class: 'art', 'aria-hidden': 'true' });
  if (url && !noArt.has(url) && /^(\/art\/|https:\/\/)/.test(url)) {
    const img = h('img', { alt: '', loading: 'lazy', referrerpolicy: 'no-referrer' });
    img.addEventListener('error', () => { noArt.add(url); img.remove(); });
    img.src = url;
    box.append(img);
  }
  return box;
}

// Redraw a region only when its data changed, and keep keyboard focus where it was.
const seen = new WeakMap();
export function redraw(root, data, build) {
  const key = JSON.stringify(data);
  if (seen.get(root) === key) return;
  seen.set(root, key);
  const at = root.contains(document.activeElement) ? document.activeElement.dataset.k : null;
  root.replaceChildren(...[build(data)].flat().filter(Boolean));
  if (at) [...root.querySelectorAll('[data-k]')].find((e) => e.dataset.k === at)?.focus({ preventScroll: true });
}

/* ---------- Colour: a song wears the colour of its key, if that is free ----------
   Twelve hues sit in Camelot order, so songs that mix well look like neighbours. */
const WHEEL = ['3ED2A8', '6FD36B', 'B4D93A', 'F2CE2E', 'FFA53A', 'FF7B57', 'FF7A9C', 'F07FD8', 'B493FF', '7FA2FF', '45BDF5', '2FCFD6'];
const rgb = (hex) => [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
export const mix = (a, b, t) => a.map((v, i) => lerp(v, b[i], t));
export const css = (c, a = 1) => `rgba(${c.map((v) => Math.round(v)).join(',')},${a})`;
const WHITE = [255, 255, 255];
const BLACK = [0, 0, 0];

const parseKey = (key) => /^(1[0-2]|[1-9])([AB])$/.exec(key || '');
export function shiftKey(key, semis) {
  const m = parseKey(key);
  if (!m) return null;
  return `${(((+m[1] - 1 + 7 * Math.round(num(semis))) % 12) + 12) % 12 + 1}${m[2]}`;
}
export function keyColour(key) {
  const m = parseKey(key);
  if (!m) return [203, 199, 190];
  const c = rgb(WHEEL[+m[1] - 1]);
  return m[2] === 'A' ? mix(c, BLACK, 0.07) : mix(c, WHITE, 0.1);
}
const gap = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
// The two songs on the page must look clearly different, and the same pair should not keep coming back.
// Good mixes often stay in one key, so a song gives up its key's colour when that one is next to it or was
// on lately (`past`, oldest first), and takes the one least like them.
export function apart(c, other, past = []) {
  if (!other) return c;
  const far = (a) => gap(a, other) > 130;
  if (far(c) && past.every((p) => gap(c, p) > 60)) return c;
  const stale = (a) => Math.min(999, ...past.map((p, i) => gap(a, p) * (1 + (past.length - 1 - i) * 0.25)));
  return WHEEL.map((v) => mix(rgb(v), WHITE, 0.05)).filter(far).sort((x, y) => stale(y) - stale(x))[0];
}
export const wheel = WHEEL.map(rgb);
export { WHITE, BLACK };
