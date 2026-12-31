// The request box: live suggestions, one key or one click to ask, and progress for what was asked.
import { $, api, art, clock, h, setText } from './util.js';

export function createRequest({ store, notify }) {
  const q = $('q');
  const box = $('found-box');
  const list = $('found');
  const note = $('found-note');
  let options = [];
  let at = 0;
  let seq = 0;
  let timer = 0;
  let results = null; // {q, library, catalog} | {q, error}
  const mine = new Set();

  const open = (yes) => {
    box.hidden = !yes;
    q.setAttribute('aria-expanded', String(yes));
    if (!yes) q.removeAttribute('aria-activedescendant');
  };
  function pick(i, scroll = true) {
    at = Math.max(0, Math.min(options.length - 1, i));
    options.forEach((o, n) => o.el.setAttribute('aria-selected', String(n === at)));
    const el = options[at]?.el;
    if (el) { q.setAttribute('aria-activedescendant', el.id); if (scroll) el.scrollIntoView({ block: 'nearest' }); }
  }

  function add(parent, body, main, sub, cover, end) {
    const n = options.length;
    const el = h('div', { class: 'opt', role: 'option', id: `opt-${n}`, 'aria-selected': 'false' },
      cover === undefined ? null : art(cover),
      h('span', { class: 'opt-text' }, h('b', null, main), sub ? h('span', null, sub) : null),
      end ? h('span', { class: 'opt-end' }, end) : null);
    el.addEventListener('pointermove', () => { if (at !== n) pick(n, false); });
    el.addEventListener('pointerdown', (e) => e.preventDefault());
    el.addEventListener('click', () => ask(body));
    options.push({ el, body });
    parent.append(el);
  }
  function group(name, fill) {
    const g = h('div', { role: 'group', 'aria-label': name }, h('p', { class: 'opt-group', 'aria-hidden': 'true' }, name));
    fill(g);
    list.append(g);
  }

  function draw() {
    const text = q.value.trim();
    if (!text) { open(false); return; }
    const keep = at;
    options = [];
    list.replaceChildren();
    add(list, { query: text, kind: 'auto' }, `Ask for “${text}”`, 'The DJ works out what you mean');
    add(list, { query: text, kind: 'artist' }, `Songs by ${text}`, 'As an artist');
    add(list, { query: text, kind: 'genre' }, `Some ${text}`, 'As a genre');
    const r = results;
    const lib = r?.library || [];
    const cat = r?.catalog || [];
    if (lib.length) group('In your library', (g) => lib.slice(0, 6).forEach((c) => add(g, { query: `${c.title} ${c.artist}`, kind: 'song', track_id: c.id }, c.title, c.artist, c.art || '', clock(c.duration))));
    if (cat.length) group('On Apple Music', (g) => cat.slice(0, 8).forEach((c) => add(g, { query: `${c.title} ${c.artist}`, kind: 'song', url: c.url }, c.title, c.artist, c.art_url || '', c.duration ? clock(c.duration) : null)));
    const dl = store.state?.downloads;
    const words = [];
    if (dl && !dl.ready) words.push(`Apple Music downloads are off. ${dl.message || ''}`.trim());
    if (r?.error) words.push(r.error);
    else if (!r || r.partial) words.push(lib.length ? 'Searching Apple Music' : 'Searching');
    else if (r.q === text && !lib.length && !cat.length) words.push('No exact matches. You can still ask.');
    note.hidden = !words.length;
    note.classList.toggle('warn', !!(dl && !dl.ready) || !!r?.error);
    setText(note, words.join(' '));
    open(true);
    pick(keep, false);
  }

  q.addEventListener('input', () => {
    clearTimeout(timer);
    at = 0;
    const text = q.value.trim();
    const id = ++seq;
    if (!text) { results = null; draw(); return; }
    draw();
    timer = setTimeout(async () => {
      const show = (r) => {
        if (id !== seq) return;
        results = r;
        if (document.activeElement === q) draw();
      };
      // This Mac's songs show at once; Apple's take a second and join them.
      const url = `/api/search?q=${encodeURIComponent(text)}`;
      const all = api(url).then((r) => ({ q: text, ...r }), (e) => ({ q: text, error: e.message }));
      const here = await api(`${url}&where=library`).catch(() => null);
      if (here) show({ q: text, ...here, partial: true });
      show(await all);
    }, 220);
  });
  q.addEventListener('focus', () => { if (q.value.trim()) draw(); });
  $('request').addEventListener('focusout', (e) => { if (!$('request').contains(e.relatedTarget)) open(false); });
  q.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      if (!box.hidden) open(false); else q.blur();
    } else if (!box.hidden && (e.key === 'ArrowDown' || e.key === 'ArrowUp')) {
      e.preventDefault();
      pick(at + (e.key === 'ArrowDown' ? 1 : -1));
    }
  });
  $('request').addEventListener('submit', (e) => {
    e.preventDefault();
    const text = q.value.trim();
    if (text) ask(box.hidden ? { query: text, kind: 'auto' } : options[at].body);
  });

  async function ask(body) {
    seq++;
    clearTimeout(timer);
    const typed = q.value;
    const next = $('asap').checked;
    q.value = '';
    results = null;
    open(false);
    try {
      const r = await api('/api/request', next ? { ...body, next: true } : body);
      $('asap').checked = false;
      if (r?.id != null) mine.add(r.id);
      q.blur();
      state(store.state);
    } catch (e) {
      if (!q.value) q.value = typed;
      notify(e.message);
    }
  }

  // Progress of requests made on this page, shown on the stage until they settle.
  const settled = new Map();
  let shown = '';
  function state(s) {
    const now = Date.now();
    const live = (s?.requests || []).filter((r) => {
      if (!mine.has(r.id)) return false;
      const over = ['queued', 'playing', 'done', 'failed'].includes(r.status);
      if (!over) return true;
      if (!settled.has(r.id)) settled.set(r.id, now);
      return now - settled.get(r.id) < (r.status === 'failed' ? 15000 : 7000);
    }).slice(0, 3);
    const key = JSON.stringify(live.map((r) => [r.id, r.status, r.message]));
    if (key === shown) return;
    shown = key;
    $('notices').querySelectorAll('.notice.req').forEach((e) => e.remove());
    for (const r of live) $('notices').append(h('p', { class: `notice req ${r.status}` }, h('b', null, r.card?.title || r.query), ` ${r.message || STATUS[r.status] || r.status}`));
  }
  return { state };
}

export const STATUS = {
  searching: 'Looking for it', downloading: 'Downloading', analyzing: 'Listening to it first',
  queued: 'In the queue', playing: 'Playing now', done: 'Played', failed: "Couldn't get it",
};
