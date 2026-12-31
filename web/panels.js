// The side sheet: queue, speakers, DJ log, settings.
import { $, art, clamp, clock, h, icon, redraw, sentence, setText } from './util.js';
import { STATUS } from './request.js';

const NAMES = { queue: 'Queue', speakers: 'Speakers', log: 'DJ log', settings: 'Settings' };
const KIND = { 'built-in': 'Built in', bluetooth: 'Bluetooth', usb: 'USB', airplay: 'AirPlay', hdmi: 'HDMI', virtual: 'Virtual', other: 'Other' };
const remember = (v) => { try { localStorage.setItem('dj.panel', v || ''); } catch { /* private mode */ } };

export function createPanels({ store, send, notify, onToggle }) {
  const sheet = $('sheet');
  const tabs = [...document.querySelectorAll('[data-tab]')];
  let current = null;
  let opener = null;

  function show(name) {
    current = name;
    document.body.classList.toggle('sheet-open', !!name);
    sheet.inert = !name;
    for (const t of tabs) t.setAttribute('aria-expanded', String(t.dataset.tab === name));
    for (const n of Object.keys(NAMES)) $(`p-${n}`).hidden = n !== name;
    if (name) { setText($('sheet-title'), NAMES[name]); sheet.setAttribute('aria-label', NAMES[name]); }
    remember(name);
    onToggle();
    if (store.state) state(store.state);
  }
  const close = () => { if (!current) return; const back = sheet.contains(document.activeElement); show(null); if (back) opener?.focus(); };
  tabs.forEach((t) => t.addEventListener('click', () => { opener = t; show(current === t.dataset.tab ? null : t.dataset.tab); }));
  $('sheet-close').append(icon('close'));
  $('sheet-close').addEventListener('click', close);

  /* ---------- queue ---------- */
  const song = (card, extra, ...end) => h('li', { class: 'song' }, art(card.art),
    h('div', { class: 'song-text' }, h('b', null, card.title), h('span', null, card.artist), extra ? h('span', { class: 'why-note' }, extra) : null), ...end);
  const qbtn = (name, label, op, qid, off) => h('button', {
    type: 'button', class: 'ico', 'aria-label': label, title: label, 'data-k': `${op}-${qid}`, disabled: !!off,
    onclick: () => send('/api/queue', { op, qid }).catch(() => {}),
  }, icon(name));

  function queue(d) {
    const out = [];
    const open = d.requests.filter((r) => !['done', 'playing'].includes(r.status)).slice(0, 6);
    if (open.length) {
      out.push(h('h3', null, 'Requests'), h('ul', { class: 'reqs' }, open.map((r) => h('li', { class: r.status },
        h('b', null, r.card?.title || r.query), h('span', null, r.message || STATUS[r.status] || r.status)))));
    }
    if (d.next) out.push(h('h3', null, 'Mixing in next'), h('ul', { class: 'songs' }, song(d.next.card, nextStatus(d.next))));
    out.push(h('h3', null, 'After that'));
    if (!d.queue.length) out.push(h('p', { class: 'none' }, 'Nothing lined up. The DJ will choose, or you can request something.'));
    else {
      out.push(h('ol', { class: 'songs' }, d.queue.map((q, i) => {
        const from = q.from === 'you' ? 'You asked for this' : null;
        const t = q.card.title;
        return song(q.card, q.note ? sentence(q.note) : from, h('div', { class: 'song-do' },
          qbtn('next', `Play ${t} next`, 'next', q.qid, i === 0), qbtn('up', `Move ${t} up`, 'up', q.qid, i === 0),
          qbtn('down', `Move ${t} down`, 'down', q.qid, i === d.queue.length - 1), qbtn('close', `Remove ${t}`, 'remove', q.qid)));
      })));
    }
    if (d.history.length) out.push(h('h3', null, 'Played'), h('ul', { class: 'songs past' }, d.history.slice(0, 30).map((x) => song(x.card, x.label))));
    return out;
  }

  /* ---------- log ---------- */
  function log(d) {
    if (!d.length) return h('p', { class: 'none' }, 'The DJ explains each choice here once the set starts.');
    return h('ol', { class: 'log' }, d.map((l) => h('li', null,
      h('time', null, new Date(l.at * 1000).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })), h('p', null, l.text))));
  }

  /* ---------- settings ---------- */
  const CHOICES = [
    ['mode', 'Who is DJing', [['agent', 'Claude'], ['auto', 'Automatic']]],
    ['energy', 'Energy', [['chill', 'Chill'], ['build', 'Build up'], ['peak', 'Peak'], ['any', 'Anything']]],
    ['style', 'Mixing', [['creative', 'Creative'], ['smooth', 'Smooth'], ['back_to_back', 'Back to back']]],
    ['length', 'How much of each song', [['short', 'Best bits'], ['medium', 'Most of it'], ['full', 'All of it']]],
  ];
  const save = (o) => send('/api/settings', o).catch(() => { seenSettings(); });
  const seenSettings = () => { $('p-settings').querySelectorAll('input').forEach((i) => { const v = store.state.settings[i.name]; i.checked = i.type === 'radio' ? i.value === v : !!v; }); };
  function settings(d) {
    return [
      ...CHOICES.map(([name, label, opts]) => h('fieldset', { class: 'choice' }, h('legend', null, label),
        h('div', { class: 'seg' }, opts.map(([v, text]) => h('label', null,
          h('input', { type: 'radio', name, value: v, checked: d.s[name] === v, 'data-k': `${name}-${v}`, onchange: () => save({ [name]: v }) }), h('span', null, text)))),
        name === 'mode' ? h('p', { class: d.s.mode === 'agent' && !d.agent ? 'warnbox' : 'aside' }, whoText(d.s.mode, d.agent)) : null)),
      h('label', { class: 'switch-row' }, h('span', null, h('b', null, 'Download new songs'), h('span', null, 'Lets the DJ fetch songs from your Apple Music that aren’t in your folder yet.')),
        h('input', { type: 'checkbox', class: 'switch', name: 'auto_download', checked: !!d.s.auto_download, 'data-k': 'auto', onchange: (e) => save({ auto_download: e.target.checked }) })),
      h('label', { class: 'switch-row' }, h('span', null, h('b', null, 'Bleep bad words'), h('span', null, 'Covers swear words in the singing with a beep. The music keeps playing underneath.')),
        h('input', { type: 'checkbox', class: 'switch', name: 'bleep', checked: !!d.s.bleep, 'data-k': 'bleep', onchange: (e) => save({ bleep: e.target.checked }) })),
      d.dl && !d.dl.ready ? h('p', { class: 'warnbox' }, d.dl.message || 'Apple Music downloads are not set up yet.') : null,
    ];
  }

  /* ---------- speakers ----------
     Slider moves are kept locally until the server echoes them, so thumbs never jump back mid-drag. */
  const local = new Map(); // uid -> {selected, volume, delay_ms}
  let master = null;
  let holdUntil = 0;
  let timer = 0;
  let sending = 0;
  const rows = new Map();
  const root = $('p-speakers');
  const err = h('p', { class: 'warnbox', role: 'alert', hidden: true });
  const listEl = h('ul', { class: 'devices' });
  const slider = (label, max, step, fmt, on) => {
    const out = h('output');
    const input = h('input', { type: 'range', min: '0', max: String(max), step: String(step), 'aria-label': label });
    const set = (v) => { input.value = v; const p = clamp(v / max) * 100; input.style.setProperty('--p', `${p}%`); setText(out, fmt(v)); input.setAttribute('aria-valuetext', fmt(v)); };
    input.addEventListener('input', () => { set(+input.value); on(+input.value); });
    return { input, out, set };
  };
  const pct = (v) => `${Math.round(v)}%`;
  const ms = (v) => `${Math.round(v)} ms`;
  const mast = slider('Volume of everything', 100, 1, pct, (v) => { master = v / 100; push(150, false); });
  root.append(err,
    h('div', { class: 'master' }, h('div', { class: 'sl' }, h('span', null, 'Everything'), mast.input, mast.out)),
    listEl,
    h('p', { class: 'tip' }, 'Tick as many as you like and they all play together. Bluetooth and AirPlay run late, so if you hear an echo, add delay to the faster speakers until they line up.'));

  const chosen = () => [...local].filter(([, d]) => d.selected);
  let touched = false;
  function push(wait, devices = true) {
    touched ||= devices;
    holdUntil = Infinity;
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const id = ++sending;
      const body = {};
      if (touched) body.devices = chosen().map(([uid, d]) => ({ uid, volume: d.volume, delay_ms: d.delay_ms }));
      touched = false;
      if (master != null) body.master = master;
      try { await send('/api/outputs', body); if (id === sending) holdUntil = performance.now() + 600; } catch { if (id === sending) { holdUntil = 0; speakers(store.state.outputs); } }
    }, wait);
  }
  function row(d) {
    const box = h('input', { type: 'checkbox', class: 'tick' });
    const me = () => local.get(d.uid);
    box.addEventListener('change', () => {
      if (!box.checked && chosen().length <= 1) { box.checked = true; notify('One speaker has to stay on. Tick another one first.'); return; }
      me().selected = box.checked;
      paint();
      push(120);
    });
    const vol = slider(`${d.name} volume`, 100, 1, pct, (v) => { me().volume = v / 100; push(150); });
    const del = slider(`${d.name} delay`, 1000, 5, ms, (v) => { me().delay_ms = v; push(250); });
    const test = h('button', { type: 'button', class: 'testbtn', 'aria-label': `Play a test tick on ${d.name}` }, 'Test');
    test.addEventListener('click', () => { test.disabled = true; send('/api/outputs/test', { uid: d.uid }).catch(() => {}).finally(() => setTimeout(() => { test.disabled = false; }, 500)); });
    const name = h('b');
    const kind = h('span');
    const tune = h('div', { class: 'tune' }, h('div', { class: 'sl' }, h('span', null, 'Volume'), vol.input, vol.out), h('div', { class: 'sl' }, h('span', null, 'Delay'), del.input, del.out));
    const el = h('li', null, h('div', { class: 'dev' }, h('label', null, box, h('span', { class: 'dev-name' }, name, kind)), test), tune);
    return { el, box, vol, del, name, kind, tune };
  }
  function paint() {
    const only = chosen().length <= 1;
    for (const [uid, r] of rows) {
      const d = local.get(uid);
      r.box.checked = d.selected;
      r.box.setAttribute('aria-disabled', String(only && d.selected));
      r.tune.hidden = !d.selected;
      r.vol.set(Math.round(d.volume * 100));
      r.del.set(d.delay_ms);
    }
    mast.set(Math.round((master ?? 1) * 100));
  }
  function speakers(o) {
    if (!o) return;
    err.hidden = !o.error;
    setText(err, o.error);
    const ids = new Set(o.devices.map((d) => d.uid));
    for (const [uid, r] of rows) if (!ids.has(uid)) { r.el.remove(); rows.delete(uid); local.delete(uid); }
    const held = performance.now() < holdUntil;
    for (const d of o.devices) {
      if (!rows.has(d.uid)) { const r = row(d); rows.set(d.uid, r); listEl.append(r.el); }
      const r = rows.get(d.uid);
      setText(r.name, d.name);
      setText(r.kind, KIND[d.transport] || d.transport);
      if (!held || !local.has(d.uid)) local.set(d.uid, { selected: !!d.selected, volume: d.volume ?? 1, delay_ms: d.delay_ms ?? 0 });
    }
    if (!held) { master = o.master; paint(); }
  }

  function state(s) {
    if (current === 'queue') redraw($('p-queue'), { requests: s.requests || [], next: s.next && { card: s.next.card, status: s.next.status, entry_label: s.next.entry_label }, queue: s.queue || [], history: s.history || [] }, queue);
    if (current === 'log') redraw($('p-log'), s.log || [], log);
    if (current === 'settings') redraw($('p-settings'), { s: s.settings || {}, dl: s.downloads, agent: !!s.agent?.attached }, settings);
    if (current === 'speakers') speakers(s.outputs);
  }

  let saved = null;
  try { saved = localStorage.getItem('dj.panel'); } catch { /* private mode */ }
  if (NAMES[saved] && innerWidth > 1000) show(saved);
  return { state, close };
}

export function whoText(mode, attached) {
  if (mode !== 'agent') return 'The DJ picks the songs and the mixes by itself.';
  return attached ? 'Claude is choosing the songs and writing the mixes.' : 'Claude isn’t here right now, so the DJ is choosing by itself. Type /dj in Claude Code to bring Claude in.';
}

export function nextStatus(n) {
  const enter = n.entry_label ? `Comes in at the ${n.entry_label}` : 'Ready';
  return { ready: enter, thinking: 'Working out the mix', auditioning: 'Trying this one out', analyzing: 'Listening to it first', 'separating stems': 'Pulling the vocals and drums apart', 'listening for bad words': 'Checking it for bad words', rendering: 'Rehearsing the mix' }[n.status] || sentence(n.status);
}
