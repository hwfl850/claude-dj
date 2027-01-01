// The mix, drawn. Two colour fields (one per song) meet at a liquid edge whose shape is the live
// spectrum. The next song waits underneath, then rises until it fills the room.
import {
  $, api, apart, art, BLACK, bpmText, clamp, clock, css, h, keyColour, lerp, mix, num, sentence, setText, shiftKey, smooth, wheel, WHITE,
} from './util.js';
import { nextStatus } from './panels.js';

const STEMS = [['vocals', 'Vocals'], ['other', 'Melody'], ['bass', 'Bass'], ['drums', 'Drums']];
const FONT = '"Avenir Next", Avenir, "Segoe UI", system-ui, sans-serif';
const NEUTRAL = [203, 199, 190];
const LEAD = 20; // seconds before a mix when the plan opens up
const RINGS = 22;

// A value that arrives ~30 times a second and is read at 60 fps or more.
class Clock {
  constructor() { this.v = 0; this.rate = 0; this.t = 0; this.set = false; }
  at(now) { return this.v + this.rate * clamp((now - this.t) / 1000, 0, 0.25); }
  feed(v, rate, now) {
    const guess = this.at(now);
    const d = v - guess;
    this.v = !this.set || Math.abs(d) > 0.3 ? v : guess + d * 0.18;
    this.rate = rate; this.t = now; this.set = true;
  }
}

export function createStage(store) {
  const canvas = $('field');
  const g = canvas.getContext('2d', { alpha: false });
  const laneCanvas = $('lanes');
  const lg = laneCanvas.getContext('2d');
  const still = matchMedia('(prefers-reduced-motion: reduce)');

  let s = null; let view = 'connecting';
  let W = 0; let H = 0; let dpr = 1; let top = 72; let bottom = 0; let phone = false; let scoreH = 0; let lyricH = 0;
  const pos = new Clock(); const beat = new Clock();
  let bpm = 120; let f = null; let fAt = -1e9;
  const bands = new Float32Array(48); const slow = new Float32Array(48);
  let kick = 0; let rms = 0;
  const rings = []; let lastBeat = null;
  const decks = new Map(); // id -> deck view
  let open = 0; let edge = null;
  const worn = []; // colours of the last few songs
  let topCol = NEUTRAL.slice(); let botCol = NEUTRAL.slice();
  let prevNow = null;
  const waves = new Map();
  let dirty = 0;

  /* ---------- size ---------- */
  function resize() {
    dpr = Math.min(2, devicePixelRatio || 1);
    const r = $('stage').getBoundingClientRect();
    W = Math.max(1, Math.round(r.width)); H = innerHeight;
    canvas.width = W * dpr; canvas.height = H * dpr;
    canvas.style.width = `${W}px`; canvas.style.height = `${H}px`;
    phone = innerWidth < 760;
    const bar = document.querySelector('.bar').getBoundingClientRect();
    const said = $('notices').offsetHeight;
    top = Math.round(bar.bottom) + (said ? said + 8 : 0);
    const tabs = document.querySelector('.tabs'); // pinned to the foot of the window on narrow screens
    bottom = getComputedStyle(tabs).position === 'fixed' ? innerHeight - tabs.getBoundingClientRect().top : 0;
    scoreH = $('score').offsetHeight;
    dirty = performance.now();
    for (const d of decks.values()) fit(d);
  }
  addEventListener('resize', () => { resize(); measureLyric(); });
  new ResizeObserver(resize).observe($('notices'));
  new ResizeObserver(() => { scoreH = $('score').offsetHeight; }).observe($('score'));
  new ResizeObserver(() => { const w = Math.round($('stage').getBoundingClientRect().width); if (w !== W) resize(); }).observe($('stage'));

  /* ---------- decks ---------- */
  function makeDeck(id) {
    const el = {
      title: h('h2'), artist: h('p', { class: 'artist' }), key: h('span', { class: 'key' }), bpm: h('span'), shift: h('span'),
      plan: h('div', { class: 'plan' }), eta: h('p', { class: 'eta' }), why: h('p', { class: 'plan-why' }), cover: h('div', { class: 'cover' }),
    };
    const stems = STEMS.map(([k, name]) => { const bar = h('i'); return { k, bar, el: h('span', { class: 'stem' }, name, bar) }; });
    el.plan.append(el.eta, el.why);
    const root = h('article', { class: 'deck' }, el.cover,
      h('div', { class: 'names' }, el.title, el.artist),
      h('div', { class: 'side' }, h('p', { class: 'facts' }, el.key, el.bpm, el.shift), h('div', { class: 'stems' }, stems.map((x) => x.el)), el.plan));
    $('decks').append(root);
    const d = { id, el, root, stems, src: new Clock(), y: null, wave: 0, head: 0, alpha: 0, gone: false, role: '', card: null, live: {}, heard: false };
    decks.set(id, d);
    return d;
  }
  function fit(d) {
    if (!d.card) return;
    const n = Math.max(6, d.card.title.length);
    const room = W - (phone ? 32 : 540);
    d.root.style.setProperty('--fit', `${Math.round(clamp(room / (n * 0.46), phone ? 34 : 46, phone ? 54 : 104))}px`);
  }
  function fill(d, info, role) {
    const c = info.card;
    d.info = info;
    if (!d.card || d.card.id !== c.id || d.card.title !== c.title) { d.card = c; d.el.cover.replaceChildren(art(c.art)); fit(d); }
    d.card = c;
    if (d.role !== role) { d.role = role; d.root.dataset.role = role; }
    setText(d.el.title, c.title); setText(d.el.artist, c.artist);
    const key = shiftKey(c.key, info.shift);
    setText(d.el.key, key || ''); d.el.key.hidden = !key;
    const pb = info.play_bpm || c.bpm;
    setText(d.el.bpm, pb ? `${bpmText(pb)} BPM` : '');
    const semis = Math.round(num(info.shift));
    d.el.shift.hidden = !semis;
    setText(d.el.shift, semis ? `pitched ${semis > 0 ? 'up' : 'down'} ${Math.abs(semis)}` : '');
    d.rate = rateOf(c, pb);
    if (role === 'now' || ['rendering', 'ready', 'separating stems', 'listening for bad words'].includes(info.status)) loadWave(c.id);
  }
  // How fast the original song runs in the mix. Half and double time count as the same tempo.
  function rateOf(c, play) {
    if (!c.bpm || !play) return 1;
    let r = play / c.bpm;
    while (r > 1.42) r /= 2;
    while (r < 0.71) r *= 2;
    return r;
  }
  function loadWave(id) {
    const w = waves.get(id);
    if (w && (w.points || performance.now() < w.again)) return;
    waves.set(id, { again: performance.now() + 6000 });
    api(`/api/wave/${encodeURIComponent(id)}`).then((r) => {
      if (Array.isArray(r.points) && r.points.length) { waves.set(id, r); dirty = performance.now(); }
      if (waves.size > 12) waves.delete(waves.keys().next().value);
    }).catch(() => {});
  }
  const sections = (d) => (d.info?.sections?.length ? d.info.sections : waves.get(d.id)?.sections) || [];
  const hookOf = (d) => d.info?.hook || waves.get(d.id)?.hook || null;
  // The contract names the entry point but not its second, so find it from the song's sections.
  function entry(d) {
    const want = (d.info?.entry_label || '').toLowerCase();
    const hk = hookOf(d);
    if (want === 'hook' && hk) return hk[0];
    const m = sections(d).filter((x) => x.label.toLowerCase() === want);
    if (hk && m.length) return m.reduce((a, b) => (Math.abs(b.start - hk[0]) < Math.abs(a.start - hk[0]) ? b : a)).start;
    if (m.length) return m[0].start;
    return want && want !== 'intro' && hk ? hk[0] : 0;
  }

  /* ---------- incoming data ---------- */
  function state(next, v) {
    s = next; view = v; dirty = performance.now();
    const showing = v === 'mix' || (v === 'lost' && s?.now);
    $('decks').hidden = !showing;
    if (!s) return;
    if (performance.now() - fAt > 400) pos.feed(num(s.set_pos), 0, performance.now());
    const now = s.now; const nx = s.next && s.next.card.id !== now?.card.id ? s.next : null;
    const keep = new Set();
    if (now) { const d = decks.get(now.card.id) || makeDeck(now.card.id); fill(d, now, 'now'); keep.add(d.id); d.gone = false; }
    if (nx) { const d = decks.get(nx.card.id) || makeDeck(nx.card.id); fill(d, nx, 'next'); keep.add(d.id); d.gone = false; }
    for (const d of decks.values()) if (!keep.has(d.id) && !d.gone) { d.gone = true; d.root.dataset.role = 'gone'; }

    const nd = now && decks.get(now.card.id); const xd = nx && decks.get(nx.card.id);
    if (nd && prevNow !== nd.id) {
      // The song that rose from below now owns the room, so the edge starts again from the bottom.
      if (prevNow && nd.col) { topCol = nd.shown ? nd.shown.slice() : nd.col.slice(); edge = H + 140; botCol = topCol.slice(); }
      prevNow = nd.id;
    }
    if (nd && !nd.col) nd.col = keyColour(shiftKey(nd.card.key, now.shift));
    if (nd && worn.at(-1) !== nd.col) { worn.push(nd.col); worn.splice(0, worn.length - 6); }
    if (xd) {
      const key = shiftKey(xd.card.key, nx.shift); const sig = `${key}|${nd?.id}`;
      if (xd.colFor !== sig) { xd.colFor = sig; xd.col = apart(keyColour(key), nd?.col, worn.slice(0, -1)); }
    }
    const root = document.documentElement.style;
    root.setProperty('--now', css(nd?.col || NEUTRAL)); root.setProperty('--next', css(xd?.col || mix(nd?.col || NEUTRAL, WHITE, 0.5)));
    plan(s.transition, nx);
    text(performance.now());
  }

  function plan(t, nx) {
    if (!t || !nx) return;
    setText($('mix-label'), sentence(t.label || String(t.style || '').replace(/_/g, ' ')));
    setText($('why'), t.why);
    // Show the keys as heard, after pitching, so they agree with the ones beside each title.
    const from = shiftKey(s.now?.card.key, s.now?.shift) || t.key_from; const to = shiftKey(nx.card.key, nx.shift) || t.key_to;
    const chip = (k, v) => { const c = h('span', { class: 'key' }, k); c.style.background = `var(${v})`; return c; };
    const ks = [];
    if (from) ks.push(chip(from, '--now'));
    if (from && to) ks.push(' to ');
    if (to) ks.push(chip(to, '--next'));
    if (t.score != null) ks.push(h('span', { class: 'soft' }, `${Math.round(clamp(t.score) * 100)}% match`));
    const sig = JSON.stringify([from, to, t.score]);
    if ($('keys').dataset.sig !== sig) { $('keys').dataset.sig = sig; $('keys').replaceChildren(...ks); }
    $('keys').parentElement.hidden = !ks.length;
    if (!$('lane-names').children.length) $('lane-names').append(...STEMS.map(([k, n]) => h('li', { 'data-k': k }, h('b', null, n), h('span'))));
  }

  function frame(m) {
    const now = performance.now();
    f = m; fAt = now; bpm = num(m.bpm, bpm);
    pos.feed(num(m.pos), 1, now); beat.feed(num(m.beat), bpm / 60, now);
    for (const x of m.decks || []) {
      const d = decks.get(x.id);
      if (!d) continue;
      d.live = x; d.heard = true;
      d.src.feed(num(x.src), rateOf(d.card, bpm), now);
    }
    for (const d of decks.values()) if (d.heard && !(m.decks || []).some((x) => x.id === d.id)) { d.heard = false; d.live = {}; d.src.set = false; }
    lyric(m.lyric);
  }

  /* ---------- lyrics ---------- */
  // A new line slides up from where it was waiting, under the old one, which leaves at the top.
  let line = null; let words = []; let lineAt = 0; let early = false; let lyricGone = 0; let lyricSizes = [0, 0, 0]; let lyricAlpha = 0;
  let room = null; // where the lyrics may go: [from, to, in a mix]
  const SIZES = ['lyric', 'lyric small', 'lyric small tiny']; // a long line gets smaller type rather than no place
  const SLIDE = { duration: 340, easing: 'cubic-bezier(.2,.8,.2,1)' };
  function measureLyric() {
    const el = $('lyric');
    if (el.hidden) return;
    lyricSizes = SIZES.map((c) => { el.className = c; return el.offsetHeight; });
    [lyricH] = lyricSizes;
    placeLyric();
  }
  function placeLyric() {
    if (!room) return;
    const [a, z, mixing] = room; const el = $('lyric');
    const fits = lyricSizes.findIndex((size, i) => size * 0.8 < z - a && !(mixing && i === 0));
    const i = fits < 0 ? 2 : fits;
    if (el.className !== SIZES[i]) el.className = SIZES[i];
    lyricH = lyricSizes[i];
    el.style.transform = `translate3d(0,${(a + Math.max(0, (z - a - lyricH) / 2)).toFixed(1)}px,0)`;
  }
  function lyric(l) {
    if (!l?.text) { lyricGone = lyricGone || performance.now(); return; } // fades out soon, unless more words come
    lyricGone = 0;
    if (early && !l.early) lineAt = performance.now();
    early = !!l.early;
    const key = `${l.id}|${l.n}|${l.text}|${l.next || ''}`;
    if (key === line) return;
    const el = $('lyric'); const cur = $('line'); const nxt = $('line-next');
    const slide = line != null && !el.hidden && lyricAlpha > 0.5 && !still.matches;
    line = key; el.hidden = false;
    for (const old of el.querySelectorAll('.gone')) old.remove();
    const from = slide && { line: cur.getBoundingClientRect(), next: nxt.getBoundingClientRect(), size: parseFloat(getComputedStyle(nxt).fontSize) };
    const ghost = slide && cur.cloneNode(true);
    for (const a of [...cur.getAnimations(), ...nxt.getAnimations()]) a.cancel();
    lineAt = performance.now();
    words = l.text.trim().split(/\s+/).map((w) => h('span', null, w));
    $('line').replaceChildren(...words.flatMap((w, i) => (i ? [' ', w] : [w])));
    $('line').style.setProperty('--len', String(Math.max(14, l.text.length)));
    setText(nxt, l.next || '');
    measureLyric();
    if (!slide) return;
    const to = cur.getBoundingClientRect(); const box = el.getBoundingClientRect();
    const waited = from.next.height > 0;
    const dy = waited ? from.next.top - to.top : to.height * 0.7; const k = waited ? from.size / parseFloat(getComputedStyle(cur).fontSize) : 0.8;
    cur.animate([{ transform: `translateY(${dy}px) scale(${k})`, opacity: waited ? 1 : 0 }, { transform: 'none', opacity: 1 }], SLIDE);
    nxt.animate([{ transform: 'translateY(24px)', opacity: 0 }, { transform: 'none', opacity: 1 }], SLIDE);
    ghost.removeAttribute('id'); ghost.classList.add('gone'); ghost.setAttribute('aria-hidden', 'true');
    ghost.style.top = `${from.line.top - box.top}px`; ghost.style.fontSize = getComputedStyle(cur).fontSize;
    el.append(ghost);
    ghost.animate([{ transform: 'none', opacity: 1 }, { transform: `translateY(${-from.line.height * 0.6}px)`, opacity: 0 }], { ...SLIDE, duration: 220, fill: 'forwards' }).onfinish = () => ghost.remove();
  }

  /* ---------- text that ticks ---------- */
  let textAt = 0;
  function text(now) {
    textAt = now;
    if (!s) return;
    const p = pos.at(now); const t = s.transition;
    const nd = decks.get(s.now?.card.id); const xd = decks.get(s.next?.card.id);
    for (const d of [nd, xd]) {
      if (!d) continue;
      for (const x of d.stems) {
        const v = d.live.stems ? clamp(num(d.live.stems[x.k]) * num(d.live.gain, 1)) : 0;
        x.v = lerp(x.v || 0, v, 0.5);
        x.bar.style.transform = `scaleX(${x.v.toFixed(3)})`;
        x.el.classList.toggle('off', x.v < 0.05 && (d.role !== 'now' || !!d.live.stems)); // no frame yet: unknown, not silent
      }
    }
    if (xd) {
      setText(xd.el.eta, t && s.next.status === 'ready' ? `Mixes in ${clock(t.start - p)}` : nextStatus(s.next));
      setText(xd.el.why, t?.why || (s.next.entry_label ? `Comes in at the ${s.next.entry_label}.` : ''));
    }
    if (!t) return;
    const on = p >= t.start;
    setText($('count-word'), on ? 'Mixing,' : 'Mix starts in'); setText($('count'), on ? `${clock(t.end - p)} left` : clock(t.start - p));
    const num1 = bpmText(on ? bpm : t.bpm_from);
    setText($('tempo'), t.bpm_to && t.bpm_from !== t.bpm_to ? `${num1} BPM, going to ${bpmText(t.bpm_to)}` : `${num1} BPM`);
    const st = t.stages || [];
    let i = -1; st.forEach((x, n) => { if (p >= x.at) i = n; });
    setText($('step'), i >= 0 ? st[i].text : st[0]?.text || '');
    const up = i >= 0 ? st[i + 1] : null;
    setText($('step-next'), i < 0 && st[0] ? `First move in ${clock(st[0].at - p)}` : up ? `Then in ${clock(up.at - p)}: ${up.text}` : '');
    $('step').classList.toggle('soon', i < 0);
    const fx = now - fAt < 600 ? (f?.fx || []) : [];
    if ($('fx').dataset.v !== fx.join('|')) { $('fx').dataset.v = fx.join('|'); $('fx').replaceChildren(...fx.map((x) => h('span', null, sentence(x)))); }
    for (const li of $('lane-names').children) {
      const a = laneAt(t, 'a', li.dataset.k, p); const b = on ? laneAt(t, 'b', li.dataset.k, p) : 0;
      const who = a > 0.12 && b > 0.12 ? 'Both' : a > 0.12 ? nd?.card.artist : b > 0.12 ? xd?.card.artist : 'Silent';
      setText(li.lastChild, who || '');
      li.dataset.who = a > 0.12 && b > 0.12 ? 'both' : a > 0.12 ? 'a' : b > 0.12 ? 'b' : '';
    }
  }

  const laneAt = (t, side, stem, p) => {
    const l = t.lanes?.[side]?.[stem];
    const x = clamp((p - t.start) / Math.max(0.01, t.end - t.start));
    if (!l?.length) return side === 'a' ? 1 - x : x;
    const k = x * (l.length - 1); const i = Math.floor(k);
    return lerp(num(l[i]), num(l[Math.min(l.length - 1, i + 1)]), k - i);
  };

  /* ---------- drawing ---------- */
  function band(u, arr) { // u 0..1 across the spectrum, smoothly interpolated
    const k = clamp(u) * 47; const i = Math.floor(k); const t = smooth(k - i);
    return lerp(arr[i], arr[Math.min(47, i + 1)], t);
  }
  function drawRings(cx, cy, frac, col, alpha) {
    const gap = Math.max(34, Math.min(62, W / 24));
    g.lineJoin = 'round';
    for (let n = 0; n < rings.length; n++) {
      const r = rings[n];
      const R = (n + frac + 0.35) * gap;
      const a = alpha * (1 - n / RINGS) * Math.min(1, (n + frac) * 2);
      if (a <= 0.01) continue;
      g.beginPath();
      for (let i = 0; i <= 96; i++) {
        const u = i <= 48 ? i / 48 : (96 - i) / 48;
        const rr = R + gap * 0.95 * band(u, r.b);
        const th = Math.PI / 2 + (i / 96) * Math.PI * 2;
        const x = cx + Math.cos(th) * rr; const y = cy + Math.sin(th) * rr;
        if (i) g.lineTo(x, y); else g.moveTo(x, y);
      }
      g.strokeStyle = css(col, a);
      g.lineWidth = (r.bar ? 7 : 2) + r.low * 5;
      g.stroke();
    }
  }
  // Before the first song: a record in all twelve key colours. It turns while the DJ gets ready.
  function drawRecord(now) {
    const cx = W / 2; const cy = H / 2; const gap = Math.hypot(W, H) / 2 / 11.4;
    const turn = view === 'warming' && !still.matches ? now / 900 : 0;
    const f0 = turn % 1; const n0 = Math.floor(turn);
    for (let n = 12; n >= 0; n--) {
      const c = wheel[(((n - n0 + 3) % 12) + 12) % 12]; const R = (n + f0) * gap;
      if (R <= 0) continue;
      g.beginPath();
      for (let i = 0; i <= 120; i++) {
        const th = (i / 120) * Math.PI * 2; const wob = gap * 0.09 * (Math.sin(th * 5 + n * 1.7) + Math.sin(th * 9 - n * 2.3) * 0.6);
        g.lineTo(cx + Math.cos(th) * (R + wob), cy + Math.sin(th) * (R + wob));
      }
      g.fillStyle = css(c); g.fill();
    }
  }
  function edgePath(y0, amp, arr) {
    g.beginPath(); g.moveTo(0, H); g.lineTo(0, y0 - amp * band(0, arr));
    for (let x = 0; x <= W + 8; x += 8) g.lineTo(x, y0 - amp * band(x / W, arr));
    g.lineTo(W, H); g.closePath();
  }

  function drawWave(d, phx, pxBeat, now, p, b) {
    const y = d.y + d.head; const hgt = d.wave; const mid = y + hgt / 2;
    const t = s.transition; const w = waves.get(d.id);
    const pps = pxBeat * bpm / 60;
    const isNext = d.role === 'next'; const rate = isNext && !d.heard ? d.rate || 1 : rateOf(d.card, bpm);
    let src; let shiftX = 0;
    if (d.src.set) { src = d.src.at(now); d.last = src; }
    else if (isNext) {
      const e = entry(d);
      // Far from its mix the next song waits, parked with its entry point just right of the playhead.
      const until = t ? Math.max(0, t.start - p) : 1e9;
      src = e - Math.min(until, ((W - phx) * 0.45) / pps) * rate;
    } else src = d.last || 0; // silent now: stay where it stopped
    if (still.matches) { // page along instead of scrolling
      const span = ((W * 0.6) / pps) * rate; const base = Math.floor(src / span) * span;
      shiftX = ((src - base) / rate) * pps - W * 0.2; src = base + ((shiftX) / pps) * rate;
    }
    const px = phx + shiftX; const at = (sec) => px + ((sec - src) / rate) * pps;
    const from = src - (px / pps) * rate; const to = src + ((W - px) / pps) * rate;
    const dur = w?.duration || d.card.duration || 1;
    g.save(); g.globalAlpha = d.alpha;

    // beat grid, shared by both songs so the lines meet
    if (beat.set && !still.matches && (d.heard || (isNext && t && t.start - p < LEAD))) {
      const k0 = Math.ceil(b - phx / pxBeat); const k1 = b + (W - phx) / pxBeat;
      for (let k = k0; k <= k1; k++) {
        const bar = ((k % 4) + 4) % 4 === 0; const x = Math.round(phx + (k - b) * pxBeat);
        g.fillStyle = `rgba(0,0,0,${bar ? 0.42 : 0.2})`;
        g.fillRect(x, y, bar ? 2 : 1, hgt);
      }
    }
    const hk = hookOf(d);
    if (hk && at(hk[1]) > 0 && at(hk[0]) < W) {
      const x0 = at(hk[0]); const x1 = at(hk[1]);
      g.fillStyle = 'rgba(255,255,255,.34)'; g.fillRect(x0, y - 2, x1 - x0, hgt + 4);
    }

    if (w?.points) {
      const P = w.points; const N = P.length;
      const pitch = phone ? 5 : 6; const bw = (pitch / pps) * rate;
      const ghost = new Path2D(); const lowP = new Path2D(); const midP = new Path2D(); const hiP = new Path2D();
      for (let k = Math.max(0, Math.floor(from / bw)); k * bw < Math.min(dur, to); k++) {
        const sec = k * bw; const x = at(sec); const q = (sec / dur) * (N - 1); const i = Math.floor(q); const u = q - i;
        const A = P[i]; const B = P[Math.min(N - 1, i + 1)];
        const lo = lerp(A[0], B[0], u); const mi = lerp(A[1], B[1], u); const hi = lerp(A[2], B[2], u);
        const when = p + (sec - src) / rate;
        let gv = 1; let gb = 1; let gd = 1; let go = 1;
        if (t && (isNext || when > t.start)) {
          const side = isNext ? 'b' : 'a';
          if (isNext && when < t.start - 0.05) gv = gb = gd = go = 0;
          else { gv = laneAt(t, side, 'vocals', when); gb = laneAt(t, side, 'bass', when); gd = laneAt(t, side, 'drums', when); go = laneAt(t, side, 'other', when); }
        } else if (isNext) gv = gb = gd = go = 0;
        const bar = (path, v) => { const z = Math.max(1, v * hgt); path.rect(x, mid - z / 2, pitch - 2, z); };
        bar(ghost, lo);
        const l = lo * Math.max(gb, gd * 0.55); const m = mi * Math.max(gv, go) * 0.78; const c = hi * Math.max(gd, gv * 0.6) * 0.6;
        if (l > 0.02) bar(lowP, l); if (m > 0.02) bar(midP, m); if (c > 0.02) bar(hiP, c);
      }
      g.fillStyle = 'rgba(0,0,0,.2)'; g.fill(ghost);
      g.fillStyle = '#000'; g.fill(lowP);
      g.fillStyle = css(mix(d.shown || NEUTRAL, BLACK, 0.42)); g.fill(midP);
      g.fillStyle = '#fff'; g.fill(hiP);
    } else { g.fillStyle = 'rgba(0,0,0,.35)'; g.fillRect(0, mid - 1, W, 2); }

    // section names stick to the left edge while their part plays
    const fs = phone ? 13 : 15;
    g.font = `600 ${fs}px ${FONT}`; g.textBaseline = 'alphabetic';
    const labelY = y - 9;
    for (const sec of sections(d)) {
      const x0 = at(sec.start); const x1 = at(sec.end);
      if (x1 < 0 || x0 > W) continue;
      const name = sentence(sec.label); const tw = g.measureText(name).width;
      const x = Math.min(Math.max(x0 + 1, phone ? 16 : 32), x1 - tw - 14);
      g.fillStyle = '#000'; if (x0 > 0) g.fillRect(x0 - 1, labelY - fs, 2, hgt + fs + 11);
      if (x1 - x0 > tw) g.fillText(name, x + (x0 > (phone ? 16 : 32) - 1 ? 6 : 0), labelY);
    }
    if (hk) {
      const x0 = Math.max(at(hk[0]), 0); const x1 = at(hk[1]);
      if (x1 > 60 && x0 < W) {
        g.font = `700 ${fs - 1}px ${FONT}`; const tw = g.measureText('Hook').width + 14; const hx = Math.min(x0, x1 - tw);
        g.fillStyle = '#fff'; g.fillRect(hx, y + hgt - 18, tw, 20); g.fillStyle = '#000'; g.fillText('Hook', hx + 7, y + hgt - 3);
      }
    }
    if (d.heard || d.role === 'now' || (t && t.start - p < LEAD)) {
      const pw = 3 + (still.matches ? 0 : kick * 5);
      g.fillStyle = '#000'; g.fillRect(px - pw / 2 - 2, y - 6, pw + 4, hgt + 12);
      g.fillStyle = '#fff'; g.fillRect(px - pw / 2, y - 4, pw, hgt + 8);
    }

    // whole song at a glance
    const oy = y + hgt + 12; const oh = d.map;
    if (oh > 5 && w?.points) {
      const x0 = phone ? 16 : 32; const ow = W - x0 * 2; const n = Math.floor(ow / 4);
      const path = new Path2D();
      for (let i = 0; i < n; i++) { const v = w.points[Math.floor((i / n) * w.points.length)][0]; path.rect(x0 + i * 4, oy + oh - Math.max(1, v * oh), 2.5, Math.max(1, v * oh)); }
      const cut = x0 + clamp(src / dur) * ow;
      if (hk) { g.fillStyle = '#fff'; g.fillRect(x0 + (hk[0] / dur) * ow, oy, ((hk[1] - hk[0]) / dur) * ow, oh); }
      g.fillStyle = 'rgba(0,0,0,.45)'; g.fill(path);
      g.save(); g.beginPath(); g.rect(0, oy, cut, oh); g.clip(); g.fillStyle = '#000'; g.fill(path); g.restore();
      g.fillStyle = '#000'; g.fillRect(cut - 1.5, oy - 3, 3, oh + 6);
      for (const sec of sections(d)) g.fillRect(x0 + (sec.start / dur) * ow, oy + oh + 1, 1.5, 4);
    }
    g.restore();
  }

  function drawLanes(p, t, ca, cb) {
    const r = laneCanvas.getBoundingClientRect(); const w = r.width; const hh = r.height;
    if (w < 10) return;
    if (laneCanvas.width !== Math.round(w * dpr) || laneCanvas.height !== Math.round(hh * dpr)) { laneCanvas.width = Math.round(w * dpr); laneCanvas.height = Math.round(hh * dpr); }
    lg.setTransform(dpr, 0, 0, dpr, 0, 0); lg.clearRect(0, 0, w, hh);
    const rh = hh / 4; const amp = rh * 0.41; const u = clamp((p - t.start) / Math.max(0.01, t.end - t.start)); const cx = 10 + u * (w - 20);
    const X = (i) => 10 + (i / 63) * (w - 20);
    STEMS.forEach(([k], n) => {
      const y = rh * (n + 0.5);
      for (const [side, dir, col] of [['a', -1, ca], ['b', 1, cb]]) {
        const path = new Path2D(); path.moveTo(10, y + dir);
        for (let i = 0; i < 64; i++) path.lineTo(X(i), y + dir * (1 + amp * laneAt(t, side, k, t.start + (i / 63) * (t.end - t.start))));
        path.lineTo(w - 10, y + dir); path.closePath();
        lg.fillStyle = css(col, 0.42); lg.fill(path);
        lg.save(); lg.beginPath(); lg.rect(0, 0, cx, hh); lg.clip(); lg.fillStyle = css(col); lg.fill(path); lg.restore();
      }
    });
    lg.fillStyle = 'rgba(255,255,255,.5)';
    for (const st of t.stages || []) { const x = 10 + clamp((st.at - t.start) / (t.end - t.start)) * (w - 20); lg.fillRect(x - 0.5, 0, 1, hh); }
    lg.fillStyle = '#fff'; lg.fillRect(cx - 1.5, 0, 3, hh);
    // live level of every stem, riding on the playhead
    const nd = decks.get(s.now?.card.id); const xd = decks.get(s.next?.card.id);
    STEMS.forEach(([k], n) => {
      const y = rh * (n + 0.5);
      for (const [d, dir, col] of [[nd, -1, ca], [xd, 1, cb]]) {
        const v = d?.stems.find((x) => x.k === k)?.v || 0;
        if (v < 0.04) continue;
        lg.beginPath(); lg.arc(cx, y + dir * amp * 0.5, 2 + v * amp * 0.55, 0, 7); lg.fillStyle = css(col); lg.fill(); lg.lineWidth = 2; lg.strokeStyle = '#fff'; lg.stroke();
      }
    });
  }

  let last = performance.now(); let skip = 0;
  function tick(now) {
    requestAnimationFrame(tick);
    if (document.hidden) { last = now; return; }
    const playing = now - fAt < 500;
    // Nothing is moving: coast at a low frame rate.
    if (!playing && view !== 'warming' && now - dirty > 2500 && (skip = (skip + 1) % 6)) return;
    const dt = Math.min(0.1, (now - last) / 1000); last = now;
    const ease = (k) => (still.matches ? 1 : 1 - Math.exp(-dt * k));

    /* audio values: quick to rise, slower to fall */
    for (let i = 0; i < 48; i++) {
      const v = playing ? clamp(num(f.bands?.[i])) : 0;
      bands[i] += (v - bands[i]) * (still.matches ? 0.06 : v > bands[i] ? ease(28) : ease(7));
      slow[i] += (bands[i] - slow[i]) * ease(3.2);
    }
    kick += ((playing ? num(f.low) : 0) - kick) * (playing && f.low > kick ? ease(45) : ease(9));
    rms += ((playing ? num(f.rms) : 0) - rms) * ease(8);
    const p = pos.at(now); const b = beat.at(now); const bi = Math.floor(b);
    if (playing && bi !== lastBeat) {
      if (lastBeat != null && bi > lastBeat) {
        rings.unshift({ b: Float32Array.from(bands), low: kick, bar: ((bi % 4) + 4) % 4 === 0 });
        rings.length = Math.min(rings.length, RINGS);
      }
      lastBeat = bi;
    }
    if (playing && now - textAt > 60) text(now);

    /* layout */
    const t = s?.transition; const nd = s?.now && decks.get(s.now.card.id); const xd = s?.next && decks.get(s.next.card.id);
    const both = !!(nd && xd && t && nd !== xd);
    const want = both && p > t.start - LEAD && view === 'mix' ? 1 : 0;
    open += (want - open) * ease(5); if (Math.abs(want - open) < 0.002) open = want;
    const m = smooth(open);
    if (document.body.classList.contains('mixing') !== (want === 1)) document.body.classList.toggle('mixing', want === 1);
    const base = H - bottom;
    const headA = lerp(phone ? 142 : clamp(H * 0.21, 130, 190), phone ? 98 : 97, m); const headB = phone ? 98 : lerp(88, 97, m);
    const lyr = $('lyric').hidden ? 0 : lyricH;
    const roomMix = base - top - scoreH - 44 - (H > 620 ? (phone ? 58 : 84) : 0);
    const deckMix = Math.max(96, roomMix / 2);
    const mapA = lerp(phone ? 20 : 26, H > 700 && !phone ? 18 : 0, m);
    const waveMix = clamp(deckMix - headB - 12 - (H > 700 && !phone ? 30 : 0), 26, 190);
    const waveA = lerp(clamp(H * 0.21, 70, 220), waveMix, m); const waveB = lerp(phone ? 44 : clamp(H * 0.075, 40, 80), waveMix, m);
    const yA = top + lerp(phone ? 14 : 22, 8, m);
    const slotB = base - headB - waveB - lerp(phone ? 14 : 22, H > 700 && !phone ? 40 : 14, m);
    const endA = yA + headA + waveA + 12 + mapA + 8;
    const slots = [[nd, yA, headA, waveA, mapA], [xd !== nd ? xd : null, slotB, headB, waveB, H > 700 && !phone ? 18 * m : 0]];
    const k = ease(6);
    for (const [d, y, hd, wv, mp] of slots) {
      if (!d) continue;
      if (d.y == null) { d.y = y + (d.role === 'next' ? 80 : 0); d.head = hd; d.wave = wv; d.map = mp; }
      const kk = open > 0 && open < 1 ? Math.max(k, ease(14)) : k;
      d.y += (y - d.y) * kk; d.head += (hd - d.head) * kk; d.wave += (wv - d.wave) * kk; d.map += (mp - d.map) * kk;
      d.alpha += (1 - d.alpha) * k;
      d.shown = d.shown ? mix(d.shown, d.col, ease(4)) : d.col.slice();
    }
    for (const d of decks.values()) {
      if (d.gone) { d.alpha -= dt * 2.5; d.y -= dt * 160; if (d.alpha <= 0 || d.y == null) { d.root.remove(); decks.delete(d.id); continue; } }
      d.root.style.transform = `translate3d(0,${(d.y || 0).toFixed(1)}px,0)`; d.root.style.opacity = clamp(d.alpha).toFixed(2);
    }

    const scoreY = lerp(base, slotB - scoreH - 10, m);
    const sc = $('score');
    sc.style.transform = `translate3d(0,${scoreY.toFixed(1)}px,0)`; sc.style.opacity = m.toFixed(2); sc.inert = want === 0; sc.style.visibility = m > 0.01 ? 'visible' : 'hidden';
    if (lyr) {
      const el = $('lyric'); const a = endA; const z = want === 1 ? scoreY : (xd ? slotB : base) - 26;
      room = [a, z, want === 1];
      placeLyric();
      const gone = lyricGone && now - lyricGone > 600;
      lyricAlpha += ((gone ? 0 : 1) - lyricAlpha) * ease(gone ? 6 : 14);
      el.style.opacity = view === 'mix' && z - a > lyricH * 0.8 ? lyricAlpha.toFixed(2) : 0;
      if (gone && lyricAlpha < 0.02) { el.hidden = true; line = null; lyricAlpha = 0; }
      const beatMs = 60000 / Math.max(60, bpm); const said = (now - lineAt) / Math.min(300, beatMs * 0.55);
      words.forEach((w, i) => { const on = !early && (still.matches || i <= said); if (w.on !== on) { w.on = on; w.className = on ? 'on' : ''; } });
    }

    /* fields */
    if (nd) topCol = mix(topCol, nd.shown, ease(4)); else topCol = mix(topCol, NEUTRAL, ease(3));
    botCol = mix(botCol, xd && xd !== nd ? xd.shown : NEUTRAL, ease(6));
    const rest = nd ? (xd ? slotB - 12 : base - 30) : base - H * 0.2;
    let goal = lerp(rest, slotB - 8, m);
    if (both && p >= t.start) {
      let ga = 0; let gb = 0; for (const [q] of STEMS) { ga += laneAt(t, 'a', q, p); gb += laneAt(t, 'b', q, p); }
      const sh = p >= t.end ? 1 : gb / Math.max(0.01, ga + gb); const midY = scoreY + scoreH / 2;
      // The old song keeps its ground until it is nearly gone, then the new one floods the room.
      const held = Math.min(midY, endA + (lyr ? lyricH : 0) + 20);
      goal = sh < 0.5 ? lerp(slotB - 8, midY, sh * 2) : sh < 0.88 ? lerp(midY, held, (sh - 0.5) / 0.38) : lerp(held, -160, smooth((sh - 0.88) / 0.12));
    }
    if (edge == null) edge = goal;
    edge += (goal - edge) * ease(2.4);

    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = css(topCol); g.fillRect(0, 0, W, H);
    if (!nd) { drawRecord(now); return; }
    const phx = Math.round(W * (phone ? 0.34 : 0.36)); const frac = playing ? b - bi : 0.5;
    const ringFrac = still.matches ? 0.5 : frac;
    if (!rings.length) for (let i = 0; i < RINGS; i++) rings.push({ b: new Float32Array(48), low: 0.1, bar: i % 4 === 0 });
    const cy = nd.y + nd.head + nd.wave / 2;
    drawRings(phx, cy, ringFrac, mix(topCol, WHITE, 0.55), 0.62);
    const amp = still.matches ? 24 : clamp(H * 0.11, 50, 120) * (1 + (playing && f.fx?.length ? 0.45 : 0));
    g.fillStyle = css(botCol, 0.34); edgePath(edge - 10, amp * 1.7, slow); g.fill();
    g.fillStyle = css(botCol, 0.5); edgePath(edge - 4, amp * 1.2, slow); g.fill();
    g.fillStyle = css(botCol); edgePath(edge, amp, bands); g.fill();
    if (xd && xd !== nd) {
      g.save(); g.clip(); drawRings(phx, (xd.y || 0) + xd.head + xd.wave / 2, ringFrac, mix(botCol, WHITE, 0.55), 0.6 * Math.max(m, 0.45)); g.restore();
    }
    if (view !== 'lost' && !$('decks').hidden) {
      const pxBeat = W / (phone ? 11 : clamp(W / 52, 18, 30));
      for (const d of [xd !== nd ? xd : null, nd]) if (d && d.y != null) drawWave(d, phx, pxBeat, now, p, b);
    }
    if (both && m > 0.02) drawLanes(p, t, nd.shown, xd.shown);
  }

  resize();
  document.fonts?.ready.then(resize);
  requestAnimationFrame(tick);
  return { state, frame, resize };
}
