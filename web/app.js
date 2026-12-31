// Connects to the DJ, keeps the latest state, and hands it to the stage and the panels.
import { $, api, h, icon, setText } from './util.js';
import { createStage } from './stage.js';
import { createPanels } from './panels.js';
import { createRequest } from './request.js';

const store = { state: null, live: false, everLive: false };
let sock = null;
let retry = 0;
let lastHeard = 0;
let retryTimer = 0;

export function notify(text, bad = true) {
  const el = h('p', { class: bad ? 'notice bad' : 'notice' }, text);
  $('notices').append(el);
  setTimeout(() => el.remove(), 6000);
}
const send = (path, body) => api(path, body).catch((e) => { notify(e.message); throw e; });
const quietly = (p) => p.catch(() => {});

const stage = createStage(store);
const panels = createPanels({ store, send, notify, onToggle: () => stage.resize() });
const request = createRequest({ store, notify });

/* ---------- connection ---------- */
function connect() {
  clearTimeout(retryTimer);
  const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws`);
  sock = ws;
  lastHeard = performance.now();
  ws.onmessage = (ev) => {
    if (ws !== sock) return;
    lastHeard = performance.now();
    let msg;
    try { msg = JSON.parse(ev.data); } catch { return; }
    if (msg.t === 'f') stage.frame(msg);
    else if (msg.t === 'state') {
      retry = 0;
      store.live = store.everLive = true;
      store.state = msg;
      render();
    }
  };
  ws.onclose = () => {
    if (ws !== sock) return;
    sock = null;
    store.live = false;
    render();
    retryTimer = setTimeout(connect, Math.min(5000, 500 * 1.6 ** retry++));
  };
}
// State arrives at least every 2 s, so a long silence means the link is dead even if it looks open.
setInterval(() => { if (sock && !document.hidden && performance.now() - lastHeard > 8000) sock.close(); }, 2000);
document.addEventListener('visibilitychange', () => {
  if (document.hidden) return;
  lastHeard = performance.now();
  if (!sock) { retry = 0; connect(); }
});

/* ---------- top-level view ---------- */
function view(s) {
  if (!store.live) return store.everLive ? 'lost' : 'connecting';
  if (s.now) return 'mix';
  return s.warming ? 'warming' : 'cold';
}
function hello(v, s) {
  const say = {
    connecting: ['Looking for the DJ', 'If nothing happens, ask Claude to start the DJ. This page connects by itself.'],
    lost: ['Lost the DJ', 'The music server stopped answering. Reconnecting now.'],
    warming: ['Warming up', s?.warming],
    cold: s?.started ? ['Picking the next song', ''] : ['Ready when you are', s?.settings?.mode === 'agent' && s.agent?.attached ? 'Claude is about to open the set. You can start it yourself, or request the first song above.' : 'Start the set, or request the first song above.'],
  }[v];
  $('hello').hidden = !say;
  if (say) { setText($('hello-head'), say[0]); setText($('hello-text'), say[1]); }
  $('hello-go').hidden = v !== 'cold' || !!s?.started;
}
const BLEEP = {
  off: ['Bleep', 'Cover bad words with a beep'],
  listening: ['Finding words', 'Listening to this song for bad words. The beeps start in a few seconds.'],
  on: ['Bleep on', 'Bad words are covered with a beep. Press to hear them again.'],
  failed: ['Can\u2019t bleep this', 'This song could not be checked for bad words.'],
};
function bleep(s) {
  const el = $('bleep');
  const [text, title] = BLEEP[s?.bleeping] || BLEEP.off;
  el.disabled = !store.live || !s;
  setText(el, text);
  el.title = title;
  el.setAttribute('aria-pressed', String(!!s?.settings.bleep));
}
let playShown = null;
function render() {
  const s = store.state;
  const v = view(s);
  document.body.dataset.view = v;
  hello(v, s);
  const playing = !!s?.playing;
  if (playShown !== playing) {
    playShown = playing;
    $('play').replaceChildren(icon(playing ? 'pause' : 'play'));
    $('play').setAttribute('aria-label', playing ? 'Pause' : 'Play');
  }
  $('play').disabled = !store.live || (!!s?.warming && !s?.now);
  $('mixnow').disabled = !store.live || !s?.now || !s?.next || s.next.status !== 'ready' || !!s.transition?.active;
  $('skip').disabled = !store.live || !s?.now;
  bleep(s);
  document.title = s?.now && store.live ? `${s.now.card.title} by ${s.now.card.artist}` : 'DJ';
  stage.state(s, v);
  if (s) { panels.state(s); request.state(s); }
}

/* ---------- controls ---------- */
const control = (action) => quietly(send('/api/control', { action }));
const toggle = () => { if (!$('play').disabled) control(store.state?.playing ? 'pause' : 'play'); };
$('play').addEventListener('click', toggle);
$('hello-go').addEventListener('click', () => control('play'));
$('mixnow').addEventListener('click', () => control('mix_now'));
$('skip').addEventListener('click', () => control('skip'));
$('bleep').addEventListener('click', () => quietly(send('/api/settings', { bleep: !store.state.settings.bleep })));

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey || e.isComposing) return;
  const typing = e.target.closest?.('input, textarea, select, button, [contenteditable]');
  if (e.key === '/' && !(typing && e.target.matches('input[type=text], textarea'))) {
    e.preventDefault();
    $('q').focus();
  } else if (e.key === ' ' && !typing) {
    e.preventDefault();
    if (!e.repeat) toggle();
  } else if (e.key === 'Escape' && !e.defaultPrevented) panels.close();
});

render();
connect();
