# DJ skill: internal contract

Code: `~/.claude/skills/dj/` (package `dj/`, UI `web/`, tests `tests/`). Data: `~/.dj/` (venv, cache, index).
Python 3.11 at `~/.dj/venv/bin/python`. Audio is played by the Python server itself (not the browser);
the page visualises and controls. Server: aiohttp on `http://127.0.0.1:8808`. No build step, no CDN: everything local.

## Python types (`dj/models.py`)
`Track` is a frozen dataclass: id, path, title, artist, album, genre, year, duration, bpm|None, key|None (camelot "8A"),
lyrics: tuple[(seconds, text), ...] from the .lrc, phrases: tuple[(seconds, label), ...] from rekordbox, source ("library"|"download").
`id` = first 12 hex of sha1(absolute path).

## Track card JSON (`card`)
{id,title,artist,album,genre,year,duration,bpm,key,art}   key is camelot ("8A") or null, art = "/art/<id>" (404 if none)

## WebSocket `/ws` (server -> page, JSON text)
### {"t":"state", ...} on connect, on every change, and at least every 2 s
- playing: bool, started: bool (set has begun), warming: null | string (what it is preparing before sound starts)
- set_pos: seconds of the mix played so far
- now: null | {card, sections:[{start,end,label}], hook:[s,e]|null, shift: semitones, play_bpm}
- next: null | {card, status:"auditioning"|"thinking"|"analyzing"|"separating stems"|"rendering"|"ready", entry_label:"chorus"|"intro"|..., entry: seconds into the song (ready only),
         sections, hook, shift, play_bpm}
- transition: null | {style, label, why, start, end (set_pos seconds), active: bool, bpm_from, bpm_to, key_from, key_to, shift,
         score: 0..1 | null (harmonic match), stages:[{at: set_pos seconds, text}],
         lanes: {a:{drums,bass,other,vocals}, b:{...}} each an array of 64 gains 0..1 evenly spanning start..end}
- queue: [{qid, card, from: "you"|"dj", note}]
- history: [{card, style, label, at}] newest first (style/label = how it was mixed in)
- requests: [{id, query, kind, status:"searching"|"downloading"|"analyzing"|"queued"|"playing"|"done"|"failed", message, card|null}] newest first
- log: [{at: unix seconds, text}] newest first, max 40: the DJ's running commentary
- agent: {attached: bool}   an agent is DJing right now
- settings: {mode:"auto"|"agent", energy:"chill"|"build"|"peak"|"any", style:"creative"|"smooth"|"back_to_back", length:"short"|"medium"|"full", auto_download:bool, bleep:bool}
- bleeping: "off"|"listening"|"on"|"failed"   whether bad words are covered in the song being heard; "listening" = turned on, still finding them
- downloads: {ready: bool, message}   (ready=false -> show message, it says how to sign in)
- outputs: {master: 0..1, active_name, devices:[{uid,name,transport:"built-in"|"bluetooth"|"usb"|"airplay"|"hdmi"|"virtual"|"other",
         channels, sample_rate, selected, volume 0..1, delay_ms 0..1000}], error: null|string}
### {"t":"f", ...} ~30 per second while playing, and once on connect
- pos (set_pos), bpm, beat (float, beats since set start; integer = on a beat), bar_beat 0..3.999 (float position in bar)
- bands: 48 floats 0..1 log-spaced 30 Hz-16 kHz, of the actual output; rms 0..1; low 0..1 (kick energy)
- decks: [{id, role:"a"|"b", src: seconds into the original song, stems:{drums,bass,other,vocals} 0..1 live level, gain 0..1}] 1 or 2 entries
- fx: [string] active now, e.g. "echo","filter","loop roll","riser","brake","chord bridge"
- lyric: null | {id, n: line number, text, next: string|null, early: bool}   early: shown before it is sung
    bad words are starred out while settings.bleep is on

## REST
- GET  /api/state                same object as the state message
- GET  /api/wave/<track id>      {duration, points:[[low,mid,high] 0..1, ~1200 of them], sections, hook}   404 until analysed
- GET  /api/search?q=[&where=library]   {library:[card], catalog:[{title,artist,album,art_url,url,duration}]}
- GET  /art/<track id>           image
- POST /api/request  {query, kind:"auto"|"song"|"artist"|"genre", track_id?, url?, next?:bool}   -> request object
- POST /api/control  {action:"play"|"pause"|"skip"|"mix_now"}     skip = quick transition as soon as possible; mix_now = start the next planned mix early
- POST /api/settings partial settings
- POST /api/queue    {op:"remove"|"up"|"down"|"next", qid}
- POST /api/outputs  {devices:[{uid,volume,delay_ms}], master?}    the full set of selected devices (>=1); plays on all at once
- POST /api/outputs/test {uid}   short tick on that device only
- POST /api/shutdown {}
Errors: HTTP 4xx {error: string}. Host and Origin must be this server; POST must be JSON.

## For an agent (`dj` commands use these)
- GET  /api/agent/brief?n=        now, outline, planned, queue, requests, ideas, seq
- GET  /api/agent/options?song=   outline and moves for a song (id or name)
- POST /api/agent/plan   {song, style?, exit?, entry?, semis?, why?, score?}   exit/entry in seconds; score: see score.md
- POST /api/agent/queue  {song, why?, next?}
- POST /api/agent/say    {text}
- GET  /api/agent/wait?since=&timeout=   holds until an event after `since`: song, request, problem, skip, mix_now, mode, settings
