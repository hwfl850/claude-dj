"""`dj`: start the DJ, and the commands an agent uses to run the set."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from functools import partial
from pathlib import Path
from typing import Any

from .config import DATA_DIR, HOST, PORT, SKILL_DIR

URL = f"http://{HOST}:{PORT}"
SEEN = DATA_DIR / "agent-seq"


class Problem(RuntimeError):
    """Shown to whoever typed the command."""


def call(path: str, data: dict[str, Any] | None = None, timeout: float = 120) -> Any:
    req = urllib.request.Request(
        URL + path,
        None if data is None else json.dumps(data).encode(),
        {"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        try:
            raise Problem(json.load(e)["error"]) from None
        except (ValueError, KeyError):
            raise Problem(f"The DJ answered {e.code}") from None
    except (urllib.error.URLError, ConnectionError) as e:
        raise Problem("The DJ is not running. Start it with: dj start") from e


def running() -> bool:
    try:
        return "settings" in call("/api/state", timeout=5)
    except (Problem, TimeoutError):
        return False


def start(a: argparse.Namespace) -> None:
    mode = "agent" if a.agent else "auto" if a.auto else None
    if running():
        if mode:
            call("/api/settings", {"mode": mode})
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with (DATA_DIR / "server.out").open("w") as out:
            p = subprocess.Popen(
                [sys.executable, "-m", "dj.cli", "serve", *(["--mode", mode] if mode else [])],
                cwd=SKILL_DIR, stdin=subprocess.DEVNULL, stdout=out, stderr=out, start_new_session=True,
            )  # fmt: skip
        for _ in range(180):  # the very first run reads every song's tags
            time.sleep(0.5)
            if running():
                break
            if p.poll() is not None:
                raise Problem(f"The DJ could not start:\n{(DATA_DIR / 'server.out').read_text()[-1500:]}")
        else:
            raise Problem(f"The DJ is taking too long to start. See {DATA_DIR / 'dj.log'}")
    if not a.no_open:
        subprocess.run(["/usr/bin/open", URL], check=False)
    if a.play:
        call("/api/control", {"action": "play"})
    s = call("/api/state")
    print(f"DJ running at {URL} ({s['settings']['mode']} mode, plays on {s['outputs']['active_name']})")


def clock(s: float) -> str:
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def shape(rows: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"    {r['at']:6.1f}s beat {r['beat']:4d} +{r['beats']:<3d} {r['label']:<8} energy {r['energy']:.2f} vocals {r['vocals']:.2f}"
        for r in rows
    )


def line(c: dict[str, Any]) -> str:
    bits = [
        f"{c['bpm']:.0f}bpm" if c.get("bpm") else "",
        c.get("key") or "",
        str(c.get("year") or ""),
        c.get("genre") or "",
    ]
    return f"{c['id']}  {c['title']} / {c['artist']}  [{' '.join(b for b in bits if b)}]"


def brief(a: argparse.Namespace) -> None:
    show_brief(call(f"/api/agent/brief?n={a.n}"))


def show_brief(b: dict[str, Any]) -> None:
    s = b["settings"]
    print(
        f"mode={s['mode']} energy={s['energy']} style={s['style']} length={s['length']} bleep={'on' if s.get('bleep') else 'off'}",
        end="",
    )
    print("" if b["playing"] else "  NOT PLAYING", f" ({b['warming']})" if b["warming"] else "")
    if "now" in b:
        n = b["now"]
        when = "coming in now" if n["upcoming"] else f"at {n['at']}s"
        back = f" (own key again at {n['home']}s)" if n.get("home") else ""
        print(
            f"NOW  {line(n)} shift {n['shift']:+d}{back}, {when}, {n['left']:.0f}s until it ends or mixes out"
        )
        print(
            f"  exit any time from {b['earliest_exit']}s to {b['music_ends']}s. Recent styles: {', '.join(b['recent_styles']) or 'none'}"
        )
        print(shape(b["outline"]))
    if p := b.get("planned"):
        print(f"PLANNED ({p['by']})  {p['title']}: {p['label']}, starts in {p['starts_in']:.0f}s")
    for q in b["queue"]:
        print(
            f"QUEUE ({q['from']})  {q['id']}  {q['title']} / {q['artist']}{'' if q['ready'] else '  (not analysed yet)'}"
        )
    for r in b["requests"]:
        print(f'REQUEST  "{r["query"]}" {r["status"]}: {r["message"]}')
    if b.get("ideas"):
        print("IDEAS that fit on paper (* = analysed, mixes at once)")
        for t in b["ideas"]:
            print(f"  {'*' if t['ready'] else ' '} {line(t)}")


def options(a: argparse.Namespace) -> None:
    o = call("/api/agent/options?" + urllib.parse.urlencode({"song": a.song}))
    print(line(o["song"]), f"hook at {o['hook']}s")
    if o.get("riffs"):
        print("  instrumental riffs at", ", ".join(f"{s}s" for s in o["riffs"]))
    print(shape(o["outline"]))
    if "moves" in o:
        print(f"MOVES from {o['from']}, best first")
        for m in o["moves"]:
            print(
                f"  {m['score']:.2f} {m['style']:<13} exit {m['exit_time']:6.1f}s (beat {m['exit']}) -> {m['entry_label']} {m['entry_time']:.1f}s"
                f" (beat {m['entry']}) semis {m['semis']:+d} harmony {m['harmony']:.2f} tempo x{m['stretch']:.3f}"
            )


def plan(a: argparse.Namespace) -> None:
    score = None
    if a.score:
        text = sys.stdin.read() if a.score == "-" else Path(a.score).read_text()
        score = json.loads(text)
    r = call(
        "/api/agent/plan",
        {
            "song": a.song,
            "style": a.style,
            "exit": a.exit,
            "entry": a.entry,
            "semis": a.semis,
            "why": a.why,
            "score": score,
        },
    )
    if "started" in r:
        print(f"Opening with {r['started']}")
        return
    print(
        f"OK {r['song']}: {r['label']} ({r['style']}), out at {r['exit']}s (beat {r['exit_beat']}), in at {r['entry']}s"
        f" (beat {r['entry_beat']}), semis {r['semis']:+d}, {r['beats']} beats = {r['seconds']}s, starts in {r['starts_in']}s, harmony {r['harmony']}"
    )
    print(f"  loudness dB every 2s: {' '.join(str(round(x)) for x in r['loudness_per_2s'])}")


def wait(a: argparse.Namespace) -> None:
    try:
        since = int(SEEN.read_text())
    except (OSError, ValueError):
        since = 0
    now = call("/api/agent/brief?n=1")
    if since > now["seq"]:  # the server was restarted
        since = 0
    if now["settings"]["mode"] != "agent":
        print("STOP: the page switched to auto. The DJ carries on by itself.")
        return
    r = call(f"/api/agent/wait?since={since}&timeout={a.timeout}", timeout=a.timeout + 30)
    SEEN.write_text(str(r["seq"]))
    for e in r["events"]:
        k = e["kind"]
        if k == "mode" and e["mode"] == "auto":
            print("STOP: the page switched to auto. The DJ carries on by itself.")
            return
        print(k.upper(), " ".join(f"{x}={v}" for x, v in e.items() if x not in ("seq", "kind")))
    if not r["events"]:
        print("Nothing new.")
    show_brief(call(f"/api/agent/brief?n={a.n}"))


def change(a: argparse.Namespace) -> None:
    pairs = dict(x.partition("=")[::2] for x in a.pairs)
    r = call(
        "/api/settings",
        {k: {"true": True, "on": True, "false": False, "off": False}.get(v, v) for k, v in pairs.items()},
    )
    print(" ".join(f"{k}={v}" for k, v in r.items()))


def simple(path: str, *names: str) -> Any:
    def go(a: argparse.Namespace) -> None:
        r = call(path, {k: getattr(a, k) for k in names})
        print(" ".join(str(v) for v in r.values()) if "ok" not in r else "ok")

    return go


def search(a: argparse.Namespace) -> None:
    r = call("/api/search?" + urllib.parse.urlencode({"q": a.query}))
    for c in r["library"]:
        print("library ", line(c))
    for c in r["catalog"]:
        print(f"apple    {c['title']} / {c['artist']}  {c['url']}")


def request(a: argparse.Namespace) -> None:
    r = call("/api/request", {"query": a.query, "kind": a.kind, "url": a.url, "next": a.next})
    end = time.monotonic() + 150
    while r["status"] in ("searching", "downloading") and time.monotonic() < end:
        time.sleep(0.7)
        r = next((x for x in call("/api/state")["requests"] if x["id"] == r["id"]), r)
    print(r["status"], r["message"], line(r["card"]) if r["card"] else "")


def status(_: argparse.Namespace) -> None:
    s = call("/api/state")
    n = s["now"]
    print(
        f"{'Playing' if s['playing'] else 'Paused' if s['started'] else 'Ready'} at {URL}, {s['settings']['mode']} mode, on {s['outputs']['active_name']}"
    )
    if n:
        print(f"now  {line(n['card'])}")
    if s["next"]:
        print(f"next {line(s['next']['card'])} ({s['next']['status']})")
    for x in (s["outputs"]["error"], None if s["downloads"]["ready"] else s["downloads"]["message"]):
        if x:
            print("note", x)


def control(action: str, _: argparse.Namespace) -> None:
    call("/api/control", {"action": action})
    print("ok")


def stop(_: argparse.Namespace) -> None:
    if not running():
        print("The DJ was not running")
        return
    call("/api/shutdown", {})
    for _i in range(40):
        time.sleep(0.25)
        if not running():
            print("Stopped")
            return
    raise Problem("The DJ is still shutting down")


def learn(a: argparse.Namespace) -> None:
    from . import learn as learner
    from . import songs

    if a.action == "start":
        print("Learning in the background" if learner.start() else "Already learning")
    elif a.action == "stop":
        print("Stopped" if learner.stop() else "It was not learning")
    print(
        f"{len(songs.known())} songs known, {'learning' if learner.active() else 'not learning'}. Log: {learner.LOG}"
    )
    if a.action == "status" and learner.LOG.exists():
        print(*learner.LOG.read_text().splitlines()[-3:], sep="\n")


def serve(a: argparse.Namespace) -> None:
    from .server import main as run

    run(a.mode)


def main() -> None:
    p = argparse.ArgumentParser(prog="dj", description=__doc__)
    sub = p.add_subparsers(required=True, metavar="command")

    def cmd(name: str, fn: Any, text: str, *args: tuple[Any, ...]) -> None:
        c = sub.add_parser(name, help=text)
        for names, kw in args:
            c.add_argument(*names, **kw)
        c.set_defaults(run=fn)

    def arg(*names: str, **kw: Any) -> tuple[Any, ...]:
        return names, kw

    flag = {"action": "store_true"}
    cmd(
        "start",
        start,
        "start the server and open the page",
        arg("--agent", **flag),
        arg("--auto", **flag),
        arg("--play", **flag),
        arg("--no-open", **flag),
    )
    cmd("stop", stop, "fade out and quit")
    cmd("status", status, "what is on")
    for action, text in (
        ("play", "play"),
        ("pause", "pause"),
        ("skip", "leave this song now"),
        ("mix-now", "bring the next mix forward"),
    ):
        cmd(
            action,
            partial(control, action.replace("-", "_")),
            text,
        )
    cmd(
        "set",
        change,
        "change settings, e.g. energy=peak style=smooth length=short mode=auto bleep=true",
        arg("pairs", nargs="+"),
    )
    n = arg("-n", type=int, default=10, help="how many ideas")
    cmd("brief", brief, "everything needed to choose the next move", n)
    cmd(
        "wait",
        wait,
        "hold until a new song, request or change, then brief",
        arg("--timeout", type=float, default=240),
        n,
    )
    cmd("search", search, "find songs here and on Apple Music", arg("query"))
    cmd("options", options, "how a song could follow this one", arg("song", help="id or name"))
    cmd("plan", plan, "decide the next mix (or open the set)", arg("song", help="id or name"), arg("--style"), arg("--exit", type=float, help="seconds in the current song"),
        arg("--entry", type=float, help="seconds in the next song"), arg("--semis", type=int), arg("--why", default=""), arg("--score", help="JSON file with a mix you wrote, or -"))  # fmt: skip
    cmd(
        "queue",
        simple("/api/agent/queue", "song", "why", "next"),
        "line a song up",
        arg("song"),
        arg("--why", default=""),
        arg("--next", **flag),
    )
    cmd(
        "request",
        request,
        "find, download if needed, and queue",
        arg("query"),
        arg("--kind", default="auto"),
        arg("--url"),
        arg("--next", **flag),
    )
    cmd("say", simple("/api/agent/say", "text"), "write in the DJ log on the page", arg("text"))
    cmd(
        "learn",
        learn,
        "get to know the whole library ahead of time, in the background",
        arg("action", nargs="?", default="start", choices=("start", "stop", "status")),
    )
    cmd("serve", serve, "run the server in this terminal", arg("--mode"))
    a = p.parse_args()
    try:
        a.run(a)
    except (Problem, OSError, ValueError) as e:
        sys.exit(f"dj: {e}")
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
