"""The local web server: the page, its live feed, and the endpoints the page and the agent use."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import logging.handlers
import os
import signal
import subprocess
from collections.abc import Awaitable, Callable
from typing import Any

from aiohttp import WSMsgType, web

from . import analysis, downloads
from .config import DATA_DIR, HOST, PORT, WEB_DIR
from .devices import DeviceError, Player
from .engine import Engine, Refused
from .library import Library
from .models import Track
from .worker import Worker, WorkerError, clear_mixes

log = logging.getLogger("dj.server")
ENGINE = web.AppKey("engine", Engine)
STOP = web.AppKey("stop", asyncio.Event)
HOSTS = {f"{h}:{PORT}" for h in ("127.0.0.1", "localhost")}
ORIGINS = {f"http://{h}" for h in HOSTS}
Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


@web.middleware
async def guard(request: web.Request, handler: Handler) -> web.StreamResponse:
    """Only this Mac's own page and tools may talk to the DJ, and errors are always JSON."""
    origin = request.headers.get("Origin")
    if request.host not in HOSTS or (origin is not None and origin not in ORIGINS):
        return web.json_response({"error": "This DJ only answers its own page"}, status=403)
    if request.method == "POST" and request.content_type != "application/json":
        return web.json_response({"error": "Send JSON"}, status=415)
    try:
        response = await handler(request)
    except web.HTTPException as e:
        if e.status < 400:
            raise
        return web.json_response({"error": e.reason}, status=e.status)
    except (Refused, WorkerError, DeviceError, downloads.DownloadError, ValueError) as e:
        return web.json_response({"error": str(e)}, status=400)
    except (KeyError, TypeError) as e:
        log.warning("bad request to %s: %r", request.path, e)
        return web.json_response({"error": f"Something in that request is missing or wrong: {e}"}, status=400)
    if request.path == "/" or request.path.startswith("/web/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


async def body(request: web.Request) -> dict[str, Any]:
    data = await request.json()
    if not isinstance(data, dict):
        raise Refused("Send a JSON object")
    return data


routes = web.RouteTableDef()


@routes.get("/")
async def index(_: web.Request) -> web.StreamResponse:
    return web.FileResponse(WEB_DIR / "index.html")


@routes.get("/api/state")
async def get_state(request: web.Request) -> web.StreamResponse:
    return web.json_response(request.app[ENGINE].state())


@routes.get("/api/wave/{id}")
async def wave(request: web.Request) -> web.StreamResponse:
    track = request.app[ENGINE].lib.get(request.match_info["id"])
    if track is None or not analysis.is_ready(track.id):
        raise web.HTTPNotFound(reason="Not analysed yet")

    def make() -> str:
        an = analysis.load(track)
        return json.dumps(
            {
                "duration": an.duration,
                "points": [[round(float(v), 3) for v in p] for p in an.wave],
                "sections": an.sections_json(),
                "hook": an.hook_json(),
            }
        )

    return web.json_response(text=await asyncio.to_thread(make))


@routes.get("/art/{id}")
async def art(request: web.Request) -> web.StreamResponse:
    found = await asyncio.to_thread(request.app[ENGINE].lib.artwork, request.match_info["id"])
    if found is None:
        raise web.HTTPNotFound(reason="No cover")
    return web.Response(body=found[0], content_type=found[1], headers={"Cache-Control": "max-age=86400"})


@routes.get("/api/search")
async def search(request: web.Request) -> web.StreamResponse:
    q = request.query.get("q", "")[:200]
    lib = request.app[ENGINE].lib

    def local() -> list[Track]:  # two copies of a song are one answer
        first: dict[tuple[str, str], Track] = {}
        for t in lib.search(q, 16):
            first.setdefault((t.title.casefold(), t.artist.casefold()), t)
        return list(first.values())[:8]

    async def online() -> list[dict[str, Any]]:
        with contextlib.suppress(downloads.DownloadError, TimeoutError):
            return await asyncio.wait_for(downloads.search_catalog(q, 6), 5)
        return []

    if request.query.get("where") == "library":  # at once, while Apple's answer is on its way
        mine = await asyncio.to_thread(local)
        return web.json_response({"library": [t.card() for t in mine], "catalog": []})
    mine, catalog = await asyncio.gather(asyncio.to_thread(local), online())
    have = {(t.title.casefold(), t.artist.casefold()) for t in mine}
    catalog = [c for c in catalog if (c["title"].casefold(), c["artist"].casefold()) not in have]
    return web.json_response({"library": [t.card() for t in mine], "catalog": catalog})


@routes.post("/api/request")
async def post_request(request: web.Request) -> web.StreamResponse:
    return web.json_response(await request.app[ENGINE].request(await body(request)))


@routes.post("/api/control")
async def control(request: web.Request) -> web.StreamResponse:
    await request.app[ENGINE].control(str((await body(request)).get("action")))
    return web.json_response({"ok": True})


@routes.post("/api/settings")
async def set_settings(request: web.Request) -> web.StreamResponse:
    request.app[ENGINE].set_settings(await body(request))
    return web.json_response(request.app[ENGINE].settings.__dict__)


@routes.post("/api/queue")
async def queue(request: web.Request) -> web.StreamResponse:
    b = await body(request)
    request.app[ENGINE].edit_queue(str(b["op"]), int(b["qid"]))
    return web.json_response({"ok": True})


@routes.post("/api/outputs")
async def outputs(request: web.Request) -> web.StreamResponse:
    b, e = await body(request), request.app[ENGINE]
    await e.speakers.choose(b.get("devices"), b.get("master"))
    e.changed()
    return web.json_response(e.speakers.state())


@routes.post("/api/outputs/test")
async def test_output(request: web.Request) -> web.StreamResponse:
    await request.app[ENGINE].speakers.test(str((await body(request))["uid"]))
    return web.json_response({"ok": True})


# --- the agent


@routes.get("/api/agent/brief")
async def brief(request: web.Request) -> web.StreamResponse:
    e = request.app[ENGINE]
    e.agent_here()
    return web.json_response(await asyncio.to_thread(e.brief, int(request.query.get("n", "10"))))


@routes.get("/api/agent/options")
async def options(request: web.Request) -> web.StreamResponse:
    e = request.app[ENGINE]
    e.agent_here()
    return web.json_response(await e.agent_options(request.query.get("song", "")))


@routes.post("/api/agent/plan")
async def plan(request: web.Request) -> web.StreamResponse:
    e = request.app[ENGINE]
    e.agent_here()
    return web.json_response(await e.agent_plan(await body(request)))


@routes.post("/api/agent/queue")
async def agent_queue(request: web.Request) -> web.StreamResponse:
    e, b = request.app[ENGINE], await body(request)
    e.agent_here()
    track = e.resolve(b.get("song"))
    e.enqueue(track, "dj", str(b.get("why") or ""), first=bool(b.get("next")))
    return web.json_response({"queued": f"{track.title} by {track.artist}"})


@routes.post("/api/agent/say")
async def say(request: web.Request) -> web.StreamResponse:
    e = request.app[ENGINE]
    e.agent_here()
    e.say(str((await body(request))["text"])[:400])
    return web.json_response({"ok": True})


@routes.get("/api/agent/wait")
async def wait(request: web.Request) -> web.StreamResponse:
    q = request.query
    out = await request.app[ENGINE].agent_wait(
        int(q.get("since", "0")), min(float(q.get("timeout", "240")), 900)
    )
    return web.json_response(out)


@routes.post("/api/shutdown")
async def shutdown(request: web.Request) -> web.StreamResponse:
    asyncio.get_running_loop().call_later(0.2, request.app[STOP].set)
    return web.json_response({"ok": True})


# --- the live feed


class Feed:
    """Sends state when it changes and pictures 30 times a second, to every open page."""

    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.pages: set[web.WebSocketResponse] = set()
        self.dirty = asyncio.Event()
        engine.on_change = self.dirty.set

    async def _send(self, text: str) -> None:
        async def one(ws: web.WebSocketResponse) -> None:
            try:
                await asyncio.wait_for(ws.send_str(text), 2)
            except (ConnectionError, TimeoutError, RuntimeError):
                self.pages.discard(ws)

        await asyncio.gather(*(one(ws) for ws in list(self.pages)))

    async def states(self) -> None:
        while True:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.dirty.wait(), 1.5)
            self.dirty.clear()
            if self.pages:
                try:
                    await self._send(json.dumps(self.engine.state()))
                except Exception:
                    log.exception("state")
            await asyncio.sleep(0.08)

    async def frames(self) -> None:
        loop = asyncio.get_running_loop()
        due = loop.time()
        while True:
            due = max(due + 1 / 30, loop.time())
            await asyncio.sleep(due - loop.time())
            if not self.pages or not self.engine.timeline.playing:
                continue
            try:
                f = self.engine.frame()
                if f:
                    await self._send(json.dumps(f))
            except Exception:
                log.exception("frame")
                await asyncio.sleep(1)


FEED = web.AppKey("feed", Feed)


@routes.get("/ws")
async def ws(request: web.Request) -> web.StreamResponse:
    feed = request.app[FEED]
    page = web.WebSocketResponse(heartbeat=20)
    await page.prepare(request)
    await page.send_str(json.dumps(feed.engine.state()))
    f = feed.engine.frame()
    if f:
        await page.send_str(json.dumps(f))
    feed.pages.add(page)
    try:
        async for m in page:
            if m.type == WSMsgType.ERROR:
                break
    finally:
        feed.pages.discard(page)
    return page


def make_app(engine: Engine, stop: asyncio.Event) -> web.Application:
    app = web.Application(middlewares=[guard], client_max_size=256 * 1024)
    app[ENGINE], app[STOP], app[FEED] = engine, stop, Feed(engine)
    app.add_routes(routes)
    app.router.add_static("/web", WEB_DIR)

    async def background(app: web.Application) -> Any:
        jobs = [asyncio.create_task(j) for j in (engine.run(), app[FEED].states(), app[FEED].frames())]
        yield
        for page in list(app[FEED].pages):
            await page.close()
        for j in jobs:
            j.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await engine.close()

    app.cleanup_ctx.append(background)
    return app


async def serve(mode: str | None = None) -> None:
    clear_mixes()
    lib = await asyncio.to_thread(Library.load)
    engine = Engine(lib, Player, Worker("prep"), Worker("mix"))
    if mode:
        engine.set_settings({"mode": mode})
    stop = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    runner = web.AppRunner(make_app(engine, stop), access_log=None, shutdown_timeout=2)
    await runner.setup()
    awake = None
    try:
        await web.TCPSite(runner, HOST, PORT).start()
        awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])  # noqa: ASYNC220
        log.info("ready with %d songs", len(lib))
        await stop.wait()
    finally:
        await runner.cleanup()
        if awake:
            awake.terminate()


def main(mode: str | None = None) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = logging.handlers.RotatingFileHandler(DATA_DIR / "dj.log", maxBytes=2_000_000, backupCount=1)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", handlers=[out]
    )
    asyncio.run(serve(mode))
