"""Finding songs in Apple's public catalogue and downloading them with gamdl."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import signal
import ssl
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import aiohttp
import certifi
from rapidfuzz import fuzz

from . import config
from .library import artist_names, normalize

log = logging.getLogger(__name__)

SEARCH_URL = "https://itunes.apple.com/search"
USER_AGENT = "Mozilla/5.0 (compatible; music-search)"
CALLS_PER_MINUTE = 18
MAX_WAIT = 8.0  # longest a search may wait for its turn
CACHE_SECONDS = 6 * 3600.0
CACHE_ENTRIES = 512


def _find_gamdl() -> Path:
    """Where gamdl is. Programs not started from a terminal often have a short PATH, so look around too."""
    usual = [Path.home() / ".local/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")]
    python = sorted(Path("/Library/Frameworks/Python.framework/Versions").glob("3.*/bin"), reverse=True)
    places = (Path(p) for p in (os.environ.get("DJ_GAMDL"), shutil.which("gamdl")) if p)
    found = (p for p in (*places, *(d / "gamdl" for d in (*usual, *python))) if p.exists())
    return next(found, Path("gamdl"))


GAMDL = _find_gamdl()
ACCOUNT_FILE = Path.home() / ".gamdl" / "apple-auth.json"
# Before sign-in the file only holds a device identity of a few hundred bytes.
SIGNED_IN_BYTES = 4096
DOWNLOAD_TIMEOUT = 300.0
SIGN_IN = "Open Terminal, run `gamdl auth`, and sign in once to turn on downloads."


class DownloadError(RuntimeError):
    """A search or download failed; the message is fit to show the user."""


# --------------------------------------------------------------------------
# Catalogue search

_VARIANTS = re.compile(
    r"\b(karaoke|tribute|cover(?:ed)?|made famous|originally performed|"
    r"in the style of|instrumental|backing track|sped up|speed up|slowed|nightcore|"
    r"8d|reverb|live|acoustic|remix(?:ed|es)?|mix(?:ed)?|demo|lullaby|ringtone|"
    r"edit|version|a ?cappella|workout|piano|orchestral|commentary|parody)\b"
)
_IMITATORS = re.compile(
    r"\b(karaoke|tribute|cover(?:s| band)?|made famous|originally performed|"
    r"in the style of|lullaby|ringtones?|workout|sped up|nightcore|"
    r"backing tracks?|kidz bop|party tyme|vitamin string)\b"
)

_cache: dict[tuple[str, ...], tuple[float, list[dict[str, Any]]]] = {}
_calls: deque[float] = deque()


async def _wait_for_turn() -> None:
    """Sliding one-minute window that keeps us under Apple's limit."""
    now = time.monotonic()
    while _calls and now - _calls[0] > 60:
        _calls.popleft()
    wait = 0.0
    if len(_calls) >= CALLS_PER_MINUTE:
        wait = 60 - (now - _calls[-CALLS_PER_MINUTE])
    if wait > MAX_WAIT:
        raise DownloadError("Too many searches at once. Try again in a minute.")
    _calls.append(now + max(wait, 0.0))
    if wait > 0:
        await asyncio.sleep(wait)


async def _request(params: dict[str, str]) -> dict[str, Any]:
    context = ssl.create_default_context(cafile=certifi.where())
    async with (
        aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=10),
            headers={"User-Agent": USER_AGENT},
        ) as session,
        session.get(SEARCH_URL, params=params, ssl=context) as response,
    ):
        if response.status in (403, 429):
            raise DownloadError("Apple's search is busy. Try again in a minute.")
        response.raise_for_status()
        return await response.json(content_type=None)


async def _search(term: str, **extra: str) -> list[dict[str, Any]]:
    params = {"term": term, "media": "music", "entity": "song", "limit": "50", **extra}
    key = tuple(f"{name}={value}" for name, value in sorted(params.items()))
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
        return hit[1]
    await _wait_for_turn()
    try:
        data = await _request(params)
    except (aiohttp.ClientError, TimeoutError, ValueError) as exc:
        log.warning("catalogue search failed: %s", exc)
        raise DownloadError("Could not reach Apple's music search.") from exc
    rows = [
        row
        for row in data.get("results", [])
        if row.get("trackName") and row.get("artistName") and row.get("trackViewUrl")
    ]
    if len(_cache) >= CACHE_ENTRIES:
        del _cache[next(iter(_cache))]
    _cache[key] = (time.monotonic(), rows)
    return rows


def _penalty(row: dict[str, Any], asked: str) -> float:
    """How unlike the original recording a result looks, unless asked for."""
    title = normalize(row["trackName"])
    where = normalize(f"{row['artistName']} {row.get('collectionName') or ''}")
    wanted = set(_VARIANTS.findall(asked))
    penalty = 0.0
    if set(_VARIANTS.findall(title)) - wanted:
        penalty += 25.0
    if not wanted and _IMITATORS.search(f"{title} {where}"):
        penalty += 60.0
    if "live" not in wanted and re.search(r"\blive\b", where):
        penalty += 15.0
    if row.get("isStreamable") is False:
        penalty += 30.0
    if row.get("trackExplicitness") == "cleaned":
        penalty += 8.0
    return penalty


def _relevance(row: dict[str, Any], query: str) -> float:
    """0-100 for how well the query names this title, artist, or both."""
    title = normalize(re.sub(r"\s*[\(\[].*?[\)\]]", "", row["trackName"]))
    title = title or normalize(row["trackName"])
    scores = [fuzz.ratio(query, title)]
    for name in artist_names(row["artistName"], row["trackName"]):
        scores += [
            fuzz.token_sort_ratio(query, f"{title} {name}"),
            fuzz.token_sort_ratio(query, name),
        ]
    return max(scores)


def _result(row: dict[str, Any]) -> dict[str, Any]:
    art = row.get("artworkUrl100") or ""
    return {
        "title": row["trackName"],
        "artist": row["artistName"],
        "album": row.get("collectionName") or "",
        "art_url": re.sub(r"/\d+x\d+(bb)?\.", r"/600x600\1.", art),
        "url": row["trackViewUrl"],
        "duration": round((row.get("trackTimeMillis") or 0) / 1000, 1),
    }


def _pick(
    rows: list[dict[str, Any]], score: Callable[[int, dict[str, Any]], float], limit: int
) -> list[dict[str, Any]]:
    """Best rows first, each song once."""
    order = sorted(range(len(rows)), key=lambda i: -score(i, rows[i]))
    chosen: dict[tuple[str, str], dict[str, Any]] = {}
    for i in order:
        row = rows[i]
        key = (normalize(row["trackName"]), normalize(row["artistName"]))
        chosen.setdefault(key, row)
    return [_result(row) for row in list(chosen.values())[: max(limit, 0)]]


async def search_catalog(query: str, limit: int = 6) -> list[dict[str, Any]]:
    """Songs matching free text, originals before covers, remixes and live takes.

    Each is ``{title, artist, album, art_url, url, duration}``. Raises
    ``DownloadError`` if the search cannot be done.
    """
    text = normalize(query)
    if not text:
        return []
    rows = await _search(" ".join(query.split())[:200])
    plain = " ".join(re.sub(r"\bby\b", " ", text).split()) or text
    # Apple sorts by popularity, so position counts, but less than a good match.
    return _pick(rows, lambda i, row: _relevance(row, plain) - _penalty(row, text) - i * 0.8, limit)


async def artist_top(artist: str, limit: int = 10) -> list[dict[str, Any]]:
    """An artist's most popular songs."""
    wanted = re.sub(r"^the ", "", normalize(artist))
    if not wanted:
        return []
    rows = await _search(" ".join(artist.split())[:200], attribute="artistTerm")

    def likeness(row: dict[str, Any]) -> float:
        names = artist_names(row["artistName"])
        return max(fuzz.ratio(wanted, name) for name in names)

    best = max((likeness(row) for row in rows), default=0.0)
    rows = [row for row in rows if likeness(row) >= max(75.0, best - 3)]
    return _pick(rows, lambda i, row: -_penalty(row, "") - i, limit)


# --------------------------------------------------------------------------
# gamdl

_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_AUTH = re.compile(
    r"interactive terminal|authentication failed|not authenticated|sign[ -]?in|"
    r"log ?in required|gamdl auth|subscription was not confirmed|unauthori[sz]ed",
    re.IGNORECASE,
)
_PROBLEMS = (
    (r"rate limit", "Apple Music is limiting downloads. Try again in a few minutes."),
    (r"another process is using", "Another gamdl is running. Wait for it to finish."),
    (r"storefront", "That song is not available in your country's Apple Music."),
    (r"not streamable", "That song cannot be streamed on Apple Music."),
    (r"codec or stream unavailable", "Apple Music has no usable audio for that song."),
    (r"decryption key", "Apple Music did not give a key for that song. Try again."),
    (r"network request failed", "The download lost its connection. Try again."),
    (r"no space left", "The disk is full."),
)

_download_lock = asyncio.Lock()
_auth_failed_at: int | None = None  # account file time when Apple refused us


def _account_stamp() -> tuple[int, int]:
    """Size and modification time only; the contents are never read."""
    try:
        stat = ACCOUNT_FILE.stat()
    except OSError:
        return 0, 0
    return stat.st_size, stat.st_mtime_ns


def status() -> dict[str, Any]:
    """``{ready, message}``: whether a download is likely to work."""
    if not os.access(GAMDL, os.X_OK):
        return {
            "ready": False,
            "message": "Downloads are off because gamdl is not installed.",
        }
    size, changed = _account_stamp()
    if size < SIGNED_IN_BYTES:
        return {"ready": False, "message": f"Not signed in. {SIGN_IN}"}
    if _auth_failed_at == changed:
        return {
            "ready": False,
            "message": f"Apple Music refused the saved sign-in. {SIGN_IN}",
        }
    return {"ready": True, "message": "Signed in to Apple Music."}


def clean_url(url: str) -> str:
    """A bare Apple Music link to one song, or DownloadError."""
    bad = DownloadError("That is not a link to a song on Apple Music.")
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError:
        raise bad from None
    if (
        parts.scheme != "https"
        or parts.hostname not in ("music.apple.com", "itunes.apple.com")
        or port not in (None, 443)
        or parts.username is not None
        or not re.fullmatch(r"/[\w\-./%]+", parts.path)
    ):
        raise bad
    base = f"https://music.apple.com{parts.path}"
    song = parse_qs(parts.query).get("i", [""])[0]
    if re.fullmatch(r"[0-9]+", song) and "/album/" in parts.path:
        return f"{base}?i={song}"
    if re.search(r"/song/(?:[^/]+/)?[0-9]+$", parts.path):
        return base
    raise bad


def _command(url: str, folder: Path) -> list[str]:
    return [
        str(GAMDL),
        "rip",
        url,
        "--output-dir",
        str(folder),
        "--no-progress",
        "--no-tracebacks",  # they could show account details
        "--no-database",
        "--song-codec-priority",
        "aac,aac-web",
        "--lyrics-file-format",
        "lrc",
    ]


def _progress_text(line: str) -> str | None:
    low = line.lower()
    for word, text in (
        ("decrypt", "Unlocking"),
        ("remux", "Finishing"),
        ("tag", "Finishing"),
        ("download", "Downloading"),
    ):
        if word in low:
            return text
    return None


async def _stop(process: asyncio.subprocess.Process) -> None:
    """End our own gamdl and any helper it started (it leads its own group)."""
    for sign, patience in ((signal.SIGTERM, 3.0), (signal.SIGKILL, 3.0)):
        try:
            os.killpg(process.pid, sign)
        except ProcessLookupError:
            break
        try:
            await asyncio.wait_for(process.wait(), patience)
            break
        except TimeoutError:
            continue


async def _run(url: str, folder: Path, on_progress: Callable[[str], None]) -> str:
    """Run gamdl and return what it printed."""
    env = {**os.environ, "COLUMNS": "400", "NO_COLOR": "1", "TERM": "dumb"}
    process = await asyncio.create_subprocess_exec(
        *_command(url, folder),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    lines: deque[str] = deque(maxlen=200)

    async def read() -> None:
        assert process.stdout is not None
        rest, last = "", None
        while chunk := await process.stdout.read(4096):
            rest += chunk.decode("utf-8", "replace")
            *whole, rest = re.split(r"[\r\n]+", rest)
            for line in whole:
                lines.append(_ANSI.sub("", line).strip())
                text = _progress_text(lines[-1])
                if text and text != last:
                    last = text
                    on_progress(text)
        lines.append(_ANSI.sub("", rest).strip())
        await process.wait()

    try:
        await asyncio.wait_for(read(), DOWNLOAD_TIMEOUT)
    except TimeoutError:
        raise DownloadError("The download took too long and was stopped.") from None
    finally:
        if process.returncode is None:
            await _stop(process)
    return "\n".join(line for line in lines if line)


def _problem(output: str) -> str:
    for pattern, message in _PROBLEMS:
        if re.search(pattern, output, re.IGNORECASE):
            return message
    return "The download did not work. Try another version of the song."


def _keep(folder: Path) -> Path | None:
    """Move the new song and lyrics into the download folder."""
    songs = sorted(
        (p for p in folder.rglob("*.m4a") if p.is_file() and p.stat().st_size > 0),
        key=lambda p: p.stat().st_size,
    )
    if not songs:
        return None
    song = songs[-1]
    target = config.DOWNLOAD_DIR / song.relative_to(folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    lyrics = song.with_suffix(".lrc")
    if lyrics.is_file() and not target.with_suffix(".lrc").exists():
        shutil.move(lyrics, target.with_suffix(".lrc"))
    if not target.exists():  # keep a copy that may be playing right now
        shutil.move(song, target)
    return target


async def download(url: str, on_progress: Callable[[str], None]) -> Path:
    """Download one song and return its .m4a; its .lrc lies beside it.

    One download runs at a time. Raises ``DownloadError``.
    """
    global _auth_failed_at
    address = clean_url(url)
    if _download_lock.locked():
        on_progress("Waiting for another download")
    async with _download_lock:
        state = status()
        if not state["ready"]:
            raise DownloadError(state["message"])
        # Hidden, so a library scan never sees a half-written file.
        folder = config.DOWNLOAD_DIR / ".incoming" / uuid.uuid4().hex
        try:
            folder.mkdir(parents=True)
            on_progress("Starting")
            output = await _run(address, folder, on_progress)
            path = _keep(folder)
        except OSError as exc:
            log.warning("download failed: %s", exc)
            raise DownloadError("Could not save the download on this Mac.") from exc
        finally:
            shutil.rmtree(folder, ignore_errors=True)
        if path is not None:
            _auth_failed_at = None
            on_progress("Done")
            return path
        if _AUTH.search(output):
            _auth_failed_at = _account_stamp()[1]
            raise DownloadError(status()["message"])
        raise DownloadError(_problem(output))
