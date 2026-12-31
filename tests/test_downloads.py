"""Tests for dj.downloads. gamdl is always a fake script; nothing is downloaded."""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from dj import config, downloads
from dj.downloads import DownloadError, clean_url, download, status

pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning")

URL = "https://music.apple.com/us/album/hello/1544494115?i=1544494392&uo=4"

FAKE = """#!{python}
import pathlib, sys, time
args = sys.argv[1:]
here = pathlib.Path({here!r})
(here / "args").write_text("\\n".join(args))
(here / "stdin").write_text(repr(sys.stdin.read()))
mode = (here / "mode").read_text()
if mode == "auth":
    print("Apple Account email: requires an interactive terminal"); sys.exit(1)
if mode == "region":
    print("Media is unavailable in this storefront"); sys.exit(1)
if mode == "hang":
    (here / "pid").write_text(str(__import__("os").getpid())); time.sleep(60)
with (here / "log").open("a") as f: f.write("start\\n")
print("Downloading song"); sys.stdout.flush(); time.sleep(0.1)
print("Decrypting"); sys.stdout.flush()
out = pathlib.Path(args[args.index("--output-dir") + 1]) / "Adele" / "25"
out.mkdir(parents=True)
(out / "01 Hello.lrc").write_text("[00:01.00]hello")
(out / "01 Hello.m4a").write_bytes(b"new audio")
with (here / "log").open("a") as f: f.write("end\\n")
"""


@pytest.fixture
def fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake gamdl; write its behaviour to the returned folder's 'mode' file."""
    script = tmp_path / "gamdl"
    script.write_text(FAKE.format(python=sys.executable, here=str(tmp_path)))
    script.chmod(0o755)
    account = tmp_path / "account.json"
    account.write_bytes(b"x" * 9000)
    (tmp_path / "mode").write_text("ok")
    monkeypatch.setattr(downloads, "GAMDL", script)
    monkeypatch.setattr(downloads, "ACCOUNT_FILE", account)
    monkeypatch.setattr(downloads, "_auth_failed_at", None)
    monkeypatch.setattr(downloads, "_download_lock", asyncio.Lock())
    monkeypatch.setattr(config, "DOWNLOAD_DIR", tmp_path / "music")
    return tmp_path


@pytest.mark.unit
def test_download_success(fake: Path) -> None:
    said: list[str] = []
    path = asyncio.run(download(URL, said.append))
    assert path == fake / "music" / "Adele" / "25" / "01 Hello.m4a"
    assert path.read_bytes() == b"new audio"
    assert path.with_suffix(".lrc").exists()
    assert said == ["Starting", "Downloading", "Unlocking", "Done"]
    args = (fake / "args").read_text().splitlines()
    assert args[:2] == ["rip", clean_url(URL)]
    assert (fake / "stdin").read_text() == "''"
    assert list((fake / "music" / ".incoming").iterdir()) == []


@pytest.mark.unit
def test_an_existing_song_is_not_replaced(fake: Path) -> None:
    path = fake / "music" / "Adele" / "25" / "01 Hello.m4a"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"already here")
    assert asyncio.run(download(URL, lambda _: None)) == path
    assert path.read_bytes() == b"already here"


@pytest.mark.unit
def test_auth_failure_is_remembered_until_the_next_sign_in(fake: Path) -> None:
    (fake / "mode").write_text("auth")
    assert status()["ready"]
    with pytest.raises(DownloadError, match="gamdl auth"):
        asyncio.run(download(URL, lambda _: None))
    assert not status()["ready"]
    account = fake / "account.json"
    os.utime(account, ns=(1, account.stat().st_mtime_ns + 1_000_000_000))
    assert status()["ready"]


@pytest.mark.unit
def test_status_before_sign_in_or_install(fake: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (fake / "account.json").write_bytes(b"x" * 404)
    assert not status()["ready"]
    assert "gamdl auth" in status()["message"]
    with pytest.raises(DownloadError, match="gamdl auth"):
        asyncio.run(download(URL, lambda _: None))
    assert not (fake / "args").exists()
    monkeypatch.setattr(downloads, "GAMDL", fake / "missing")
    assert "not installed" in status()["message"]


@pytest.mark.unit
def test_other_failures_are_readable(fake: Path) -> None:
    (fake / "mode").write_text("region")
    with pytest.raises(DownloadError, match="country"):
        asyncio.run(download(URL, lambda _: None))
    assert status()["ready"]


@pytest.mark.unit
def test_timeout_ends_the_process(fake: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (fake / "mode").write_text("hang")
    monkeypatch.setattr(downloads, "DOWNLOAD_TIMEOUT", 1.5)
    with pytest.raises(DownloadError, match="too long"):
        asyncio.run(download(URL, lambda _: None))
    with pytest.raises(ProcessLookupError):
        os.kill(int((fake / "pid").read_text()), 0)


@pytest.mark.unit
def test_one_download_at_a_time(fake: Path) -> None:
    async def both() -> None:
        await asyncio.gather(*(download(URL, lambda _: None) for _ in range(2)))

    asyncio.run(both())
    assert (fake / "log").read_text().split() == ["start", "end"] * 2


@pytest.mark.unit
@pytest.mark.parametrize(
    "url",
    [
        "http://music.apple.com/us/album/x/1?i=2",
        "https://evil.example/us/album/x/1?i=2",
        "https://music.apple.com.evil.example/us/album/x/1?i=2",
        "https://user@music.apple.com/us/album/x/1?i=2",
        "https://music.apple.com/us/album/x/1",
        "https://music.apple.com/us/artist/x/1",
        "https://music.apple.com:99999/us/song/1",
        "--help",
        "",
    ],
)
def test_bad_urls(url: str) -> None:
    with pytest.raises(DownloadError):
        clean_url(url)


@pytest.mark.unit
def test_good_urls() -> None:
    assert clean_url(URL).endswith("/hello/1544494115?i=1544494392")
    song = "https://music.apple.com/us/song/hello/1544494392"
    assert clean_url(song) == song


# -- catalogue --------------------------------------------------------------


def row(title: str, artist: str, album: str = "", **extra: Any) -> dict[str, Any]:
    return {
        "trackName": title,
        "artistName": artist,
        "collectionName": album,
        "trackViewUrl": URL,
        "artworkUrl100": "https://x.example/a/100x100bb.jpg",
        "trackTimeMillis": 175459,
        **extra,
    }


@pytest.fixture
def catalogue(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, str]]:
    """Canned Apple results; returns the requests that were made."""
    calls: list[dict[str, str]] = []
    rows = [
        row("Espresso (On Vacation Version)", "Sabrina Carpenter"),
        row("Espresso", "Sing2Piano", "Espresso (Karaoke Version)"),
        row("Espresso", "Sabrina Carpenter", trackExplicitness="cleaned"),
        row("Espresso", "Sabrina Carpenter", "Short n' Sweet"),
        row("Espresso (Karaoke Version)", "Sing King"),
        row("Taste", "Sabrina Carpenter"),
    ]

    async def request(params: dict[str, str]) -> dict[str, Any]:
        calls.append(params)
        return {"results": rows}

    monkeypatch.setattr(downloads, "_request", request)
    downloads._cache.clear()
    downloads._calls.clear()
    return calls


@pytest.mark.unit
def test_search_prefers_the_original(catalogue: list[dict[str, str]]) -> None:
    found = asyncio.run(downloads.search_catalog("espresso sabrina carpenter", 3))
    assert found[0] == {
        "title": "Espresso",
        "artist": "Sabrina Carpenter",
        "album": "Short n' Sweet",
        "art_url": "https://x.example/a/600x600bb.jpg",
        "url": URL,
        "duration": 175.5,
    }
    assert len(found) == 3
    karaoke = asyncio.run(downloads.search_catalog("espresso karaoke"))
    assert "Karaoke" in karaoke[0]["title"] + karaoke[0]["album"]


@pytest.mark.unit
def test_search_is_cached(catalogue: list[dict[str, str]]) -> None:
    for _ in range(3):
        asyncio.run(downloads.search_catalog("espresso"))
    assert len(catalogue) == 1


@pytest.mark.unit
def test_artist_top_is_only_that_artist(catalogue: list[dict[str, str]]) -> None:
    found = asyncio.run(downloads.artist_top("sabrina carpenter", 10))
    assert [r["title"] for r in found][:2] == ["Espresso", "Taste"]
    assert {r["artist"] for r in found} == {"Sabrina Carpenter"}


@pytest.mark.unit
def test_rate_limit_fails_politely(catalogue: list[dict[str, str]]) -> None:
    downloads._calls.extend([time.monotonic()] * downloads.CALLS_PER_MINUTE)
    with pytest.raises(DownloadError, match="Too many"):
        asyncio.run(downloads.search_catalog("something new"))
    downloads._calls.clear()
