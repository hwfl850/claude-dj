"""Tests for dj.library."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from mutagen.mp4 import MP4, MP4Cover

from dj import config, library
from dj.library import Library, camelot, normalize, parse_lrc, phrase_label, playable
from dj.models import Track

pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning")


def song(
    title: str,
    artist: str,
    genre: str = "Pop",
    year: int | None = 2016,
    duration: float = 200.0,
    album: str = "",
) -> Track:
    ident = f"{title}|{artist}"
    return Track(
        id=ident,
        path=f"/music/{ident}.m4a",
        title=title,
        artist=artist,
        album=album,
        genre=genre,
        year=year,
        duration=duration,
    )


@pytest.fixture
def songs() -> Library:
    return Library(
        [
            song("Lose Yourself", "Eminem", "Hip-Hop/Rap", 2002),
            song("Love Yourself", "Justin Bieber", "Pop", 2015),
            song("STAY", "The Kid LAROI & Justin Bieber", "Pop", 2021),
            song("Stay With Me", "Sam Smith", "Pop", 2014),
            song("Halo (feat. Nobody)", "Beyoncé", "R&B/Soul", 2008),
            song("Yellow", "Coldplay", "Alternative", 2000),
            song("Tears", "Sabrina Carpenter", "Pop", 2025),
            song("Ice Ice Baby", "Vanilla Ice", "Hip-Hop/Rap", 1990),
            song("Hey Jude", "The Beatles", "Rock", 1968),
            song("Pepas", "Farruko", "Urbano latino", 2021),
            song("Levels", "Avicii", "Dance", 2011),
            song("Something in the Orange", "Zach Bryan", "Country", 2022),
            song("Jingle Bell Rock", "Bobby Helms", "Holiday", 1957),
            song("夜に駆ける", "YOASOBI", "J-Pop", 2019),
        ]
    )


@pytest.mark.unit
def test_parse_lrc_orders_lines_and_drops_blanks() -> None:
    text = "[ar:Someone]\n[00:12.50]two\n[00:01.00][01:00.00]one\n[00:20.00]  \n"
    assert parse_lrc(text) == ((1.0, "one"), (12.5, "two"), (60.0, "one"))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "code"),
    [
        ("Db", "3B"),
        ("Bbm", "3A"),
        ("C", "8B"),
        ("Am", "8A"),
        ("F#m", "11A"),
        ("Abm", "1A"),
        ("B", "1B"),
        ("8a", "8A"),
        ("", None),
        (None, None),
        ("H", None),
    ],
)
def test_camelot(name: str | None, code: str | None) -> None:
    assert camelot(name) == code


@pytest.mark.unit
def test_phrase_labels() -> None:
    assert phrase_label(1, 5) == "chorus"
    assert phrase_label(2, 9) == "chorus"
    assert phrase_label(3, 8) == "bridge"
    assert phrase_label(2, 4) == "verse"


@pytest.mark.unit
def test_normalize() -> None:
    assert normalize("Beyoncé – Halo (feat. X) [Live!]") == "beyonce halo live"
    assert normalize("Don't & A$AP") == "dont and asap"
    assert normalize("夜に駆ける")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("query", "title"),
    [
        ("lose yourself", "Lose Yourself"),
        ("loose yourself by emnem", "Lose Yourself"),
        ("stay", "STAY"),
        ("eminem lose yourself", "Lose Yourself"),
        ("beyonce halo", "Halo (feat. Nobody)"),
        ("somthing in the ornge", "Something in the Orange"),
        ("夜に駆ける", "夜に駆ける"),
    ],
)
def test_search_and_classify_songs(songs: Library, query: str, title: str) -> None:
    assert songs.search(query)[0].title == title
    kind, found = songs.classify(query)
    assert (kind, found[0].title) == ("song", title)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("query", "count"),
    [
        ("Justin Bieber", 2),
        ("beatles", 1),
        ("beyonce", 1),
        ("songs by zack brian", 1),
        ("play some avicii", 1),
    ],
)
def test_artists(songs: Library, query: str, count: int) -> None:
    kind, found = songs.classify(query)
    assert (kind, len(found)) == ("artist", count)
    assert found == songs.by_artist(query)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("query", "titles"),
    [
        ("rap", {"Lose Yourself", "Ice Ice Baby"}),
        ("90s hip hop", {"Ice Ice Baby"}),
        ("edm", {"Levels"}),
        ("r&b", {"Halo (feat. Nobody)"}),
        ("some country music", {"Something in the Orange"}),
        ("latin", {"Pepas"}),
        ("christmas", {"Jingle Bell Rock"}),
        ("1960s", {"Hey Jude"}),
        ("indie", {"Yellow"}),
        ("oldies", {"Hey Jude", "Jingle Bell Rock"}),
    ],
)
def test_genres(songs: Library, query: str, titles: set[str]) -> None:
    kind, found = songs.classify(query)
    assert kind == "genre"
    assert {t.title for t in found} == titles


@pytest.mark.unit
@pytest.mark.parametrize("query", ["hello", "espresso sabrina carpenter", "cruel summer", "", "???"])
def test_unknown_requests_go_to_the_catalogue(songs: Library, query: str) -> None:
    assert songs.classify(query) == ("song", [])


@pytest.mark.unit
def test_playable() -> None:
    assert playable(song("Fine", "A"))
    assert not playable(song("Tiny", "A", duration=60))
    assert not playable(song("Huge", "A", duration=600))
    assert not playable(song("-Interlude-", "A"))
    assert not playable(song("Fine", "A", genre="Spoken Word"))


# -- files ------------------------------------------------------------------


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    for name in ("MUSIC_DIR", "DOWNLOAD_DIR", "DATA_DIR", "REKORDBOX_DIR"):
        (tmp_path / name).mkdir()
        monkeypatch.setattr(config, name, tmp_path / name)
    return tmp_path


@pytest.fixture
def make_song(tmp_path: Path) -> Callable[..., Path]:
    def make(path: Path, title: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        wav = tmp_path / "silence.wav"
        if not wav.exists():
            import soundfile

            soundfile.write(wav, [[0.0, 0.0]] * 22050, 44100)
        subprocess.run(
            ["/usr/bin/afconvert", "-f", "m4af", "-d", "aac", str(wav), str(path)],
            check=True,
        )
        audio = MP4(path)
        audio["\xa9nam"], audio["\xa9ART"] = title, "Tester"
        audio["\xa9day"] = "2003-05-01"
        audio["covr"] = [MP4Cover(b"\x89PNG fake", MP4Cover.FORMAT_PNG)]
        audio.save()
        return path

    return make


@pytest.mark.unit
def test_load_caches_and_notices_changes(
    folders: Path, make_song: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = make_song(config.MUSIC_DIR / "a.m4a", "One")
    make_song(config.DOWNLOAD_DIR / "Tester" / "b.m4a", "Two")
    make_song(config.DOWNLOAD_DIR / ".incoming" / "x" / "c.m4a", "Half done")
    (config.MUSIC_DIR / "broken.m4a").write_bytes(b"not audio")
    loaded = Library.load()
    assert {(t.title, t.source, t.year) for t in loaded.all()} == {
        ("One", "library", 2003),
        ("Two", "download", 2003),
    }

    reads: list[Path] = []
    real = library.read_track

    def spy(path: Path) -> Track | None:
        reads.append(path)
        return real(path)

    monkeypatch.setattr(library, "read_track", spy)
    assert Library.load().all() == loaded.all()
    assert reads == []
    first.with_suffix(".lrc").write_text("[00:01.00]hi")
    again = Library.load()
    assert reads == [first]
    track = next(t for t in again.all() if t.title == "One")
    assert track.lyrics == ((1.0, "hi"),)
    assert again.artwork(track.id) == (b"\x89PNG fake", "image/png")
    assert again.artwork("nope") is None


@pytest.mark.unit
def test_add_is_kept_and_thread_safe(folders: Path, make_song: Callable[..., Path]) -> None:
    current = Library.load()
    paths = [make_song(config.DOWNLOAD_DIR / f"{i}.m4a", f"Song {i}") for i in range(4)]
    threads = [threading.Thread(target=current.add, args=(p,)) for p in paths]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(current) == 4
    assert len(Library.load()) == 4
    bad = config.DOWNLOAD_DIR / "bad.m4a"
    bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="not a playable"):
        current.add(bad)


@pytest.mark.unit
def test_bad_rekordbox_and_bad_index_do_not_stop_loading(
    folders: Path, make_song: Callable[..., Path]
) -> None:
    make_song(config.MUSIC_DIR / "a.m4a", "One")
    database = config.REKORDBOX_DIR / "master.db"
    database.write_bytes(b"garbage")
    (config.DATA_DIR / "library.json").write_text("{oops")
    assert [t.title for t in Library.load().all()] == ["One"]
    assert database.read_bytes() == b"garbage"


@pytest.mark.integration
def test_real_library() -> None:
    if not config.MUSIC_DIR.is_dir():
        pytest.skip("the music folder is not here")
    Library.load()
    started = time.perf_counter()
    real = Library.load()
    assert time.perf_counter() - started < 1.0
    assert len(real) > 600
    if (config.REKORDBOX_DIR / "master.db").exists():
        assert sum(bool(t.bpm and t.key and t.phrases) for t in real.all()) > 600
