"""The song library: tags, lyrics, rekordbox data, and search."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import threading
import unicodedata
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from mutagen.mp4 import MP4, MP4Cover
from rapidfuzz import fuzz

from . import config
from .models import Track, track_id

log = logging.getLogger(__name__)

INDEX_VERSION = 1
MIN_SECONDS, MAX_SECONDS = 75.0, 540.0
# Match scores (0-100) below these mean "not in the library".
MIN_ARTIST, MIN_SONG = 78.0, 80.0

# --------------------------------------------------------------------------
# Reading files

_LRC_TIME = re.compile(r"\[(\d+):(\d{1,2}(?:[.:]\d+)?)\]")
_LRC_WORD_TIME = re.compile(r"<\d+:\d+(?:[.:]\d+)?>")


def parse_lrc(text: str) -> tuple[tuple[float, str], ...]:
    """Timed, non-blank lines of an .lrc file in time order."""
    lines: list[tuple[float, str]] = []
    for raw in text.splitlines():
        stamps = _LRC_TIME.findall(raw)
        words = _LRC_WORD_TIME.sub("", _LRC_TIME.sub("", raw)).strip()
        if words:
            lines += [(round(int(m) * 60 + float(s.replace(":", ".")), 3), words) for m, s in stamps]
    return tuple(sorted(lines, key=lambda line: line[0]))


def _read_lyrics(path: Path) -> tuple[tuple[float, str], ...]:
    try:
        return parse_lrc(path.read_text("utf-8-sig", errors="replace"))
    except OSError:
        return ()


def read_track(path: Path) -> Track | None:
    """Tags and lyrics of one file; None if it is unreadable or DRM-locked."""
    try:
        audio = MP4(path)
    except Exception as exc:  # noqa: BLE001 - mutagen raises many types on damaged files
        log.warning("skipping %s: %s", path.name, exc)
        return None
    if (audio.info.codec or "").startswith("drms"):
        log.info("skipping DRM-protected %s", path.name)
        return None
    tags = audio.tags or {}

    def first(name: str) -> str:
        values = tags.get(name) or [""]
        return str(values[0]).strip()

    year = re.match(r"\d{4}", first("\xa9day"))
    download = path.is_relative_to(config.DOWNLOAD_DIR)
    return Track(
        id=track_id(path),
        path=str(path),
        title=first("\xa9nam") or re.sub(r"^(\d+-)?\d+ ", "", path.stem),
        artist=first("\xa9ART") or first("aART") or "Unknown artist",
        album=first("\xa9alb"),
        genre=first("\xa9gen"),
        year=int(year[0]) if year else None,
        duration=round(float(audio.info.length), 3),
        lyrics=_read_lyrics(path.with_suffix(".lrc")),
        source="download" if download else "library",
    )


def _stamp(path: Path) -> list[int]:
    """Changes whenever the song or its lyrics file changes."""
    stat = path.stat()
    try:
        lyrics = path.with_suffix(".lrc").stat().st_mtime_ns
    except OSError:
        lyrics = 0
    return [stat.st_mtime_ns, stat.st_size, lyrics]


def _song_files() -> Iterator[Path]:
    if config.MUSIC_DIR.is_dir():
        yield from sorted(config.MUSIC_DIR.absolute().glob("*.m4a"))
    root = config.DOWNLOAD_DIR.absolute()
    if root.is_dir():
        for path in sorted(root.rglob("*.m4a")):
            parts = path.relative_to(root).parts
            if not any(part.startswith(".") for part in parts):
                yield path


# --------------------------------------------------------------------------
# rekordbox

_PITCHES = {
    "C": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}


def camelot(name: str | None) -> str | None:
    """'Db' -> '3B', 'Bbm' -> '3A'. Camelot codes pass through."""
    name = (name or "").strip().replace("♭", "b").replace("♯", "#")
    if re.fullmatch(r"(1[0-2]|[1-9])[ABab]", name):
        return name.upper()
    match = re.fullmatch(r"([A-G][b#]?)\s*(m|min|minor|maj|major)?", name)
    pitch = _PITCHES.get(match[1]) if match else None
    if match is None or pitch is None:
        return None
    minor = match[2] in ("m", "min", "minor")
    # A minor key shares its number with the major three semitones up.
    major = (pitch + 3) % 12 if minor else pitch
    return f"{(major * 7 + 7) % 12 + 1}{'A' if minor else 'B'}"


_PHRASES = {
    1: {1: "intro", 2: "up", 3: "down", 5: "chorus", 6: "outro"},
    2: {1: "intro", 8: "bridge", 9: "chorus", 10: "outro"},
    3: {1: "intro", 8: "bridge", 9: "chorus", 10: "outro"},
}


def phrase_label(mood: int, kind: int) -> str:
    """rekordbox phrase numbers (mood: 1 high, 2 mid, 3 low) as a word."""
    return _PHRASES.get(mood, {}).get(kind, "verse")


def _read_phrases(ext: Path) -> tuple[tuple[float, str], ...]:
    from pyrekordbox.anlz import AnlzFile

    analysis = AnlzFile.parse_file(ext)
    if "PSSI" not in analysis.tag_types:
        return ()
    structure = analysis.get_tag("PSSI").content
    times = AnlzFile.parse_file(ext.with_suffix(".DAT")).get_tag("PQTZ").get_times()
    return tuple(
        (round(float(times[entry.beat - 1]), 3), phrase_label(structure.mood, entry.kind))
        for entry in structure.entries
        if 1 <= entry.beat <= len(times)
    )


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def _rekordbox_stamp() -> list[int]:
    stamp: list[int] = []
    for name in ("master.db", "master.db-wal"):
        try:
            stat = (config.REKORDBOX_DIR / name).stat()
            stamp += [stat.st_mtime_ns, stat.st_size]
        except OSError:
            stamp += [0, 0]
    return stamp


def _copy_database() -> Path:
    target = config.DATA_DIR / "rbcopy"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    for name in ("master.db", "master.db-wal", "master.db-shm"):
        source = config.REKORDBOX_DIR / name
        if source.exists():
            shutil.copy2(source, target / name)
    return target / "master.db"


def read_rekordbox(paths: Iterable[str], known: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """BPM, key and phrases by song path, from a copy of the database.

    ``known`` is an earlier result; unchanged analysis files are not reread.
    """
    from pyrekordbox import MasterDatabase

    logging.getLogger("pyrekordbox").setLevel(logging.ERROR)
    wanted = {_nfc(path): path for path in paths}
    found: dict[str, dict[str, Any]] = {}
    database = MasterDatabase(path=_copy_database())
    try:
        for row in database.get_content():
            path = wanted.get(_nfc(row.FolderPath or ""))
            if path is None or row.rb_local_deleted:
                continue
            entry: dict[str, Any] = {
                "bpm": row.BPM / 100 if row.BPM else None,
                "key": camelot(row.Key.ScaleName if row.Key else None),
                "analysis": None,
                "phrases": (),
            }
            if row.AnalysisDataPath:
                relative = row.AnalysisDataPath.lstrip("/")
                ext = (config.REKORDBOX_DIR / "share" / relative).with_suffix(".EXT")
                try:
                    entry["analysis"] = [str(ext), ext.stat().st_mtime_ns]
                    old = known.get(path)
                    if old and old["analysis"] == entry["analysis"]:
                        entry["phrases"] = old["phrases"]
                    else:
                        entry["phrases"] = _read_phrases(ext)
                except Exception as exc:  # noqa: BLE001 - one bad analysis file is no loss
                    log.debug("no phrases for %s: %s", path, exc)
            found[path] = entry
    finally:
        database.close()
    return found


# --------------------------------------------------------------------------
# Text matching

_FEAT = re.compile(
    r"[\(\[]\s*(?:feat|ft|featuring|with)\b\.?\s*([^\)\]]*)[\)\]]" r"|\s(?:feat|ft|featuring)\b\.?\s+(.*)$",
    re.IGNORECASE,
)
_LETTER_SIGNS = str.maketrans({"$": "s", "ø": "o", "đ": "d", "ł": "l", "ß": "ss"})


@lru_cache(maxsize=16384)
def normalize(text: str) -> str:
    """Lower case, no accents, punctuation or 'feat.' part; any script is kept."""
    text = _FEAT.sub(" ", text)
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = text.translate(_LETTER_SIGNS).replace("&", " and ").replace("+", " and ")
    text = re.sub(r"(?<=\w)!(?=\w)", "i", text)
    text = re.sub(r"['’‘`´.]", "", text)
    return " ".join(re.sub(r"[^\w]+|_", " ", text).split())


@lru_cache(maxsize=16384)
def _bare_title(title: str) -> str:
    """Title without bracketed extras or ' - Remastered 2011' endings."""
    bare = re.sub(r"\s*[\(\[].*?[\)\]]|\s+-\s+.*$", "", title)
    return normalize(bare) or normalize(title)


@lru_cache(maxsize=8192)
def artist_names(track_artist: str, title: str = "") -> tuple[str, ...]:
    """Normalised names: the full credit first, then each person, then guests."""
    guests = [a or b for a, b in _FEAT.findall(title) + _FEAT.findall(track_artist)]
    names = [normalize(track_artist)]
    for credit in (_FEAT.sub("", track_artist), *guests):
        names += [normalize(p) for p in re.split(r",|&|\sx\s|\sand\s", credit)]
    return tuple(dict.fromkeys(re.sub(r"^the ", "", n) for n in names if n))


def song_name(track: Track) -> tuple[str, str]:
    """The same for every version of a song: album, single, remix."""
    names = artist_names(track.artist)
    return _bare_title(track.title), names[min(1, len(names) - 1)] if names else ""


def _similar(query: str, text: str) -> float:
    """0-100. Typo tolerant; a missing word costs less than a wrong one."""
    if not query or not text:
        return 0.0
    if query == text:
        return 100.0
    whole = fuzz.ratio(query, text)
    squeezed = fuzz.ratio(query.replace(" ", ""), text.replace(" ", ""))
    return max(whole, squeezed, fuzz.token_sort_ratio(query, text)) * 0.99


def _artist_score(query: str, track: Track) -> float:
    query = re.sub(r"^the ", "", query)
    best = 0.0
    for rank, name in enumerate(artist_names(track.artist, track.title)):
        score = _similar(query, name)
        words = f" {name} "
        if len(query) >= 3 and f" {query} " in words:
            score = max(score, 90.0)
        elif len(query) >= 4 and f" {query}" in words:
            score = max(score, 82.0)
        elif f" {name} " in f" {query} " and query != name:
            score = min(score, 70.0)  # the other words name a song
        best = max(best, score - (2.0 if rank else 0.0))
    return best


def _title_score(query: str, track: Track) -> float:
    full, bare = normalize(track.title), _bare_title(track.title)
    score = max(_similar(query, bare), _similar(query, full))
    if len(query) >= 4 and f" {query}" in f" {full}":
        score = max(score, 80.0 + 15.0 * len(query) / len(full))
    return score


def _song_score(query: str, track: Track) -> float:
    """How well a normalised query names this song, by title, artist or both."""
    title, bare = normalize(track.title), _bare_title(track.title)
    scores = [_title_score(query, track), _artist_score(query, track) * 0.9]
    for name in artist_names(track.artist, track.title):
        for text in (title, bare):
            scores.append(fuzz.token_sort_ratio(query, f"{text} {name}") * 0.99)
    for match in re.finditer(r" by ", query):
        wanted_title, wanted_artist = query[: match.start()], query[match.end() :]
        by = _artist_score(wanted_artist, track)
        if by >= 70:
            scores.append(0.65 * _title_score(wanted_title, track) + 0.35 * by)
    return max(scores)


# --------------------------------------------------------------------------
# Genres and years

_Test = Callable[[Track], bool]
_CHRISTMAS = re.compile(
    r"\b(christmas|xmas|santa|jingle bells?|mistletoe|rudolph|let it snow|"
    r"silent night|winter wonderland|feliz navidad|noel)\b"
)


def _genre_test(pattern: str) -> _Test:
    regex = re.compile(pattern)
    return lambda track: bool(regex.search(normalize(track.genre)))


def is_christmas(track: Track) -> bool:
    text = normalize(f"{track.title} {track.album} {track.genre}")
    return bool(_CHRISTMAS.search(text)) or normalize(track.genre) == "holiday"


def _years(first: int, last: int) -> _Test:
    return lambda track: track.year is not None and first <= track.year <= last


_HIP_HOP = _genre_test(r"\b(hip hop|rap|trap|drill|grime)\b")
_DANCE = _genre_test(
    r"\b(dance|electronic|electronica|house|techno|trance|edm|dubstep|" r"garage|drum and bass|breakbeat)\b"
)
_LATIN = _genre_test(r"\b(latino?|latina|reggaeton|urbano|tropical|salsa|bachata|cumbia)\b")
_RNB = _genre_test(r"\b(r and b|rnb|soul|funk|motown)\b")
_ROCK = _genre_test(r"\b(rock|metal|punk|grunge)\b")
_INDIE = _genre_test(r"\b(indie|alternative|singer songwriter)\b")
_COUNTRY = _genre_test(r"\b(country|bluegrass|americana)\b")
_POP = _genre_test(r"^(?!.*(latino|j pop|k pop)).*\b(pop|adult contemporary)\b")
_KPOP = _genre_test(r"\bk pop\b")

_GENRES: dict[str, _Test] = {
    **dict.fromkeys(("hip hop", "hiphop", "rap", "trap", "drill"), _HIP_HOP),
    **dict.fromkeys(
        ("edm", "dance", "electronic", "electronica", "house", "techno", "trance"),
        _DANCE,
    ),
    **dict.fromkeys(("dubstep", "club", "rave", "drum and bass", "dnb"), _DANCE),
    **dict.fromkeys(("latin", "latino", "reggaeton", "spanish"), _LATIN),
    **dict.fromkeys(("r and b", "rnb", "r n b", "soul", "funk", "motown"), _RNB),
    **dict.fromkeys(("rock", "metal", "punk", "classic rock", "hard rock"), _ROCK),
    **dict.fromkeys(
        ("indie", "alternative", "alt", "indie rock", "alt rock", "alternative rock"),
        _INDIE,
    ),
    **dict.fromkeys(("folk", "singer songwriter"), _genre_test(r"\b(folk|singer)\b")),
    **dict.fromkeys(("country", "bluegrass", "americana"), _COUNTRY),
    "pop": _POP,
    **dict.fromkeys(("k pop", "kpop"), _KPOP),
    **dict.fromkeys(("j pop", "jpop"), _genre_test(r"\bj pop\b")),
    **dict.fromkeys(("christmas", "xmas", "holiday", "christmas carols"), is_christmas),
    "jazz": _genre_test(r"\bjazz\b"),
    "blues": _genre_test(r"\bblues\b"),
    "reggae": _genre_test(r"\b(reggae|dancehall|calypso)\b"),
    "classical": _genre_test(r"\bclassical\b"),
    **dict.fromkeys(("christian", "gospel", "worship"), _genre_test(r"christian|gospel")),
    **dict.fromkeys(
        ("soundtrack", "soundtracks", "musical", "musicals", "show tunes"),
        _genre_test(r"\b(soundtrack|musicals?|video game)\b"),
    ),
    **dict.fromkeys(("throwback", "throwbacks", "nostalgia"), _years(1980, 2014)),
    **dict.fromkeys(("old school", "oldschool", "retro"), _years(1900, 1999)),
    **dict.fromkeys(("oldies", "golden oldies"), _years(1900, 1979)),
}
_DECADE_WORDS = {
    "fifties": 1950,
    "sixties": 1960,
    "seventies": 1970,
    "eighties": 1980,
    "nineties": 1990,
    "noughties": 2000,
    "two thousands": 2000,
}
_FILLER = re.compile(
    r"\b(some|any|more|play|put on|give me|lets hear|please|music|songs?|tracks?|"
    r"tunes?|stuff|hits?|bangers?|vibes?|anthems?|playlist|genre|era|best of|"
    r"anything|something|only|like|early|late|from the|of the|the)\b"
)


def _strip_filler(query: str) -> str:
    return " ".join(_FILLER.sub(" ", query).split())


def genre_tests(query: str) -> tuple[_Test, ...]:
    """The filters a query names ('90s rap' has two); empty if any word is left."""
    text = normalize(query)
    tests: list[_Test] = []

    def decade(match: re.Match[str]) -> str:
        digits = int(match[1])
        first = digits if digits > 100 else (1900 if digits >= 30 else 2000) + digits
        tests.append(_years(first, first + 9))
        return " "

    text = re.sub(r"\b((?:19|20)?\d0) ?s\b", decade, text)
    for word, first in _DECADE_WORDS.items():
        if re.search(rf"\b{word}\b", text):
            tests.append(_years(first, first + 9))
            text = re.sub(rf"\b{word}\b", " ", text)
    if re.fullmatch(r"\s*(19[5-9]\d|20[0-3]\d)\s*", text):
        tests.append(_years(int(text), int(text)))
        text = ""
    text = _strip_filler(text)
    for name in sorted(_GENRES, key=len, reverse=True):
        if re.search(rf"\b{name}\b", text):
            tests.append(_GENRES[name])
            text = " ".join(re.sub(rf"\b{name}\b", " ", text).split())
    leftover = re.sub(r"\b(and|or|from|in)\b", "", text).strip()
    return () if leftover else tuple(tests)


# --------------------------------------------------------------------------
# What the DJ may play by itself

_NOT_SONGS = re.compile(
    r"\b(interlude|skit|spoken word|voice ?memo|voicemail|commentary|monologue|"
    r"audiobook|podcast|sound effects?)\b"
)
_NOT_MUSIC_GENRES = re.compile(r"\b(spoken|comedy|audiobooks?|podcasts?|speech)\b")


def playable(track: Track) -> bool:
    """False for interludes, spoken word, and very short or very long tracks."""
    return (
        MIN_SECONDS <= track.duration <= MAX_SECONDS
        and not _NOT_SONGS.search(normalize(track.title))
        and not _NOT_MUSIC_GENRES.search(normalize(track.genre))
    )


# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Index:
    tracks: dict[str, Track]
    stamps: dict[str, list[int]]  # by path; includes skipped files
    rekordbox: dict[str, dict[str, Any]]
    rekordbox_stamp: list[int]


def _index_file() -> Path:
    return config.DATA_DIR / "library.json"


def _track_from_json(data: dict[str, Any]) -> Track:
    data["lyrics"] = tuple((t, text) for t, text in data["lyrics"])
    data["phrases"] = tuple((t, label) for t, label in data["phrases"])
    return Track(**data)


def _read_index() -> _Index:
    try:
        data = json.loads(_index_file().read_text("utf-8"))
        if data["version"] != INDEX_VERSION:
            raise ValueError("old version")
        tracks = [_track_from_json(item) for item in data["tracks"]]
        return _Index(
            {track.path: track for track in tracks},
            data["stamps"],
            data["rekordbox"],
            data["rekordbox_stamp"],
        )
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("rebuilding the library index: %s", exc)
    return _Index({}, {}, {}, [])


class Library:
    """All known songs. Safe to share between threads."""

    def __init__(self, tracks: Iterable[Track] = ()) -> None:
        self._lock = threading.RLock()
        self._tracks: dict[str, Track] = {track.id: track for track in tracks}
        self._stamps: dict[str, list[int]] = {}
        self._rekordbox: dict[str, dict[str, Any]] = {}
        self._rekordbox_stamp: list[int] = []

    @classmethod
    def load(cls, refresh: bool = False) -> Library:
        """Read the index and bring it up to date; ``refresh`` rereads everything."""
        old = _Index({}, {}, {}, []) if refresh else _read_index()
        library = cls()
        changed = False
        found: dict[str, Track] = {}
        for path in _song_files():
            key = str(path)
            try:
                stamp = _stamp(path)
            except OSError:
                continue
            library._stamps[key] = stamp
            if old.stamps.get(key) == stamp:
                track = old.tracks.get(key)
            else:
                track, changed = read_track(path), True
            if track:
                found[key] = track
        changed |= old.stamps.keys() != library._stamps.keys()
        library._rekordbox = old.rekordbox
        library._rekordbox_stamp = old.rekordbox_stamp
        stamp = _rekordbox_stamp()
        if any(stamp) and (changed or stamp != old.rekordbox_stamp):
            try:
                library._rekordbox = read_rekordbox(found, old.rekordbox)
                library._rekordbox_stamp = stamp
                changed = True
            except Exception as exc:  # noqa: BLE001 - optional extra: never stop the DJ
                log.warning("rekordbox data not available: %s", exc)
        library._tracks = {t.id: library._enrich(t) for t in found.values()}
        if changed:
            library._save()
        return library

    def _enrich(self, track: Track) -> Track:
        extra = self._rekordbox.get(track.path)
        if not extra:
            return track
        return replace(
            track,
            bpm=extra["bpm"],
            key=extra["key"],
            phrases=tuple((t, label) for t, label in extra["phrases"]),
        )

    def _save(self) -> None:
        with self._lock:
            data = {
                "version": INDEX_VERSION,
                "tracks": [asdict(track) for track in self._tracks.values()],
                "stamps": self._stamps,
                "rekordbox": self._rekordbox,
                "rekordbox_stamp": self._rekordbox_stamp,
            }
            target = _index_file()
            temporary = target.with_suffix(f".{os.getpid()}.tmp")
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
                temporary.replace(target)
            except OSError as exc:
                log.warning("could not save the library index: %s", exc)

    def __len__(self) -> int:
        with self._lock:
            return len(self._tracks)

    def get(self, track_id: str) -> Track | None:
        with self._lock:
            return self._tracks.get(track_id)

    def all(self) -> list[Track]:
        with self._lock:
            return list(self._tracks.values())

    def add(self, path: str | Path) -> Track:
        """Index one new or changed file. Raises ValueError if it cannot be used."""
        path = Path(path).absolute()
        track = read_track(path)
        if track is None:
            raise ValueError(f"{path.name} is not a playable song file")
        with self._lock:
            track = self._enrich(track)
            self._tracks[track.id] = track
            self._stamps[str(path)] = _stamp(path)
            self._save()
        return track

    def search(self, query: str, limit: int = 8) -> list[Track]:
        """Best matches for a title, an artist, or both, typos allowed."""
        return [track for _, track in self._ranked(query)[:limit]]

    def _ranked(self, query: str) -> list[tuple[float, Track]]:
        text = normalize(query)
        if not text:
            return []
        cutoff = 80.0 if len(text) <= 4 else 72.0
        scored = [(_song_score(text, track), track) for track in self.all()]
        kept = [pair for pair in scored if pair[0] >= cutoff]
        # On a tie, prefer real songs, then the plainest version of the title.
        kept.sort(key=lambda p: (-round(p[0], 1), not playable(p[1]), len(p[1].title)))
        return kept

    def by_artist(self, query: str) -> list[Track]:
        """Every song by (or featuring) an artist; the artist's own songs first."""
        text = normalize(query)
        text = re.sub(r"^by ", "", text)
        exact = self._artist_matches(text)
        return exact or self._artist_matches(re.sub(r"^by ", "", _strip_filler(text)))

    def _artist_matches(self, text: str) -> list[Track]:
        if not text:
            return []
        scored = [(_artist_score(text, track), track) for track in self.all()]
        best = max((score for score, _ in scored), default=0.0)
        if best < MIN_ARTIST:
            return []
        floor = max(MIN_ARTIST, best - 5.0)
        return [track for score, track in sorted(scored, key=lambda p: -p[0]) if score >= floor]

    def by_genre(self, query: str) -> list[Track]:
        """Songs for a genre and/or decade: 'rap', '80s', '2000s hip hop'."""
        tests = genre_tests(query)
        if tests:
            return [t for t in self.all() if all(test(t) for test in tests)]
        text = _strip_filler(normalize(query))
        if len(text) < 3:
            return []
        return [t for t in self.all() if f" {text} " in f" {normalize(t.genre)} "]

    def classify(self, query: str) -> tuple[str, list[Track]]:
        """Decide what a free-text request means: 'song', 'artist' or 'genre'.

        ('song', []) means nothing here matches, so try the online catalogue.
        """
        text = normalize(query)
        if not text:
            return "song", []
        genre = self.by_genre(query)
        ranked = self._ranked(query)
        title = max((_title_score(text, t) for _, t in ranked[:20]), default=0.0)
        if genre_tests(query) and title < 100:
            return "genre", genre
        plain = re.sub(r"^by ", "", _strip_filler(text)) or text
        artist = max(
            (max(_artist_score(q, t) for q in {text, plain}) for t in self.all()),
            default=0.0,
        )
        best = ranked[0][0] if ranked else 0.0
        if artist >= MIN_ARTIST and (artist >= title or artist >= 98) and artist >= best * 0.9:
            return "artist", self.by_artist(query)
        if ranked and best >= MIN_SONG:
            return "song", [t for score, t in ranked if score >= best - 12][:8]
        if genre:
            return "genre", genre
        return "song", []

    def artwork(self, track_id: str) -> tuple[bytes, str] | None:
        """Embedded cover image and its MIME type."""
        track = self.get(track_id)
        if track is None:
            return None
        try:
            covers = (MP4(track.path).tags or {}).get("covr")
        except Exception as exc:  # noqa: BLE001 - file moved or damaged since indexing
            log.debug("no artwork for %s: %s", track.path, exc)
            return None
        if not covers:
            return None
        png = covers[0].imageformat == MP4Cover.FORMAT_PNG
        return bytes(covers[0]), "image/png" if png else "image/jpeg"
