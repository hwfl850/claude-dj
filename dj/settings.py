"""Choices that survive a restart: how to DJ, and which speakers to use."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

from .config import DATA_DIR

log = logging.getLogger("dj.settings")
FILE = DATA_DIR / "settings.json"
CHOICES = {
    "mode": ("auto", "agent"),
    "energy": ("chill", "build", "peak", "any"),
    "style": ("creative", "smooth", "back_to_back"),
    "length": ("short", "medium", "full"),
}

HEARD_HOURS = 8
CACHE_GB = 1.0  # room for separated songs; they can be made again at any time
SWITCHES = ("auto_download", "bleep")


@dataclass(frozen=True)
class Settings:
    mode: str = "auto"
    energy: str = "any"
    style: str = "creative"
    length: str = "medium"
    auto_download: bool = True
    bleep: bool = False

    def changed(self, new: dict[str, Any]) -> Settings:
        """A copy with `new` applied. Raises ValueError on anything unknown."""
        for k, v in new.items():
            if k in CHOICES:
                if v not in CHOICES[k]:
                    raise ValueError(f"{k} must be one of {', '.join(CHOICES[k])}")
            elif k not in SWITCHES:
                raise ValueError(f"unknown setting {k}")
            elif not isinstance(v, bool):
                raise ValueError(f"{k} must be on or off")
        return replace(self, **new)


def read(file: Path) -> dict[str, Any]:
    try:
        data = json.loads(file.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load(file: Path) -> Settings:
    out = Settings()
    known = {f.name for f in fields(Settings)}
    for k, v in read(file).get("dj", {}).items():
        try:
            out = out.changed({k: v}) if k in known else out
        except ValueError:
            log.warning("ignoring saved %s=%r", k, v)
    return out


def cache_bytes(file: Path) -> float:
    """How much separated sound to keep: "cache_gb" in the settings file."""
    gb = read(file).get("cache_gb")
    return (gb if isinstance(gb, (int, float)) and gb > 0 else CACHE_GB) * 1024**3


def heard(file: Path) -> list[str]:
    """Songs of the last few hours, oldest first, so that a restart does not repeat them."""
    since = time.time() - HEARD_HOURS * 3600
    return [i for i, at in read(file).get("heard", []) if at > since]


def save(
    file: Path, dj: Settings | None = None, outputs: dict[str, Any] | None = None, heard: str | None = None
) -> None:
    data = read(file)
    if dj is not None:
        data["dj"] = asdict(dj)
    if outputs is not None:
        data["outputs"] = outputs
    if heard is not None:
        now = time.time()
        old = [h for h in data.get("heard", []) if h[0] != heard and h[1] > now - HEARD_HOURS * 3600]
        data["heard"] = [*old, [heard, now]]
    try:
        file.parent.mkdir(parents=True, exist_ok=True)
        tmp = file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(file)
    except OSError as e:
        log.warning("could not save settings: %s", e)
