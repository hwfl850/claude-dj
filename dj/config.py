"""Paths and constants shared by every module."""

from __future__ import annotations

import os
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = SKILL_DIR / "web"
DATA_DIR = Path(os.environ.get("DJ_HOME", Path.home() / ".dj"))
CACHE_DIR = DATA_DIR / "cache"
MIX_DIR = DATA_DIR / "mixes"
LISTEN_DIR = DATA_DIR / "listen"
MUSIC_DIR = Path(os.environ.get("DJ_MUSIC", Path.home() / "Downloads" / "rekordbox music"))
DOWNLOAD_DIR = Path(os.environ.get("DJ_DOWNLOADS", Path.home() / "Music" / "DJ Downloads"))
REKORDBOX_DIR = Path.home() / "Library" / "Pioneer" / "rekordbox"

HOST = "127.0.0.1"
PORT = int(os.environ.get("DJ_PORT", "8808"))

SR = 44100
STEMS = ("drums", "bass", "other", "vocals")
