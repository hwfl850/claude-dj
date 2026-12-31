"""Playback on one or many macOS outputs at once.

Works like a Multi-Output Device in Audio MIDI Setup, with a volume and a delay
for every device. Everything goes through Core Audio with ctypes:

* ``list_outputs`` reads the live device list.
* ``OutputGroup`` turns device uids into one Core Audio device. Several devices
  become a private aggregate, which only this process can see and which macOS
  removes by itself if the process dies.
* ``Player`` pulls audio from a source on an ordinary thread and queues it in an
  AudioQueue. No Python runs on the realtime thread, so a busy interpreter does
  not cause dropouts until the queue (~0.6 s) runs dry.

The system default output and the user's own aggregate devices are only read.
"""

from __future__ import annotations

import ctypes as ct
import logging
import math
import plistlib
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Self

import numpy as np

from .config import SR

log = logging.getLogger(__name__)

BLOCK = 1024
QUEUE_BLOCKS = 26  # about 0.6 s, to ride out a busy or swapping computer
POOL_BLOCKS = QUEUE_BLOCKS + 3
MAX_DELAY_MS = 1000.0
MAX_GAIN_STEP = 0.5  # per block, so a full volume swing takes about 46 ms
WATCH_SECONDS = 0.5
AGGREGATE_PREFIX = "dj-skill-aggregate-"

Source = Callable[[int], np.ndarray]


class DeviceError(RuntimeError):
    """An output could not be used; the message is fit to show the user."""


# --------------------------------------------------------------------------
# Core Audio bindings


def _fourcc(code: str) -> int:
    return int.from_bytes(code.encode("ascii"), "big")


class _Address(ct.Structure):
    _fields_ = [
        ("selector", ct.c_uint32),
        ("scope", ct.c_uint32),
        ("element", ct.c_uint32),
    ]


class _StreamFormat(ct.Structure):
    _fields_ = [
        ("sample_rate", ct.c_double),
        ("format_id", ct.c_uint32),
        ("flags", ct.c_uint32),
        ("bytes_per_packet", ct.c_uint32),
        ("frames_per_packet", ct.c_uint32),
        ("bytes_per_frame", ct.c_uint32),
        ("channels", ct.c_uint32),
        ("bits", ct.c_uint32),
        ("reserved", ct.c_uint32),
    ]


class _QueueBuffer(ct.Structure):
    _fields_ = [
        ("capacity", ct.c_uint32),
        ("data", ct.c_void_p),
        ("size", ct.c_uint32),
    ]  # more fields follow; Core Audio allocates and owns the whole struct


class _ChannelAssignment(ct.Structure):
    _fields_ = [("device_uid", ct.c_void_p), ("channel", ct.c_uint32)]


_QueueCallback = ct.CFUNCTYPE(None, ct.c_void_p, ct.c_void_p, ct.c_void_p)


_FRAMEWORKS = "/System/Library/Frameworks"
_ca = ct.CDLL(f"{_FRAMEWORKS}/CoreAudio.framework/CoreAudio")
_cf = ct.CDLL(f"{_FRAMEWORKS}/CoreFoundation.framework/CoreFoundation")
_au = ct.CDLL(f"{_FRAMEWORKS}/AudioToolbox.framework/AudioToolbox")


def _declare(lib: ct.CDLL, name: str, restype: object, *argtypes: object) -> None:
    function = getattr(lib, name)
    function.restype = restype
    function.argtypes = list(argtypes)


_u32, _i32, _ptr = ct.c_uint32, ct.c_int32, ct.c_void_p
_addr, _pu32 = ct.POINTER(_Address), ct.POINTER(ct.c_uint32)
_declare(_ca, "AudioObjectGetPropertyDataSize", _i32, _u32, _addr, _u32, _ptr, _pu32)
_declare(_ca, "AudioObjectGetPropertyData", _i32, _u32, _addr, _u32, _ptr, _pu32, _ptr)
_declare(_ca, "AudioObjectSetPropertyData", _i32, _u32, _addr, _u32, _ptr, _u32, _ptr)
_declare(_ca, "AudioHardwareCreateAggregateDevice", _i32, _ptr, _pu32)
_declare(_ca, "AudioHardwareDestroyAggregateDevice", _i32, _u32)
_declare(_cf, "CFRelease", None, _ptr)
_declare(_cf, "CFStringGetLength", ct.c_long, _ptr)
_declare(_cf, "CFStringGetCString", ct.c_bool, _ptr, ct.c_char_p, ct.c_long, _u32)
_declare(_cf, "CFDataCreate", _ptr, _ptr, ct.c_char_p, ct.c_long)
_declare(_cf, "CFPropertyListCreateWithData", _ptr, _ptr, _ptr, ct.c_ulong, _ptr, _ptr)
_declare(_cf, "CFStringCreateWithCString", _ptr, _ptr, ct.c_char_p, _u32)
_declare(
    _au,
    "AudioQueueNewOutput",
    _i32,
    ct.POINTER(_StreamFormat),
    _QueueCallback,
    _ptr,
    _ptr,
    _ptr,
    _u32,
    ct.POINTER(_ptr),
)
_declare(_au, "AudioQueueSetProperty", _i32, _ptr, _u32, _ptr, _u32)
_declare(_au, "AudioQueueAllocateBuffer", _i32, _ptr, _u32, ct.POINTER(_ptr))
_declare(_au, "AudioQueueEnqueueBuffer", _i32, _ptr, _ptr, _u32, _ptr)
_declare(_au, "AudioQueueStart", _i32, _ptr, _ptr)
_declare(_au, "AudioQueueStop", _i32, _ptr, ct.c_ubyte)
_declare(_au, "AudioQueueDispose", _i32, _ptr, ct.c_ubyte)

_SYSTEM_OBJECT = 1
_GLOBAL = _fourcc("glob")
_OUTPUT = _fourcc("outp")
_UTF8 = 0x08000100


def _status_text(status: int) -> str:
    raw = (status & 0xFFFFFFFF).to_bytes(4, "big")
    if all(32 <= byte < 127 for byte in raw):
        return f"'{raw.decode('ascii')}'"
    return str(status)


def _check(status: int, action: str) -> None:
    if status:
        raise DeviceError(f"Could not {action} (Core Audio {_status_text(status)})")


def _get_raw(obj: int, selector: str, scope: int = _GLOBAL) -> bytes | None:
    address = _Address(_fourcc(selector), scope, 0)
    size = ct.c_uint32(0)
    if _ca.AudioObjectGetPropertyDataSize(obj, address, 0, None, size):
        return None
    if not size.value:
        return b""
    data = ct.create_string_buffer(size.value)
    if _ca.AudioObjectGetPropertyData(obj, address, 0, None, size, data):
        return None
    return data.raw[: size.value]


def _get_u32(obj: int, selector: str, scope: int = _GLOBAL) -> int | None:
    raw = _get_raw(obj, selector, scope)
    return int.from_bytes(raw[:4], "little") if raw and len(raw) >= 4 else None


def _get_string(obj: int, selector: str) -> str | None:
    raw = _get_raw(obj, selector)
    if not raw or len(raw) < 8:
        return None
    ref = int.from_bytes(raw[:8], "little")
    if not ref:
        return None
    try:
        capacity = _cf.CFStringGetLength(ref) * 4 + 1
        text = ct.create_string_buffer(capacity)
        if not _cf.CFStringGetCString(ref, text, capacity, _UTF8):
            return None
        return text.value.decode("utf-8", "replace")
    finally:
        _cf.CFRelease(ref)


def _nominal_rate(device_id: int) -> float:
    raw = _get_raw(device_id, "nsrt")
    return float(np.frombuffer(raw, "<f8", 1)[0]) if raw else 0.0


def _set_nominal_rate(device_id: int, rate: float) -> bool:
    address = _Address(_fourcc("nsrt"), _GLOBAL, 0)
    value = ct.c_double(rate)
    return not _ca.AudioObjectSetPropertyData(device_id, address, 0, None, 8, ct.byref(value))


def _output_channels(device_id: int) -> int:
    raw = _get_raw(device_id, "slay", _OUTPUT)
    if not raw or len(raw) < 4:
        return 0
    count = int.from_bytes(raw[:4], "little")
    # AudioBufferList: a count padded to 8 bytes, then 16-byte AudioBuffers.
    return sum(int.from_bytes(raw[8 + 16 * i : 12 + 16 * i], "little") for i in range(count))


def _device_latency(device_id: int) -> float:
    parts = (("ltnc", _OUTPUT), ("saft", _OUTPUT), ("fsiz", _GLOBAL))
    frames = sum(_get_u32(device_id, name, scope) or 0 for name, scope in parts)
    return frames / (_nominal_rate(device_id) or SR)


def _device_ids() -> list[int]:
    raw = _get_raw(_SYSTEM_OBJECT, "dev#") or b""
    return [int(x) for x in np.frombuffer(raw, "<u4")]


# --------------------------------------------------------------------------
# Listing devices

_TRANSPORTS = {
    "bltn": "built-in",
    "blue": "bluetooth",
    "blea": "bluetooth",
    "usb ": "usb",
    "airp": "airplay",
    "hdmi": "hdmi",
    "dprt": "hdmi",
    "virt": "virtual",
}
# Lower is a steadier clock to lead the group.
_CLOCK_RANK = {
    "built-in": 0,
    "usb": 1,
    "hdmi": 2,
    "other": 3,
    "virtual": 4,
    "airplay": 5,
    "bluetooth": 6,
}


@dataclass(frozen=True)
class OutputDevice:
    uid: str
    name: str
    transport: str
    channels: int
    sample_rate: float
    device_id: int
    is_default: bool = False


@dataclass(frozen=True)
class OutputChoice:
    uid: str
    volume: float = 1.0
    delay_ms: float = 0.0


def default_output_uid() -> str | None:
    """Uid of the system default output (read only)."""
    device_id = _get_u32(_SYSTEM_OBJECT, "dOut")
    return _get_string(device_id, "uid ") if device_id else None


def list_outputs() -> list[OutputDevice]:
    """Every output that can play now, default first, straight from Core Audio."""
    default_id = _get_u32(_SYSTEM_OBJECT, "dOut")
    found: list[OutputDevice] = []
    for device_id in _device_ids():
        channels = _output_channels(device_id)
        uid = _get_string(device_id, "uid ") if channels else None
        if not uid or uid.startswith(AGGREGATE_PREFIX):
            continue
        if _get_u32(device_id, "hidn"):
            continue
        code = (_get_u32(device_id, "tran") or 0).to_bytes(4, "big")
        found.append(
            OutputDevice(
                uid=uid,
                name=_get_string(device_id, "lnam") or uid,
                transport=_TRANSPORTS.get(code.decode("latin-1"), "other"),
                channels=channels,
                sample_rate=_nominal_rate(device_id),
                device_id=device_id,
                is_default=device_id == default_id,
            )
        )
    return sorted(found, key=lambda d: (not d.is_default, d.name.casefold()))


def pick_clock(devices: Sequence[OutputDevice]) -> OutputDevice:
    """The device whose clock should lead: wired before wireless."""
    return min(devices, key=lambda d: _CLOCK_RANK.get(d.transport, 3))


def aggregate_description(devices: Sequence[OutputDevice], clock_uid: str, uid: str) -> dict[str, object]:
    """The dictionary given to AudioHardwareCreateAggregateDevice."""
    return {
        "uid": uid,
        "name": "DJ outputs",
        "private": 1,
        "stacked": 0,
        "master": clock_uid,
        "subdevices": [{"uid": d.uid, "drift": 0 if d.uid == clock_uid else 1} for d in devices],
    }


# --------------------------------------------------------------------------
# One Core Audio device for a set of outputs


@dataclass(frozen=True)
class GroupMember:
    device: OutputDevice
    first_channel: int  # position inside the opened Core Audio device


class OutputGroup:
    """Opens one or more outputs as a single Core Audio device.

    One uid is used directly. Several make a private, unstacked aggregate, so
    each output keeps its own channels, and ``close`` destroys it.
    """

    def __init__(self, uids: Sequence[str]) -> None:
        self.uids = tuple(dict.fromkeys(uids))
        if not self.uids:
            raise DeviceError("Pick at least one output")
        self.device_id = 0
        self.members: tuple[GroupMember, ...] = ()
        self.channels = 0
        self._aggregate_id = 0
        self._rates: tuple[tuple[int, float], ...] = ()

    @property
    def is_aggregate(self) -> bool:
        return bool(self._aggregate_id)

    @property
    def sample_rate(self) -> float:
        return _nominal_rate(self.device_id) if self.device_id else 0.0

    def open(self) -> Self:
        live = {device.uid: device for device in list_outputs()}
        missing = [uid for uid in self.uids if uid not in live]
        if missing:
            raise DeviceError(f"Output is not connected: {', '.join(missing)}")
        devices = [live[uid] for uid in self.uids]
        if len(devices) == 1:
            self.device_id = devices[0].device_id
        else:
            self._create_aggregate(devices)
        first = 0
        members = []
        for device in devices:
            members.append(GroupMember(device, first))
            first += device.channels
        self.members, self.channels = tuple(members), first
        return self

    def _create_aggregate(self, devices: list[OutputDevice]) -> None:
        self._rates = tuple((d.device_id, d.sample_rate) for d in devices)
        description = aggregate_description(
            devices, pick_clock(devices).uid, AGGREGATE_PREFIX + uuid.uuid4().hex
        )
        payload = plistlib.dumps(description)
        data = _cf.CFDataCreate(None, payload, len(payload))
        plist = _cf.CFPropertyListCreateWithData(None, data, 0, None, None)
        new_id = ct.c_uint32(0)
        try:
            _check(
                _ca.AudioHardwareCreateAggregateDevice(plist, new_id),
                "join these outputs together",
            )
        finally:
            _cf.CFRelease(plist)
            _cf.CFRelease(data)
        self._aggregate_id = self.device_id = new_id.value
        # Core Audio assembles the sub-devices in the background.
        expected = sum(d.channels for d in devices)
        deadline = time.monotonic() + 2.0
        while _output_channels(self.device_id) != expected or not self.sample_rate:
            if time.monotonic() > deadline:
                self.close()
                names = " + ".join(d.name for d in devices)
                raise DeviceError(f"macOS could not join these outputs: {names}")
            time.sleep(0.01)

    def alive(self) -> bool:
        """False once any member has been unplugged or switched off."""
        if not self.device_id or not _get_u32(self.device_id, "livn"):
            return False
        return all(
            _get_u32(m.device.device_id, "livn") and _output_channels(m.device.device_id) == m.device.channels
            for m in self.members
        )

    def latency(self) -> float:
        """Seconds until a sample is heard, as the slowest member reports it."""
        ids = {self.device_id, *(m.device.device_id for m in self.members)}
        return max(_device_latency(device_id) for device_id in ids)

    def close(self) -> None:
        if self._aggregate_id:
            status = _ca.AudioHardwareDestroyAggregateDevice(self._aggregate_id)
            if status:
                log.warning("aggregate not destroyed: %s", _status_text(status))
            # Joining may have moved a member to the group's sample rate.
            for device_id, rate in self._rates:
                if rate and _nominal_rate(device_id) not in (0.0, rate):
                    _set_nominal_rate(device_id, rate)
        self._aggregate_id = self.device_id = 0

    def __enter__(self) -> Self:
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()


# --------------------------------------------------------------------------
# Queueing audio to a Core Audio device


class _Queue:
    """An AudioQueue fed with float32 blocks at SR; macOS converts the rate."""

    def __init__(self, group: OutputGroup) -> None:
        lanes: list[slice] = []
        channels: list[int] = []  # device channel (from 1) of each queue channel
        for member in group.members:
            width = min(2, member.device.channels)
            lanes.append(slice(len(channels), len(channels) + width))
            channels += [member.first_channel + i + 1 for i in range(width)]
        self.lanes = tuple(lanes)
        self.running = False
        self._ref = ct.c_void_p()
        self._free: deque[int] = deque()
        self._views: dict[int, np.ndarray] = {}
        self._callback = _QueueCallback(self._on_done)  # must outlive the queue
        try:
            self._build(_get_string(group.device_id, "uid ") or "", channels)
        except Exception:
            self.close()
            raise

    def _on_done(self, _user: int, _queue: int, buffer: int) -> None:
        self._free.append(buffer)

    def _build(self, uid: str, channels: list[int]) -> None:
        width = len(channels)
        frame = 4 * width
        fmt = _StreamFormat(SR, _fourcc("lpcm"), 1 | 8, frame, 1, frame, width, 32, 0)  # flags: float, packed
        _check(
            _au.AudioQueueNewOutput(fmt, self._callback, None, None, None, 0, self._ref),
            "start audio",
        )
        name = _cf.CFStringCreateWithCString(None, uid.encode(), _UTF8)
        try:
            pointer = ct.c_void_p(name)
            self._set("aqcd", pointer)
            assignments = (_ChannelAssignment * width)(
                *[_ChannelAssignment(name, channel) for channel in channels]
            )
            self._set("aqca", assignments)
        finally:
            _cf.CFRelease(name)
        for _ in range(POOL_BLOCKS):
            address = ct.c_void_p()
            _check(
                _au.AudioQueueAllocateBuffer(self._ref, frame * BLOCK, address),
                "set up this output",
            )
            buffer = _QueueBuffer.from_address(address.value)
            buffer.size = frame * BLOCK
            raw = (ct.c_float * (BLOCK * width)).from_address(buffer.data)
            view = np.frombuffer(raw, dtype=np.float32).reshape(BLOCK, width)
            self._views[address.value] = view.T
            self._free.append(address.value)

    def _set(self, prop: str, value: object) -> None:
        _check(
            _au.AudioQueueSetProperty(self._ref, _fourcc(prop), ct.byref(value), ct.sizeof(value)),
            "open this output",
        )

    def start(self) -> None:
        _check(_au.AudioQueueStart(self._ref, None), "start this output")
        self.running = True

    def pending(self) -> int:
        """Blocks queued and not yet taken by Core Audio."""
        return POOL_BLOCKS - len(self._free)

    def push(self, fill: Callable[[np.ndarray], None]) -> None:
        """Queue one block; ``fill`` writes it into a (channels, BLOCK) array."""
        address = self._free.popleft()
        try:
            fill(self._views[address])
            _check(
                _au.AudioQueueEnqueueBuffer(self._ref, address, 0, None),
                "play on this output",
            )
        except Exception:
            self._free.append(address)
            raise

    def drain(self, timeout: float = 1.0) -> None:
        deadline = time.monotonic() + timeout
        while self.running and self.pending() and time.monotonic() < deadline:
            time.sleep(0.003)

    def close(self) -> None:
        self._views.clear()
        self.running = False
        if self._ref:
            _au.AudioQueueStop(self._ref, 1)
            _au.AudioQueueDispose(self._ref, 1)
            self._ref = ct.c_void_p()


# --------------------------------------------------------------------------
# Mixing one stereo source to every output


@dataclass
class _Lane:
    volume: float
    delay: int  # frames
    gain: float = 0.0
    tap: int = field(default=-1)
    tick: np.ndarray | None = None
    tick_at: int = 0


def _delay_frames(delay_ms: float) -> int:
    return round(min(max(delay_ms, 0.0), MAX_DELAY_MS) * SR / 1000)


def _clean(choice: OutputChoice) -> OutputChoice:
    volume = choice.volume if math.isfinite(choice.volume) else 0.0
    delay = choice.delay_ms if math.isfinite(choice.delay_ms) else 0.0
    return replace(
        choice,
        volume=min(max(volume, 0.0), 1.0),
        delay_ms=min(max(delay, 0.0), MAX_DELAY_MS),
    )


def make_tick(level: float) -> np.ndarray:
    """Two short, soft pips."""
    t = np.arange(int(SR * 0.07)) / SR
    pip = np.sin(2 * np.pi * 1320 * t) * np.sin(np.pi * t / t[-1]) ** 2
    gap = np.zeros(int(SR * 0.09))
    return (np.concatenate([pip, gap, pip]) * level).astype(np.float32)


class Mixer:
    """Shared history plus a delay tap, volume ramp and tick for each output."""

    def __init__(self) -> None:
        self._size = _delay_frames(MAX_DELAY_MS) + 2 * BLOCK
        self._history = np.zeros((self._size, 2), dtype=np.float32)
        self._position = 0
        self._ramp = np.linspace(0.0, 1.0, BLOCK, endpoint=False, dtype=np.float32)
        self._offsets = np.arange(BLOCK)
        self.master = 1.0
        self.lanes: dict[str, _Lane] = {}

    def configure(self, choices: Sequence[OutputChoice], fresh: bool) -> None:
        """Apply choices. ``fresh`` lanes fade in from silence."""
        lanes: dict[str, _Lane] = {}
        for choice in choices:
            old = None if fresh else self.lanes.get(choice.uid)
            delay = _delay_frames(choice.delay_ms)
            lane = old or _Lane(choice.volume, delay)
            lane.volume, lane.delay = choice.volume, delay
            lanes[choice.uid] = lane
        self.lanes = lanes

    def feed(self, block: np.ndarray | None) -> None:
        index = (self._position + self._offsets) % self._size
        self._history[index] = 0.0 if block is None else block
        self._position = (self._position + BLOCK) % self._size

    def _tap(self, delay: int) -> np.ndarray:
        start = self._position - BLOCK - delay
        return self._history[(start + self._offsets) % self._size]

    def render(self, uid: str, out: np.ndarray, silent: bool = False) -> None:
        """Write the newest block for one output into ``out`` (channels, BLOCK)."""
        lane = self.lanes[uid]
        block = self._tap(lane.delay)
        if lane.tap not in (-1, lane.delay):
            block = block * self._ramp[:, None] + self._tap(lane.tap) * (1.0 - self._ramp[:, None])
        lane.tap = lane.delay
        target = 0.0 if silent else lane.volume * self.master
        limit = 1.0 if silent else MAX_GAIN_STEP
        gain = lane.gain + min(max(target - lane.gain, -limit), limit)
        ramp = lane.gain + (gain - lane.gain) * self._ramp
        lane.gain = gain
        if out.shape[0] == 1:
            np.multiply(block.mean(axis=1), ramp, out=out[0])
        else:
            np.multiply(block.T, ramp, out=out)
        if lane.tick is not None:
            part = lane.tick[lane.tick_at : lane.tick_at + BLOCK]
            out[:, : len(part)] += part
            lane.tick_at += BLOCK
            if lane.tick_at >= len(lane.tick):
                lane.tick = None
        np.clip(out, -1.0, 1.0, out=out)


@dataclass
class _Session:
    group: OutputGroup
    queue: _Queue
    choices: tuple[OutputChoice, ...]
    rate: float
    device_latency: float
    absent: tuple[str, ...] = ()  # wanted, but not connected when this opened

    @property
    def uids(self) -> tuple[str, ...]:
        return tuple(c.uid for c in self.choices)

    def close(self) -> None:
        self.queue.close()
        self.group.close()


class Player:
    """Plays ``source(n) -> float32 (n, 2)`` at 44100 Hz on the chosen outputs.

    ``start``, ``stop``, ``set_outputs`` and ``test_tick`` can block for up to
    about a second; from asyncio, call them with ``asyncio.to_thread``. Until
    ``set_outputs`` is called the player follows the system default output.
    """

    def __init__(self, source: Source) -> None:
        self._source = source
        self._mixer = Mixer()
        self._control = threading.RLock()  # one start/stop/swap at a time
        self._state = threading.RLock()  # mixer lanes, choices, pending swap
        self._wanted: tuple[OutputChoice, ...] = ()
        self._session: _Session | None = None
        self._pending: _Session | None = None
        self._swapped = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._source_failed = False
        self.error: str | None = None
        self.dropouts = 0

    # -- information

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def active(self) -> tuple[OutputChoice, ...]:
        """What is really in use, which differs from the request on a fallback."""
        session = self._session
        return session.choices if session else self._wanted

    @property
    def active_names(self) -> tuple[str, ...]:
        session = self._session
        return tuple(m.device.name for m in session.group.members) if session else ()

    @property
    def latency(self) -> float:
        """Seconds from ``source`` being called to that audio being heard."""
        session = self._session
        queued = QUEUE_BLOCKS * BLOCK / SR
        return queued + (session.device_latency if session else 0.0)

    # -- control

    def start(self) -> None:
        with self._control:
            if self.running:
                return
            session = self._open(self._wanted)
            with self._state:
                self._session = session
                self._mixer.configure(session.choices, fresh=True)
            self._stop.clear()
            self._thread = threading.Thread(target=self._pump, name="dj-output", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        """Fade out, then release every device."""
        with self._control:
            thread, self._thread = self._thread, None
            if thread is None:
                return
            self._stop.set()
            thread.join(timeout=5.0)

    close = stop

    def set_master(self, volume: float) -> None:
        self._mixer.master = _clean(OutputChoice("", volume)).volume

    def set_outputs(self, outputs: Sequence[OutputChoice]) -> None:
        """Play on exactly these outputs. Problems end up in ``error``."""
        choices = tuple({c.uid: _clean(c) for c in outputs}.values())
        if not choices:
            raise DeviceError("Pick at least one output")
        with self._control:
            with self._state:
                session = self._session
                if session and self._adjust(session, choices):
                    return
                self._wanted = choices
            if not self.running:
                self.error = None
                return
            try:
                new = self._open(choices)
            except DeviceError as exc:
                self.error = str(exc)
                return
            self._swapped.clear()
            with self._state:
                self._pending = new
            if not self._swapped.wait(3.0):
                with self._state:
                    unused, self._pending = self._pending, None
                if unused:
                    unused.close()

    def _adjust(self, session: _Session, choices: tuple[OutputChoice, ...]) -> bool:
        """Change volumes and delays without reopening, if the outputs allow it."""
        by_uid = {c.uid: c for c in choices}
        if set(session.uids) == by_uid.keys():
            session.absent = ()
            self.error = None
        elif not session.absent or {c.uid for c in self._wanted} != by_uid.keys():
            return False
        self._wanted = choices
        quietest = min(c.volume for c in choices)
        session.choices = tuple(by_uid.get(uid, OutputChoice(uid, quietest)) for uid in session.uids)
        self._mixer.configure(session.choices, fresh=False)
        return True

    def test_tick(self, uid: str, level: float = 0.2) -> None:
        """Play two short pips on one output only, whether or not it is in use."""
        tick = make_tick(min(max(level, 0.0), 1.0))
        with self._control:
            with self._state:
                lane = self._mixer.lanes.get(uid) if self.running else None
                if lane is not None:
                    lane.tick, lane.tick_at = tick, 0
                    return
            mixer = Mixer()
            session = self._open_exact((OutputChoice(uid),))
            try:
                mixer.configure(session.choices, fresh=True)
                mixer.lanes[uid].tick = tick
                blocks = math.ceil(len(tick) / BLOCK) + 1
                for i in range(blocks):
                    session.queue.push(lambda out: mixer.render(uid, out))
                    primed = i in (QUEUE_BLOCKS - 1, blocks - 1)
                    if primed and not session.queue.running:
                        session.queue.start()
                    while session.queue.pending() >= QUEUE_BLOCKS:
                        time.sleep(0.003)
                session.queue.drain()
                time.sleep(min(session.device_latency, 0.5))
            finally:
                session.close()

    # -- opening devices

    def _open_exact(self, choices: Sequence[OutputChoice]) -> _Session:
        group = OutputGroup([c.uid for c in choices])
        try:
            group.open()
            queue = _Queue(group)
        except Exception:
            group.close()
            raise
        return _Session(group, queue, tuple(choices), group.sample_rate, group.latency())

    def _open(self, wanted: Sequence[OutputChoice]) -> _Session:
        """Open what was asked for, or as much as works, or the default."""
        problems: list[str] = []
        live = {d.uid for d in list_outputs()}
        present = tuple(c for c in wanted if c.uid in live)
        absent = tuple(c.uid for c in wanted if c.uid not in live)
        if len(present) < len(wanted):
            problems.append("An output you picked is not connected")
        if present:
            try:
                session = self._open_exact(present)
                session.absent = absent
                self.error = problems[0] + "; using the others" if problems else None
                return session
            except DeviceError as exc:
                problems.append(str(exc))
        uid = default_output_uid()
        if not uid:
            raise DeviceError("This Mac has no audio output right now")
        volume = min((c.volume for c in wanted), default=1.0)
        session = self._open_exact((OutputChoice(uid, volume),))
        session.absent = absent
        name = session.group.members[0].device.name
        self.error = f"{problems[0]}; playing on {name} instead" if problems else None
        return session

    # -- the pump thread

    def _pull(self) -> np.ndarray | None:
        try:
            block = np.asarray(self._source(BLOCK), dtype=np.float32)
            if block.shape != (BLOCK, 2):
                raise ValueError(f"source returned shape {block.shape}")
        except Exception:
            if not self._source_failed:
                log.exception("audio source failed; playing silence")
            self._source_failed = True
            return None
        self._source_failed = False
        return np.nan_to_num(block, copy=False) if not np.isfinite(block).all() else block

    def _write(self, session: _Session, silent: bool = False) -> None:
        self._mixer.feed(self._pull())

        def fill(out: np.ndarray) -> None:
            for uid, lane in zip(session.uids, session.queue.lanes):
                self._mixer.render(uid, out[lane], silent=silent)

        with self._state:
            session.queue.push(fill)

    def _begin(self, session: _Session) -> None:
        for _ in range(QUEUE_BLOCKS):
            self._write(session)
        session.queue.start()

    def _finish(self, session: _Session) -> None:
        try:
            self._write(session, silent=True)
            session.queue.drain()
            # The device itself still holds the end of the fade.
            time.sleep(min(session.device_latency, 0.1))
        except DeviceError:
            log.debug("fade-out skipped", exc_info=True)
        session.close()

    def _adopt(self, session: _Session) -> None:
        with self._state:
            self._session = session
            self._mixer.configure(session.choices, fresh=True)
        self._begin(session)

    def _swap(self) -> None:
        with self._state:
            new, self._pending = self._pending, None
        if new is None:
            return
        old = self._session
        if old:
            self._finish(old)
        try:
            self._adopt(new)
        except DeviceError as exc:
            new.close()
            self._session = None
            self.error = str(exc)
        self._swapped.set()

    def _needs_reopen(self, session: _Session) -> bool:
        if not session.group.alive():
            return True
        if session.group.sample_rate != session.rate:
            return True
        if session.absent and {d.uid for d in list_outputs()} & {*session.absent}:
            return True  # an output that dropped out has come back
        return not self._wanted and default_output_uid() not in (None, *session.uids)

    def _reopen(self) -> bool:
        """Recover after an unplug, or follow a new system default."""
        old, self._session = self._session, None
        if old:
            old.close()
        session = None
        try:
            session = self._open(self._wanted)
            self._adopt(session)
            return True
        except DeviceError as exc:
            if session:
                session.close()
            self._session = None
            self.error = str(exc)
            return False

    def _pump(self) -> None:
        try:
            if self._session:
                self._begin(self._session)
        except DeviceError as exc:
            log.warning("output failed to start: %s", exc)
            self._reopen()
        watch_at = time.monotonic() + WATCH_SECONDS
        progress_at = time.monotonic()
        warn_at = 0.0
        while not self._stop.is_set():
            try:
                if self._pending is not None:
                    self._swap()
                    progress_at = time.monotonic()
                now = time.monotonic()
                session = self._session
                if session is None:
                    if not self._reopen():
                        self._stop.wait(WATCH_SECONDS)
                    progress_at = time.monotonic()
                    continue
                pending = session.queue.pending()
                if pending == 0:
                    self.dropouts += 1
                    if now >= warn_at:
                        log.warning("sound ran out (%d so far)", self.dropouts)
                        warn_at = now + 5
                if pending < QUEUE_BLOCKS:
                    progress_at = now
                    self._write(session)
                    continue
                if now >= watch_at or now - progress_at > 1.0:
                    watch_at = now + WATCH_SECONDS
                    if now - progress_at > 1.0 or self._needs_reopen(session):
                        self._reopen()
                        progress_at = time.monotonic()
                        continue
                time.sleep(0.004)
            except DeviceError as exc:
                log.warning("output failed: %s", exc)
                self._reopen()
        session, self._session = self._session, None
        if session:
            self._finish(session)
        with self._state:
            unused, self._pending = self._pending, None
        if unused:
            unused.close()
