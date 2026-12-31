"""Tests for dj.devices. Hardware tests play at an inaudible 0.002 or less."""

from __future__ import annotations

import time

import numpy as np
import pytest

from dj import devices
from dj.config import SR
from dj.devices import (
    BLOCK,
    DeviceError,
    Mixer,
    OutputChoice,
    OutputDevice,
    OutputGroup,
    Player,
)

pytestmark = pytest.mark.filterwarnings("ignore::pytest.PytestUnknownMarkWarning")

SPEAKERS = OutputDevice("spk", "Speakers", "built-in", 2, 44100.0, 1, True)
BLUETOOTH = OutputDevice("bt", "Boombox", "bluetooth", 2, 48000.0, 2)
USB = OutputDevice("usb", "Interface", "usb", 4, 48000.0, 3)


@pytest.mark.unit
def test_clock_and_aggregate_description() -> None:
    assert devices.pick_clock([BLUETOOTH, USB, SPEAKERS]) is SPEAKERS
    made = devices.aggregate_description([BLUETOOTH, SPEAKERS], "spk", "id")
    assert (made["private"], made["stacked"], made["master"]) == (1, 0, "spk")
    assert made["subdevices"] == [{"uid": "bt", "drift": 1}, {"uid": "spk", "drift": 0}]


def run_mixer(mixer: Mixer, uid: str, audio: np.ndarray, channels: int = 2) -> np.ndarray:
    parts = []
    for start in range(0, len(audio), BLOCK):
        mixer.feed(audio[start : start + BLOCK])
        out = np.zeros((channels, BLOCK), dtype=np.float32)
        mixer.render(uid, out)
        parts.append(out)
    return np.concatenate(parts, axis=1)


@pytest.mark.unit
def test_delay_is_exact_to_the_sample() -> None:
    audio = np.zeros((BLOCK * 50, 2), dtype=np.float32)
    audio[BLOCK * 4 + 10] = (0.5, 0.25)
    for delay_ms in (0.0, 100.0, 1000.0):
        mixer = Mixer()
        mixer.configure([OutputChoice("a", 1.0, delay_ms)], fresh=True)
        out = run_mixer(mixer, "a", audio)
        hit = int(np.argmax(np.abs(out[0])))
        assert hit == BLOCK * 4 + 10 + round(delay_ms * SR / 1000)
        assert out[:, hit] == pytest.approx([0.5, 0.25])


@pytest.mark.unit
def test_mono_gets_the_average_and_volume_is_smooth() -> None:
    audio = np.tile(np.array([0.8, 0.4], dtype=np.float32), (BLOCK * 8, 1))
    mixer = Mixer()
    mixer.configure([OutputChoice("a", 0.5)], fresh=True)
    out = run_mixer(mixer, "a", audio, channels=1)
    assert out[0, 0] == 0.0
    assert out[0, -1] == pytest.approx(0.3)
    mixer.configure([OutputChoice("a", 1.0, 100.0)], fresh=False)
    mixer.master = 0.5
    louder = run_mixer(mixer, "a", audio, channels=1)
    assert np.abs(np.diff(np.concatenate([out[0], louder[0]]))).max() < 0.002


@pytest.mark.unit
def test_tick_ends_and_output_never_clips_over() -> None:
    mixer = Mixer()
    mixer.configure([OutputChoice("a")], fresh=True)
    mixer.lanes["a"].tick = devices.make_tick(1.0)
    out = run_mixer(mixer, "a", np.ones((BLOCK * 16, 2), dtype=np.float32))
    assert np.abs(out).max() <= 1.0
    assert mixer.lanes["a"].tick is None


@pytest.mark.unit
def test_choices_are_clamped() -> None:
    assert devices._clean(OutputChoice("a", 3.0, 5000.0)) == OutputChoice("a", 1, 1000)
    assert devices._clean(OutputChoice("a", float("nan"), -5)) == OutputChoice("a", 0, 0)


# -- the player on pretend devices ------------------------------------------


class FakeQueue:
    """Plays in real time to nowhere."""

    def __init__(self, group: OutputGroup) -> None:
        self.lanes = tuple(slice(m.first_channel, m.first_channel + 2) for m in group.members)
        self.width = group.channels
        self.running = False
        self.pushed = 0
        self.started = 0.0
        self.last = np.zeros((self.width, BLOCK), dtype=np.float32)

    def start(self) -> None:
        self.running, self.started = True, time.monotonic()

    def pending(self) -> int:
        played = int((time.monotonic() - self.started) * SR / BLOCK)
        return max(self.pushed - (played if self.running else 0), 0)

    def push(self, fill: object) -> None:
        self.pushed += 1
        fill(self.last)  # type: ignore[operator]

    def drain(self, timeout: float = 0.6) -> None:
        return None

    def close(self) -> None:
        self.running = False


class FakeWorld:
    """Which pretend devices are plugged in, and how often one was opened."""

    def __init__(self) -> None:
        self.live = [SPEAKERS, BLUETOOTH, USB]
        self.opened: list[tuple[str, ...]] = []


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> FakeWorld:
    fake = FakeWorld()

    def open_group(self: OutputGroup) -> OutputGroup:
        by_uid = {d.uid: d for d in fake.live}
        self.members = tuple(devices.GroupMember(by_uid[uid], 4 * i) for i, uid in enumerate(self.uids))
        self.channels, self.device_id = 4 * len(self.uids), 99
        fake.opened.append(self.uids)
        return self

    def alive(self: OutputGroup) -> bool:
        return set(self.uids) <= {d.uid for d in fake.live}

    monkeypatch.setattr(OutputGroup, "open", open_group)
    monkeypatch.setattr(OutputGroup, "alive", alive)
    monkeypatch.setattr(OutputGroup, "latency", lambda self: 0.01)
    monkeypatch.setattr(OutputGroup, "sample_rate", property(lambda self: 44100.0))
    monkeypatch.setattr(OutputGroup, "close", lambda self: None)
    monkeypatch.setattr(devices, "_Queue", FakeQueue)
    monkeypatch.setattr(devices, "list_outputs", lambda: list(fake.live))
    monkeypatch.setattr(devices, "default_output_uid", lambda: "spk")
    monkeypatch.setattr(devices, "WATCH_SECONDS", 0.05)
    return fake


def quiet(frames: int) -> np.ndarray:
    return np.full((frames, 2), 0.001, dtype=np.float32)


def wait_for(player: Player, uids: tuple[str, ...]) -> None:
    deadline = time.monotonic() + 3.0
    while player._session is None or player._session.uids != uids:
        assert time.monotonic() < deadline, player.active
        time.sleep(0.01)


@pytest.mark.unit
def test_unplug_carries_on_and_replug_returns(world: FakeWorld) -> None:
    player = Player(quiet)
    player.set_outputs([OutputChoice("spk"), OutputChoice("bt", 0.5, 120)])
    player.start()
    try:
        wait_for(player, ("spk", "bt"))
        world.live = [SPEAKERS, USB]
        wait_for(player, ("spk",))
        assert player.error and "not connected" in player.error

        opened = len(world.opened)
        player.set_outputs([OutputChoice("spk", 0.3), OutputChoice("bt", 0.5, 120)])
        assert len(world.opened) == opened  # moving a slider must not cut the sound
        assert player.active == (OutputChoice("spk", 0.3),)

        world.live = [SPEAKERS, BLUETOOTH]
        wait_for(player, ("spk", "bt"))
        assert player.error is None
    finally:
        player.stop()
    assert not player.running


@pytest.mark.unit
def test_all_outputs_gone_falls_back_to_the_default(world: FakeWorld) -> None:
    player = Player(quiet)
    player.set_outputs([OutputChoice("bt", 0.4)])
    player.start()
    try:
        wait_for(player, ("bt",))
        world.live = [SPEAKERS]
        wait_for(player, ("spk",))
        assert player.error and "Speakers instead" in player.error
        assert player.active == (OutputChoice("spk", 0.4),)
        player.set_outputs([OutputChoice("spk")])
        assert player.error is None
    finally:
        player.stop()


@pytest.mark.unit
def test_a_broken_source_plays_silence(world: FakeWorld) -> None:
    def broken(_frames: int) -> np.ndarray:
        raise RuntimeError("boom")

    player = Player(broken)
    player.start()
    time.sleep(0.1)
    assert player.running
    player.stop()


@pytest.mark.unit
def test_empty_choice_is_refused() -> None:
    with pytest.raises(DeviceError):
        Player(quiet).set_outputs([])
    with pytest.raises(DeviceError):
        OutputGroup([])


# -- real hardware ----------------------------------------------------------


@pytest.mark.integration
def test_two_real_outputs_at_once() -> None:
    wired = [d for d in devices.list_outputs() if d.transport in ("built-in", "virtual")]
    if len(wired) < 2:
        pytest.skip("needs two wired or virtual outputs")
    first, second = wired[:2]
    default = devices.default_output_uid()
    before = {d: devices._nominal_rate(d) for d in devices._device_ids()}
    taken = 0

    def source(frames: int) -> np.ndarray:
        nonlocal taken
        taken += frames
        return quiet(frames)

    player = Player(source)
    player.set_outputs([OutputChoice(first.uid, 0.5), OutputChoice(second.uid, 1, 200)])
    player.start()
    try:
        time.sleep(0.8)
        assert player.error is None
        assert player.active_names == (first.name, second.name)
        session = player._session
        assert session is not None and session.group.is_aggregate
        print("latency", first.name, second.name, player.latency)
        start, began = taken, time.monotonic()
        time.sleep(1.0)
        assert (taken - start) / (time.monotonic() - began) == pytest.approx(SR, rel=0.1)
        player.set_outputs([OutputChoice(first.uid, 0.5)])
        assert player.active_names == (first.name,)
        assert player.dropouts == 0
        print("latency", first.name, player.latency)
    finally:
        player.stop()
    assert {d: devices._nominal_rate(d) for d in devices._device_ids()} == before
    assert devices.default_output_uid() == default
