# Writing a mix by hand

`dj plan <song> --score mix.json` (or `--score -` to read it from stdin). `--exit`, `--entry` and `--semis` work as usual; `exit` and `entry` in the score refer to them.

A score is a grid of beats. Clips of either song are laid on it, each with its own level for every stem. Tempo glides from the old song's to the new one's. 4 beats are a bar; think in 8, 16 and 32.

```json
{
  "beats": 32,
  "a_start": "exit-16",
  "b_land": "entry",
  "label": "Teenage Dream over the Levels riff",
  "clips": [
    {"deck": "a", "src": "exit-16", "at": 0, "n": 16, "lanes": {"rest": 1}},
    {"deck": "a", "src": "exit-16", "at": 16, "n": 16,
     "lanes": {"other": [[0, 0.9], [12, 0.7], [16, 0]], "drums": [[0, 0.8], [12, 0]]},
     "hp": [[0, 40], [16, 900]], "echo": [[0, 0], [12, 0.5]]},
    {"deck": "b", "src": "entry-16", "at": 16, "n": 16, "lanes": {"vocals": [[0, 0], [2, 1]]}, "verb": 0.2}
  ],
  "fx": [{"kind": "riser", "at": 24, "n": 8, "level": 0.6}, {"kind": "impact", "at": 32, "level": 0.7}],
  "stages": [[0, "Levels riff"], [16, "Katy alone over the riff"], [32, "Chorus"]]
}
```

## Fields

- `beats` 1 to 128: length of the mix. After it, 4 beats of the plain new song are added so the hand-over is seamless.
- `a_start`: the beat of the old song where the mix takes over from it (default `exit`). The old song plays normally up to there, so the first clip should continue from it.
- `b_land`: the beat of the new song that sounds at beat `beats` (default `entry`). Make it a downbeat.
- `hold_a` (1), `hold_b` (2): beats at each end kept at that song's own tempo.
- `clips`: `deck` a (old) or b (new); `src` the first beat taken from the song; `at` where it goes in the mix; `n` how many beats. The same `src` twice makes a loop. `n: 1` or `0.5` repeated makes a stutter.
  - `lanes`: `drums`, `bass`, `other` (melody and chords), `vocals`; `rest` means every stem not named. Stems left out are silent.
  - `hp`, `lp`: filter in Hz, at least 15. `echo`: 0 to 1, with `echo_beats` (0.75). `verb`: 0 to 1. `stop`: the last n beats grind to a halt.
- `fx`: `riser`, `impact`, or `chord` with `notes` as MIDI numbers, `level` 0 to 1.
- `stages`: text for the page at each beat.
- Song positions: a beat number from the outline in `dj brief` or `dj options`, or `"exit-8"`, `"entry+4"`.
- Every level can be a number or points `[[beat, value], ...]`, with beats counted **from the start of that clip**.

## What makes it work

- One bass and one lead vocal at a time. Swap bass on a downbeat, not with a fade.
- Take something away in the last 1 to 4 beats before the landing (drums or bass). The gap is what makes the drop hit.
- Overlap melodies only when harmony is above 0.75, on the beats you really use. A voice over music it does not fit is refused. Do not work around that by deciding the key label is wrong: sung notes that fit the scale can still clash with the chords. Otherwise drums or chords.
- Mind the gap in `loudness dB every 2s`. A lone vocal is about 6 to 8 dB down, which is fine for 4 to 8 beats, long for 16.

## Ideas

- Call and response: 4 beats of a's vocal, 4 beats of b's, over one drum loop.
- b's vocal over a's instrumental for a full chorus, then b's own band arrives.
- Loop a's last word, halve the loop (4, 2, 1, 0.5), silence for one beat, land.
- Play the new song's chord roots with `chord` under a's drums before anyone hears the new song.
- Land on b's chorus, but keep a's riff (`other` at 0.4) for its first 8 beats: put `b_land` at `entry+8` and start b at `at: beats-8`.
