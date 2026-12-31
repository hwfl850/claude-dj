# claude-dj

A [Claude Code](https://claude.com/claude-code) skill that DJs on your Mac. It takes your own songs apart into drums, bass, melody and vocals, and mixes them live: the next song's vocals over this song's chorus, one band swapped for another under the same singer, a riff carried across, or just one song after the next.

Claude can be the DJ, or it can run by itself.

## What it does

- **Real mixes.** Eleven kinds of transition, lined up on the beat. Keys and tempos are changed so the two songs fit, and drift back afterwards.
- **Two DJs.** In agent mode Claude picks the songs and designs the mixes, and can write its own from scratch. In auto mode the program does it alone.
- **A live page** at `http://127.0.0.1:8808` that shows what each part of each song is doing, with the lyrics.
- **Requests** for a song, an artist or a genre, typed into the page.
- **Several speakers at once**, with a volume and a delay for each to line them up.
- **A bleep button** that covers bad words. Off unless you press it.
- **Remembers songs.** Each one is learned once and stored in a small database.

Everything runs on your Mac. The page only answers on the Mac itself.

## What you need

- A Mac with Apple Silicon
- [Homebrew](https://brew.sh)
- A folder of songs you own
- Optional: rekordbox. If it is installed, its tempo, key and phrase data is read from a copy; rekordbox itself is never changed.
- Optional: [gamdl](https://github.com/glomatico/gamdl), signed in with your own Apple Music subscription, for requests that are not in your folder. Use it within Apple's terms and for yourself.

No music comes with this project.

## Install

```bash
git clone https://github.com/hwfl850/claude-dj ~/.claude/skills/dj
~/.claude/skills/dj/bin/setup
```

Setup installs `uv`, `ffmpeg` and `rubberband` with Homebrew if they are missing, makes a separate Python environment in `~/.dj`, and downloads the speech model behind the bleep button. That is a few gigabytes in total.

Then tell it where your music is, for example in `~/.zshrc`:

```bash
export DJ_MUSIC="$HOME/Music/My Songs"
```

## Use

In Claude Code, type `/dj`, or ask it to DJ.

Without Claude:

```bash
alias dj=~/.claude/skills/dj/bin/dj
dj start --auto --play     # start, open the page, play
dj request "some song"     # or type it into the page
dj set energy=build length=short
dj learn                   # learn the whole library in the background
dj stop
```

Mixes need songs the DJ has learned. It learns them as it goes, but `dj learn` does it ahead of time and gives auto mode more to choose from. It gives way while a mix is being prepared, rests on battery, and can be stopped with `dj learn stop` and picked up later.

`dj --help` lists every command.

## Settings

| Variable | Default | |
|---|---|---|
| `DJ_MUSIC` | `~/Downloads/rekordbox music` | your songs |
| `DJ_DOWNLOADS` | `~/Music/DJ Downloads` | where requested songs are saved |
| `DJ_HOME` | `~/.dj` | environment, database, cache, log |
| `DJ_PORT` | `8808` | the page |
| `DJ_GAMDL` | found by itself | path to `gamdl` |

Separated sound is kept so it need not be made twice, up to a limit: `"cache_gb"` in `~/.dj/settings.json`.

## How it works

| | |
|---|---|
| `dj/analysis.py` | beats, key, sections, hook and separated parts of a song |
| `dj/planner.py`, `dj/transitions.py` | which mixes fit two songs, and how well |
| `dj/render.py`, `dj/audio.py` | makes the sound of a mix |
| `dj/engine.py` | the live set: queue, requests, automatic DJ |
| `dj/worker.py` | keeps heavy work in other processes so playback never stutters |
| `dj/devices.py` | playback through Core Audio |
| `web/` | the page, without a build step |
| `SKILL.md` | what Claude reads to DJ |
| `references/score.md` | how to write a mix by hand |

After changing something, run `bin/check`.

## Built on

[Demucs](https://github.com/adefossez/demucs) and [demucs-mlx](https://github.com/ssmall256/demucs-mlx) (separating songs), [Beat This!](https://github.com/CPJKU/beat_this) (beats), [Rubber Band](https://breakfastquay.com/rubberband/) (key and tempo), [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) with NVIDIA's Parakeet model (hearing words), [pyrekordbox](https://github.com/dylanljones/pyrekordbox), [gamdl](https://github.com/glomatico/gamdl) and [MLX](https://github.com/ml-explore/mlx). Setup downloads these; each has its own licence.

## Licence

[MIT](LICENSE)
