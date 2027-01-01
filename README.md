<div align="center">

<img src="docs/images/icon.png" width="112" alt="BeatSaberMaker icon">

# BeatSaberMaker

**Turn any song into a playable Beat Saber map, with notes, arcs, chains, walls, bombs and a full lightshow, in about a minute.**

[![Release](https://img.shields.io/github/v/release/al3ksh/BeatSaberMaker?include_prereleases&label=release&color=3b82f6)](https://github.com/al3ksh/BeatSaberMaker/releases/latest)
![Platform](https://img.shields.io/badge/platform-Windows%2010%2F11-0078d4)
![GPU](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20recommended-76b900)
![Engine](https://img.shields.io/badge/engine-Python%203.13%20%2B%20PyTorch-ee4c2c)
![App](https://img.shields.io/badge/app-Electron%20%2B%20React-47848f)

[**Download**](https://github.com/al3ksh/BeatSaberMaker/releases/latest) · [How it works](#how-it-works) · [Command line](#command-line) · [Building from source](#building-from-source)

<img src="docs/images/new-map.png" width="820" alt="New Map: a song is picked, with its levels, colors and lights">

</div>

---

## Why this exists

Fewer and fewer people play Beat Saber, and VR as a whole seems to be slowly fading. This year's The Game Awards made that hard to miss.

This tool is not meant to replace anyone. Its brain is about the size of a fruit fly's, and it knows exactly one trick: turning songs into maps. The creativity stays with people: great maps come from great mappers, and the big hits are built with Vivify. But while you wait for those, sometimes you just want to play a little-known song that will never get its Beat Saber debut. That is what BeatSaberMaker is for.

## What it is

BeatSaberMaker is a desktop app that generates Beat Saber custom maps from music. You pick a song from YouTube or from your disk and choose how hard the map should be. The map is saved straight into your game's `CustomLevels` folder, ready to play.

The maps come from machine-learning models trained on curated community maps from [BeatSaver](https://beatsaver.com). A playability checker keeps out patterns that are unpleasant to play: bad parity, vision blocks, hand crossovers and impossible speeds.

## Features

- 🎵 **Any song.** Search YouTube, paste a YouTube or Spotify link, or drop an MP3, WAV, OGG, FLAC or M4A file.
- 🎯 **Real difficulty levels.** Hard, Expert and Expert+ come in one map by default. Tick the levels you want, from Easy to Expert+, or ask for an exact number of notes per second.
- 🎨 **Colors from the cover.** The map takes two clearly different colors from the song's cover. You can also pick a palette or set each hand yourself.
- ✨ **More than notes.** Arcs and chains, bombs, walls that follow the song, and a full lightshow on 51 of the game's backgrounds. Most of them have light scenes of their own that follow the song: calm in the quiet parts, a new scene on every drop.
- 🛡️ **Made to be played.** Rules for parity, vision blocks, crossovers and hand speed are applied while the notes are being written, and every map is checked at the end.
- 👀 **3D preview.** Watch the map with its music before you put on the headset, or open it in [ArcViewer](https://github.com/AllPoland/ArcViewer) with one click.
- 📋 **A queue.** Line up as many songs as you like. Close the window and the app keeps working from the tray.
- 📚 **My Maps.** Preview, regenerate, export a `.zip` to share, open the folder, or delete (it goes to the Recycle Bin).
- 🔄 **Auto-updates.** The app updates itself from GitHub Releases.

<table>
  <tr>
    <td align="center"><img src="docs/images/queue.png" alt="The queue: one map is being made, one waits, two are finished"><br><sub>The queue</sub></td>
    <td align="center"><img src="docs/images/my-maps.png" alt="My Maps: a wall of covers"><br><sub>My Maps</sub></td>
  </tr>
</table>

<div align="center"><sub>The songs, artists and covers in these pictures are made up.</sub></div>

### 3D preview

Notes, arcs, chains, walls, bombs and lights, in time with the song. Switch levels, slow it down, loop a part, or look from the player's place, from the side, from the top or with a free camera. The preview draws its own simplified stages in the spirit of the game's backgrounds.

<table>
  <tr>
    <td align="center"><img src="docs/images/preview-notes.jpg" alt="Preview: blocks in a tunnel of triangles"></td>
    <td align="center"><img src="docs/images/preview-walls.jpg" alt="Preview: a wall beside the track between lit columns"></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/images/preview-tunnel.jpg" alt="Preview: a six-sided tunnel in blue light"></td>
    <td align="center"><img src="docs/images/preview-arches.jpg" alt="Preview: arches over the track"></td>
  </tr>
</table>

### Wall art

Wall art is an optional switch that builds big shapes out of walls around the track. It is off by default and needs the mod in your game, because **everyone who plays such a map needs the [Noodle Extensions](https://github.com/Aeroluna/Heck) mod**. All other maps work without mods beyond the ones custom songs need.

## Download and install

1. Download **`BeatSaberMaker-Setup-<version>.exe`** from the [latest release](https://github.com/al3ksh/BeatSaberMaker/releases/latest) and run it.
   The installer is not code-signed yet, so Windows SmartScreen may show a warning. Click **More info → Run anyway**.
2. On first launch, click **Download** on the New Map page. The app gets the AI engine from the same release: about **5 GB** with PyTorch and CUDA, the trained models, ffmpeg and yt-dlp. Every part is checked with SHA-256, and an interrupted download continues where it stopped. You can pick songs in the meantime; they wait in the queue.
3. The app finds your Beat Saber by itself, also several copies from Steam and BSManager. Under **Settings** you choose the one that gets the maps. Backgrounds that this version of the game does not have are greyed out.
4. Generate a map, start Beat Saber, and look for it under **Custom Levels** as `BSM - <song title>`.

**Updating from an older version:** the app updates itself and then asks for the new engine once. Your maps, queue and settings stay.

**Requirements:** Windows 10 or 11 (x64) and about 10 GB of free disk space. An NVIDIA GPU is strongly recommended: a map takes about half a minute on an RTX card. Without one the engine runs on the CPU, which is much slower.

> BeatSaberMaker only writes, replaces or deletes the `BSM - …` folders it created itself. It never touches your other custom maps.

## How it works

```
song ─► decode + beat grid ─► timing model ─► pattern model ─► playability mask ─► layers ─► map folder
        (ffmpeg, librosa)     "when"          "which"         hard rules           │        Info.dat v2
                                                                                   │        difficulties v3.3
                                                        ornaments: arcs, chains ◄──┤
                                                        decor: walls, bombs     ◄──┤
                                                        lights: scenes + music  ◄──┘
```

- **Timing model.** Reads the song's mel spectrogram on a beat-aligned grid and predicts note onsets for the target density in notes per second.
- **Pattern model.** An autoregressive model over note tokens. For each onset it picks color, column, row and cut direction, based on the music and the notes before it.
- **Playability mask.** Hard rules are enforced during sampling, so bad notes are never generated in the first place. The rules cover swing parity, hand speed, vision blocks, same-cell collisions, crossovers, saber clashes in doubles and handclaps, and they were calibrated on human maps.
- **Layers.** Separate small models add ornaments (arcs and chains) and decoration (walls and bombs). The lights are put together by rule from scenes made for each background: the sections of the song choose the scene, its drums and melody play the lamps. Walls beside the track follow the sections of the song, and quiet breaks get small shows. Each layer is checked against the notes so nothing collides, and an arc never leads the saber through a bomb.
- **Desktop app.** An Electron and React UI. It talks to a frozen Python engine (`bsmaker engine`, JSON lines over stdin and stdout), which ships as a separate versioned download.

## Command line

The app is a front end for the `bsmaker` CLI. You can also run the CLI directly from a source checkout:

```powershell
bsmaker generate "song.mp3" --levels hard,expert,expertplus   # a pack with 3 difficulties
bsmaker generate "song.mp3" --nps 4 --seed 2                  # one level at ~4 notes/s, a different variation
bsmaker check "BSM - song [nps 4, unknown]"                   # playability report
bsmaker preview "BSM - song [nps 4, unknown]" --out click.wav # the song with a click on every note
```

Main options for `generate`:

| Option | What it does |
|---|---|
| `--levels` | Comma-separated difficulties: `easy,normal,hard,expert,expertplus` |
| `--nps` | One difficulty at a target number of notes per second (0.5–12) |
| `--ozdoby` | Arcs, chains, walls and bombs, level 0–3. By default dense maps get fewer on the track, and all maps get the same walls beside it |
| `--swiatla` | Lights level 0–3 (default 2) |
| `--swiatla-reguly` | Plain lights instead of the scenes, only for the older backgrounds |
| `--tlo` | Environment name (default `auto`, picked from the song) |
| `--kolory` | Color palette id, `custom-rrggbb-rrggbb` for your own left and right hand, `default` for the game's colors, or `auto` (default) |
| `--sztuka-scian` | Wall art around the track (needs the Noodle Extensions mod) |
| `--seed` | Generates a different map for the same song |
| `--out` | Output folder (default: your `CustomLevels`) |
| `--overwrite` | Replace an existing `BSM - …` map |

Training and evaluation (`bsmaker train …`, `bsmaker eval …`) need the dataset, which is not distributed. See [`docs/data-pipeline.md`](docs/data-pipeline.md) and [`docs/colab.md`](docs/colab.md).

## Building from source

**Engine (Python 3.13):**

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest -q
```

The trained checkpoints are not in git. [`docs/quickstart.md`](docs/quickstart.md) covers the full setup, including where the models go, and [`docs/environment.md`](docs/environment.md) describes the reference machine.

**App (Electron):**

```powershell
cd app
npm ci
npm run typecheck
npm test
npm run build
npx electron-builder --win --publish never
```

**Engine pack:** these scripts are in `packaging/`:
- `fetch_tools.py` downloads pinned, hash-checked ffmpeg (LGPL) and yt-dlp.
- `slim_checkpoints.py` prepares the trained checkpoints for shipping.
- `build_engine_pack.py` freezes the engine with PyInstaller, splits it into parts small enough for a release, and writes a manifest.
- When the engine changes, bump `engineVersion` and set `releaseTag` in `app/engine-version.json` to the release that will carry the new pack. App-only releases upload just the installer, blockmap and latest.yml.

[`.github/workflows/release.yml`](.github/workflows/release.yml) runs the whole release pipeline. All versions so far were built locally with the same steps.

## Project layout

```
src/bsmaker/   Python engine: audio, map formats, models, playability, layers, generation, engine server, CLI
app/           Electron + React + Tailwind desktop app (electron/ = main process, src/ = UI, e2e/ = Playwright tests)
packaging/     PyInstaller spec and engine-pack build scripts
tests/         Python tests (pytest)
docs/          Quickstart, data pipeline, Colab training, design specs and plans
```

## Known issues

- The installer and the engine are not code-signed, so SmartScreen shows a warning.
- Tested only on Windows 11 with an NVIDIA RTX GPU. CPU-only generation works but has not been benchmarked.
- The preview is an approximation of the game. Its stages and lights are simplified.
- Some backgrounds come from music packs, and it has not been tested how they look on a game without the pack. If one does not load, choose another under **Background** and regenerate the map.

## Credits

- Training data: community maps from [BeatSaver](https://beatsaver.com). Thanks to every mapper whose work made this possible.
- Map format reference and the background pictures: the [BSMG wiki](https://bsmg.wiki) (MIT).
- Light groups of the newest backgrounds: [BeatSaber-JSMap](https://github.com/KivalEvan/BeatSaber-JSMap) by Kival Evan (MIT).
- Built with [PyTorch](https://pytorch.org), [librosa](https://librosa.org), [Electron](https://www.electronjs.org), [React](https://react.dev), [three.js](https://threejs.org) with [React Three Fiber](https://r3f.docs.pmnd.rs), [Tailwind CSS](https://tailwindcss.com) and [Framer Motion](https://motion.dev).
- The engine pack includes [FFmpeg](https://ffmpeg.org), an LGPL build from [FFmpeg-Builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds), and [yt-dlp](https://github.com/yt-dlp/yt-dlp), which is released under the Unlicense.

Beat Saber is a trademark of Beat Games. BeatSaberMaker is a fan project and is not affiliated with or endorsed by Beat Games or Meta. Only download and map music you have the right to use.

## License

Copyright © 2026 al3ksh. All rights reserved. The source code is public so you can read it and learn from it, but no license is granted to copy, modify or redistribute it.
