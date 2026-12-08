# GIFT Multimodal EAE

Python integration engine for processing session videos using metadata in a `.vmeta.xml` file. Person detection (RTMDet-m) + pose estimation (RTMPose-x, Halpe-26) run from the in-repo [`libs/giftpose/`](libs/giftpose/) library — pure PyTorch / numpy / opencv, no OpenMMLab dependencies at runtime.

**Building on the EAE from GIFT?** [GIFT_API.md](GIFT_API.md) is the API reference: the XML-RPC calls GIFT can make, their parameters and replies.

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Desktop tools — the setup pipeline](#desktop-tools--the-setup-pipeline)
  - [1. Map Markers](#1-map-markers)
  - [2. Config Builder tool](#2-config-builder-tool)
  - [3. Analysis Viewer](#3-analysis-viewer)
- [GIFT API reference](GIFT_API.md): the calls GIFT makes, for GIFT developers
- [Usage](#usage)
- [Vmeta format](#vmetaxml-format)
- [Config file](#config-file-spaceenvironment-metadata)
- [Running the engine](#running-the-engine-backend)
- [Running locally](#running-the-local-engine-without-gift)
- [Live streams & instructor start/stop](#live-streams--instructor-startstop)
  - [Stream input details (MPEG-TS over UDP, GoPro, …)](STREAMING.md)
- [POD establishment & orientation metrics](#pod-establishment--orientation-metrics)

## Requirements

- **Conda (recent version)** — Anaconda, Miniconda, or Miniforge (recommended ≥ 24.x).

## Installation

```bash
git clone https://github.com/Surya-Rayala/GIFT-Multimodal-EAE-ECR.git
cd GIFT-Multimodal-EAE-ECR
conda env create --file environment.yml            # macOS / Linux
conda env create --file environment.windows.yml    # Windows (Python stack from pip; conda only for python/git/ffmpeg/rust — avoids win-64 DLL clashes)
conda activate gift-meae
pip install --no-deps denoiser==0.1.5              # optional enable_denoise pre-ASR pass (post-step: its hydra-core<1.1 metadata conflicts with NeMo's hydra; inference needs only torch)
```

> If `Solving environment` hangs:
> ```bash
> conda install -n base conda-libmamba-solver -y
> conda config --set solver libmamba
> ```

Drop your fine-tuned `models/pose.pth` and `models/detect-best-mAP.pth` (or any other names you point at via the vmeta config) into `models/`. Mmengine optimizer / EMA / metadata blobs are stripped in-memory at load time — no preprocessing step is required.

### Hugging Face token

The transcription pipeline pulls the NeMo Parakeet-TDT checkpoint (`nvidia/parakeet-tdt-0.6b-v2`, ~2.4 GB) from Hugging Face on first run, so a token is required. See [TRANSCRIPTION.md](TRANSCRIPTION.md) for the ASR pipeline details.

Generate one at <https://huggingface.co/settings/tokens> (read scope is enough), then store it once with the CLI:

```bash
conda activate gift-meae
hf auth login
# paste the hf_xxxxxxxxxxxxxxxxxxxxxxxx token when prompted
```

This writes `~/.cache/huggingface/token`; every subsequent run picks it up automatically. Verify:

```bash
python -c "from huggingface_hub import HfApi; print(HfApi().whoami())"
```

Prints your Hugging Face username + email when the token is valid.

### CUDA users

The conda env's PyTorch is **not guaranteed to be a CUDA build**, so verify and fix it.

1. Make sure the CUDA Toolkit is installed, then check its version:

   ```bash
   nvcc --version    # the installed CUDA Toolkit version, e.g. "release 12.6"
   ```

   If `nvcc` isn't found, install the CUDA Toolkit from <https://developer.nvidia.com/cuda-downloads>. (Note: `nvidia-smi` shows only the *driver's* max-supported CUDA, not the installed toolkit — pick your `cu###` wheel below by `nvcc`, and it must not exceed the driver's CUDA in `nvidia-smi`.)

   **Preferred: a CUDA 12.x toolkit (12.6, 12.8, or 12.9)** — torch 2.8 ships wheels exactly for these (`cu126` / `cu128` / `cu129`). If your toolkit is **newer than 12.9** (e.g. CUDA 13.x), there's no matching torch 2.8 wheel — install the **nearest lower** one, `cu129`. (It runs fine: the wheel bundles its own CUDA runtime and the driver is backward-compatible.)

2. Confirm PyTorch actually sees the GPU:

   ```bash
   python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
   ```

   If this prints `True` and a CUDA version, you're done — skip to ONNX/TensorRT below.

3. If it prints `False` / `None`, install the CUDA wheel **for the version this repo pins** — `torch 2.8.*` / `torchvision 0.23.*` / `torchaudio 2.8.*` (keep this version; a mismatch breaks the torchvision ABI, and torch 2.8 satisfies NeMo's `torch>=2.6`). Uninstall the current build, then from <https://pytorch.org/get-started/previous-versions/> grab the **v2.8.0** command whose `cu###` matches your `nvcc --version` toolkit:

   Pick the `cu###` for your toolkit: **12.6 → `cu126`, 12.8 → `cu128`, 12.9 (or anything newer, e.g. 13.x) → `cu129`** (the highest torch 2.8 ships).

   ```bash
   pip uninstall -y torch torchvision torchaudio
   # swap cu129 below for cu126 / cu128 to match YOUR `nvcc --version`:
   pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
   ```

For the optional ONNX-CUDA backend, swap `onnxruntime` for `onnxruntime-gpu`:

```bash
pip install --force-reinstall onnxruntime-gpu
```

For the TensorRT backend (`*.engine`), install `tensorrt` matching your CUDA version per NVIDIA's pip guide: <https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html>.

> **Precision:** prefer **fp32** engines (`trt_build --no-fp16`, see below) — fp16 trades accuracy for speed and has been observed to produce worse detections/pose on this model. If you *do* opt into fp16 on **TensorRT 10.12+**, it needs `onnxconverter-common` (newer TensorRT dropped the `FP16` builder flag for *strong typing*, so the fp16 engine is built from an fp16 ONNX); without it the build logs `Building an fp32 engine instead` and falls back to fp32 anyway:
> ```bash
> pip install onnxconverter-common
> ```

### Optional — accelerated runtime artifacts

The engine runs straight off `*.pth`. To upgrade to a faster backend, export once:

```bash
# ONNX 
python -m libs.giftpose.export.onnx_export

# TorchScript 
python -m libs.giftpose.export.torchscript_export --device cpu  --verify
python -m libs.giftpose.export.torchscript_export --device mps  --verify
python -m libs.giftpose.export.torchscript_export --device cuda --verify   # NVIDIA

# TensorRT (NVIDIA only, additional speedup) — auto-exports ONNX from .pth if the .onnx artifacts aren't already present.
# Build fp32 engines (--no-fp16): fp16 can degrade detection/pose quality (spurious or
# misplaced boxes). Drop --no-fp16 only if you've verified fp16 accuracy on your data.
python -m libs.giftpose.export.trt_build --no-fp16
```

The runtime auto-selects per device:

| device | order |
|---|---|
| cuda | TensorRT (`*.engine`) → ONNX-CUDA-EP → TorchScript → PyTorch |
| cpu  | ONNX-CPU-EP → TorchScript → PyTorch |
| mps  | TorchScript-MPS → PyTorch (ONNX/CoreML skipped — graph fragments) |

Confirm which backend gets picked **for a given device** — the choice is
device-specific, so pass the device you actually run on (`cpu`, `cuda`, or `mps`):

```bash
# replace `mps` with `cpu` or `cuda` for your machine
python -c "import sys; from libs.giftpose.runtime.autoselect import select_backend; print(type(select_backend('models/detect-best-mAP.pth', 'models/pose.pth', device=sys.argv[1])).__name__)" mps
```

## Desktop tools — the setup pipeline

Authoring a scenario is a short pipeline. Run the tools in this order; each one
feeds the next:

1. **Map Markers** — `python -m src.utils.map_markers`
   Place the room's floor markers on the map from tape measurements.
2. **Config Builder** — `python -m src.utils.config_builder`
   Map the room (camera points, entry zones, outline) or reuse a saved room, then
   save the room's files and its `config.json`.
3. **Run the engine** — `run_engine_local.py` (local) / `run_engine.py` (server) — see [Usage](#usage).
4. **Analysis Viewer** — `python -m src.utils.analysis_viewer`
   View and compare the results, and make instructor adjustments (POD mark, drill end, flag bin).

### Node.js is auto-installed

The three desktop apps (Map Markers, Config Builder, Analysis Viewer)
are Tauri + Vue apps. **You don't need to install Node.js yourself** — on first
launch each app reuses a system Node ≥ 20 if present, otherwise downloads a
small portable Node into `~/.cache/gift-meae/node/` and installs the frontend
packages once. The first launch can take a minute (download + build); later
launches start in seconds. The apps share a single hoisted `node_modules`
and one Rust build cache (`.build/`) so they don't each consume gigabytes.

### What gets committed to git

Only source is tracked. The generated artifacts — `node_modules/`, `dist/`,
`src-tauri/target/`, `.build/`, and the portable-Node cache — are git-ignored and
rebuilt on first launch. Data and weights are not shared either: `input/` ships
empty and `output/`, `models/`, `work_dirs/`, and `tests/` are ignored. A fresh
clone therefore stays lightweight; the desktop apps regenerate what they need.

## 1. Map Markers

Desktop app (Tauri + Vue 3 + FastAPI sidecar) that places the room's floor
markers on the map from tape measurements. The marked map it saves is the map to
pick points on in the Config Builder, where clicks snap to the markers.

```bash
conda activate gift-meae
python -m src.utils.map_markers
# optional: start with the save folder filled in
python -m src.utils.map_markers --project-dir input
```

### Workflow

1) **Setup** — **New marker set** with the clean map (the floor plan without markers), or **Open saved** to change one. Choose the unit you measured in (ft-in, m, cm or mm): new lengths start in it.

2) **Walls** — click one end of a wall, then the other; clicks snap to the map's corners and lines. Type the real length of the walls you know: they set the map scale. With two or more lengths, each wall shows how far its map length is from the typed one (a big difference means a typo or the wrong wall). Trace every wall a marker was measured from, with or without a length. Tick **The map is stretched** if the plan is scaled differently across and down (needs lengths of walls in both directions).

3) **Markers** — click the map near a marker. The two nearest walls become **A** and **B**: type the marker's distance to each. Dashed lines show each measurement, and the marker lands where they meet. To measure from something else, click the letter, then the wall, corner or earlier marker on the map. Add a third measurement (**C**) to check the others. Enter adds the marker; click a marker to change it.

4) **Save** — choose the folder and a name, then **Save**. Existing files are replaced only after you confirm.

### How to measure

```
              wall W1
   ┌───────────────────────────────
   │              ╎
   │              ╎ A  (straight out from W1)
   │       B      ╎
   │ ╌╌╌╌╌╌╌╌╌╌╌╌ ●  marker
   │  (straight out from W2)
 wall W2
```

- Each distance is **straight out from the wall, at a right angle**: the shortest distance from the marker to the wall's line. Not the diagonal to a corner.
- **Any two walls** work, not just the two walls of a corner: they only need to cross at a fair angle. The app warns below 20° and refuses near-parallel walls.
- A wall that **ends before the marker** still works: the distance is to its line, extended (drawn dashed).
- A **corner** or an **earlier marker** works too: the distance is then the straight line to that point.
- Each wall's **side** is the side you clicked, so markers in a corridor, another room or outside work. ⇅ on a row flips it.

### Units

Each length has its own unit box (**ft-in**, **m**, **cm**, **mm**), so walls and markers measured in different units mix freely.

- **ft-in** has a feet box and an inch box (`12 ' 6 1/2 "`). Fill either or both; they add up and settle into feet and inches, to 1/16":

  | Feet box | Inch box | Shows as |
  |---|---|---|
  | `12` | `6 1/2` | `12 ' 6 1/2 "` |
  | `12.5` | | `12 ' 6 "` (decimal feet become inches) |
  | | `30` | `2 ' 6 "` (inches past 12 carry into feet) |
  | `2` | `18` | `3 ' 6 "` |

- Text with units works in any box and wins over the box's unit:

  | Typed | Shows as |
  |---|---|
  | `12' 6"`, `12'6"`, `12 ft 6 in`, `12.5 ft`, `150"`, `4 yd` | feet and inches |
  | `3.2 m`, `320 cm`, `3200 mm`, `1 m 20 cm` | that length switches to the unit typed first |

- One length is either feet-inches or metric, not both (`3 m` in the feet box and `4` in the inch box is an error).
- New lengths start in the unit used last (walls and markers separately).
- Switching a unit box only changes how that length is shown; the length and the markers stay put. **Show every length in ...** (Setup) switches them all at once.

### Files

Saved in the chosen folder, named after the set:

| File | Holds |
|---|---|
| `<name>_markers.png` | The map with the markers drawn (numbered unless turned off). Choose it as the **map to pick points on** in the Config Builder. |
| `<name>_markers.txt` | One marker per line: `x, y` in map pixels. |
| `<name>_markers.json` | The walls, lengths and measurements, each length with its unit, to reopen and edit. The map path is relative when the map is in the same folder. |

Projects from the former Scaled Point Viewer (`*_scaler_project.json`) open too: each point's two walls become its two measurements. Choose the map yourself (those projects did not record it).

## 2. Config Builder tool

Cross-platform desktop app (Tauri + Vue 3 + FastAPI sidecar) that maps a room and writes its config file. It replaces the former Mapper app. Seven steps, with help on each: Setup → Room → Map → Scoring → Speech → Processing → Save.

### What it’s for (in plain English)

The engine places the people it sees in the **camera video** onto a **top-down map** of the room. The Config Builder teaches it how: matching points between the camera view and the map, the door regions where entries are detected, and the room's walls. It saves these as the room's files, and puts them together with the scoring settings into one config file. Everything else (models, tracker, thresholds) uses the engine's built-in defaults, so configs stay short and the same across rooms.

### Run

```bash
conda activate gift-meae
python -m src.utils.config_builder
# optional: start with the save folder filled in
python -m src.utils.config_builder --project-dir input
```

A native window opens. **Node.js is auto-installed** on first launch (see [Node.js is auto-installed](#nodejs-is-auto-installed)); later launches start in seconds.

### Basic workflow

1) **Setup** — **New config**, or **Open existing** to change one. Choose the save folder (usually your Input Folder, next to the vmeta files) and a file name such as `Iguana.json`.

2) **Room** — two ways in:
   - **Use a saved room**: choose its room folder; the maps, camera view and all points fill in. If the folder holds several rooms, pick one by name.
   - **Map a new room**: choose the **clean map** (no markers; the engine draws on it), the **map to pick points on** (the same map with markers, e.g. the `<name>_markers.png` from Map Markers; must be the same size), and the **camera view** (a video and frame, or a frame image).

   Every room has a **name** and a **room folder** (default: the config's save folder). The preview draws the outline (green), entry zones (blue) and camera points on the map.

3) **Map** — three tabs:
   - **Camera points**: click a spot on the camera view, then the same spot on the map. 4 or more well-spread pairs on the floor. On a `*_markers.png` map, map clicks snap to the nearest marker (blue ring).
   - **Entry zones**: click around each door region, then **Confirm zone**.
   - **Room outline**: click the room's corners in order, then confirm.

   Points loaded from a saved room or an older config show here and can be dragged, deleted or redone. Each canvas pans (drag) and zooms (Ctrl + scroll).

4) **Scoring** — team size, the two hesitation gaps (1 s; 2 s between the 2nd and 3rd entrant), and the sector-of-fire width (20°).

5) **Speech** — find the drill end from speech, the **drill-end calls** (one per line: add one for each way your teams say it, e.g. "room clear", "all clear"), where speech recognition runs, and noise cleanup.

6) **Processing** — where the video models run (`cpu` / `cuda` / `mps`), whether speech is transcribed alongside the video, and the **Live streams** limits (used only when the vmeta points at a stream URL; the defaults suit GIFT sessions).

7) **Save** — lists anything that needs fixing, every value (changed ones are marked), each room file (**new**, **replaced** or **up to date**) and the exact JSON. **Save** writes the room files that changed, then the config. Existing files are replaced only after you confirm.

### The room folder

A room's files sit in its room folder, named after the room. Several rooms can share one folder.

| File | Holds |
|---|---|
| `<name>_map.png` | The clean map (copied from the one you chose; keeps its extension). All points are in its pixels. |
| `<name>_mapping.txt` | Camera-to-map points, one pair per line: `cam_x, cam_y, map_x, map_y`. |
| `<name>_entry_polygons.txt` | Entry zones, one per line: `x1,y1, x2,y2, ...`. |
| `<name>_room_boundary.txt` | The room outline on one line: `x1,y1, x2,y2, ...`. |
| `<name>_mapper.json` | The list of these files, the map size, and the map and camera view the points were picked on (so the room reopens ready to edit). |

Older folders with only the three `.txt` files (e.g. `project_mapping.txt`, from the former Mapper app) still open; choose the clean map yourself.

### Required inputs (cannot save without these)

- Room name and room folder
- Clean map (and, if used, a map to pick points on of the same size)
- Camera points (4+ pairs)
- Entry zones (1+)
- Room outline (3+ points)
- Save folder and file name

### What the config contains

- The room files — `MapPath`, `point_mapping_path`, `entry_polys_path` — and the outline as `Boundary` points. Files inside the config's folder are stored **relative** to it (so the folder can move as a whole); files elsewhere are stored as absolute paths.
- Every setting from steps 4–6, written out even when it is at its default.
- `_comments` — a plain-English note for each key.

See [Config file](#config-file-spaceenvironment-metadata) for every key.

### Opening an older config

Keys the engine no longer uses (e.g. `POD`, `pod_time_limits`, `coverage_time_threshold`) and keys equal to the built-in default (e.g. `det_model`, `keypoint_indices`) are left out. `drill_window_required_words` becomes `drill_end_calls`. Other keys the engine still reads are kept as they are. Setup and Save list what was left out and what was kept.

The room comes from the config's files: its map, points and stored outline. The room name and folder start as those of its mapping file (e.g. `project` for `project_mapping.txt`); give the room a proper name and Save writes it as a room folder. Re-saving gives the engine the same settings as the original.

### Tips

- Keep the coordinates consistent: the outline and entry zones are in map-image pixels, and the camera points map video pixels to that same map image.
- Keep the config next to its `Misc-Data/` folder so the room paths stay relative and the whole Input Folder can be moved or copied.


## 3. Analysis Viewer

Cross-platform desktop viewer for `{basename}_Analysis.json` (Tauri shell + Vue 3 frontend + FastAPI Python sidecar). Replaces the legacy PyQt5 viewer.

A **Compare** toggle in the central pane swaps the video stage for a side-by-side comparison view: pick any other run from the same outputs folder (expert runs are flagged automatically), pick a metric, and see your score vs the reference, the saved per-metric visualizations, and a plain-English summary. Grading is relative to the chosen reference run — not an absolute threshold — because what counts as "good" varies room-to-room.

The viewer is also where **instructor adjustments** happen: deleting wrong flags into a restorable bin (scores re-derive live), setting/adjusting the POD establishment frame, and adjusting the drill end — see [Instructor adjustments in the Analysis Viewer](#instructor-adjustments-in-the-analysis-viewer).

> **Node.js is auto-installed** on first launch — see [Node.js is auto-installed](#nodejs-is-auto-installed). No manual Node setup is needed.

### Run

```bash
conda activate gift-meae

# Open the viewer (use the in-app Open... button to pick a run folder)
python -m src.utils.analysis_viewer

# Or auto-load a run folder on startup
python -m src.utils.analysis_viewer output/trainee_Test_Video_20260521_165915/
```

Each run folder is one of the per-run directories the engine writes under `output/` (it contains a `RunInfo.json` manifest plus the Analysis.json, caches, and rendered videos). The Compare-mode dropdown lists every sibling run folder in the same outputs root.

A native window opens. Node.js is auto-installed on first launch and frontend packages install once into the shared workspace `node_modules`; later launches start in seconds. The Rust shell spawns the Python sidecar internally and tears it down on window close — no other terminals to manage.

### Host it on the network (multiple viewers, one machine)

Instead of the desktop window, you can host the viewer from the machine where the
output folders live, and let people open sessions from their own laptops/tablets
on the same network — each viewing a different session at the same time.

```bash
conda activate gift-meae
python -m src.utils.analysis_viewer --serve --outputs-root /path/to/output   # restricted to that folder
python -m src.utils.analysis_viewer --serve                                  # no restriction
# options: --host (default 0.0.0.0) · --port (default 8000) · --rebuild
```

Access restriction is **opt-in**: only `--outputs-root` confines the server to one folder.
Without it, any run folder path on the host can be opened (the startup banner says
`access: UNRESTRICTED`), and Compare defaults to the opened run's parent folder.

This builds the frontend once and runs a web server (no desktop window). It prints
the URLs to share. To open a specific session, append its **host-machine folder
path** to the URL.

#### Reading the URL

```
http://<host-ip>:8000/analysis/?run=/path/to/output/run1
└─┬─┘  └──┬───┘ └─┬┘ └───┬────┘└─┬─┘└────────┬─────────┘
scheme   host    port   view    query   run folder path (on host)
```

| Part | Meaning |
|---|---|
| `http://` | plain HTTP (no certificate) — intended for a trusted LAN |
| `<host-ip>` | the **serving machine's** IP on the network (the `--serve` command prints it, e.g. `192.168.1.42`). From the host itself you can also use `127.0.0.1`. |
| `:8000` | the `--port` the server is listening on |
| `view` | which view to open: nothing (just `/`) or `/analysis/` → **Analysis**; `/compare/` → **Compare** (lands with the reference dropdown ready). A deep-linked view wins over the last-used mode. |
| `?run=…` | which session to open. The value is the **absolute path to the run folder on the host**, exactly as it exists on the serving machine's disk — *not* a path on the viewer's own device. |

So the same link works from any device on the network; the path is always resolved
on the host. You can also point `?run=` at the `..._Analysis.json` file inside a run
folder — either form works. Omitting `?run=` opens the app empty (use **Open…** to
type a path). Each browser/tab is independent, so multiple people can view different
sessions at once.

#### What people can and can't reach

When given, `--outputs-root` decides which **sessions** can be opened — not every file they reference:

- A `?run=` path is accepted **only if it resolves inside `--outputs-root`** (by real
  path, so symlinks can't escape); anything else — `?run=/etc/passwd`, another user's
  home folder — is refused with `403 Forbidden`. **Compare** likewise only lists and
  reads sibling runs **under the root**.
- The files a loaded session **points to** — its videos and images, including the
  **original source video** in your input folder — are then served from *wherever they
  live on the host*, even outside the root. Only files an opened session actually
  references are served, so the server still can't be coaxed into reading an unrelated
  arbitrary path.
- There is **no login or password** — anyone who can reach `http://<host-ip>:8000` can
  view every session under the root (and the files those sessions reference). Host it
  only on a trusted network, and point `--outputs-root` at just the folder you mean to
  share (e.g. one project's `output/`, not your whole home directory).
- **Without `--outputs-root`** none of the folder checks apply: anyone who can reach
  the server can open any run folder (or `_Analysis.json`) the hosting user can read,
  and the files it references. Use that only on a network you fully trust.

#### Finding the host IP and connecting

`<host-ip>` is the address of the **machine running `--serve`** — printed on startup,
or found with: macOS `ipconfig getifaddr en0` · Linux `hostname -I` · Windows
`ipconfig`. Other devices must use this LAN IP; `127.0.0.1`/`localhost` only works on
the host itself.

Devices must be on the **same Wi-Fi/subnet** with the host **firewall** allowing the
port. If a device still can't connect, it's usually **client isolation** (common on
guest/enterprise Wi-Fi — blocks device-to-device traffic; use a private network or
hotspot). Test from another device with `http://<host-ip>:8000/api/health` → `{"ok": true, ...}`.


## Usage


The GIFT Integration Engine can query a directory and process a video based on a provided environment file.

### Input/output folder structure

When running the engine, organize your data on disk using an **Input Folder** and an **Output Folder**.

#### Input Folder

The Input Folder must contain:

- **Configuration file** (the "config file")
  - Controls runtime behavior of the pipeline (you will provide this alongside the `.vmeta.xml`).

- **Vmeta file** (`.vmeta.xml`)
  - Describes the session and references the associated videos.

- **`videos/` folder**
  - Contains the input video files.
  - **Important:** the filenames/titles in `videos/` must match what is referenced inside the `.vmeta.xml`.
  - If you rename videos, you must update the corresponding references in the `.vmeta.xml`.

- **`Misc-Data/` folder**
  - One room folder per room (e.g. `Misc-Data/Iguana/`), written by the Config Builder: the clean map, the camera-to-map points, the entry zones and the room outline (see [The room folder](#the-room-folder)).

#### Output Folder

The Output Folder is where generated outputs are written (videos, logs, metrics, and any other artifacts produced by the pipeline).

Every artifact is named from the vmeta **title** — `{title}_Analysis.json`, `{title}_Tracking_Overlays.mp4`, `{title}_Metrics.csv`, … — never from the video's file name or URL. The title is made filesystem-safe first (path separators and characters Windows forbids become `_`, whitespace becomes `_`; e.g. `Iguana Run 3: A/B` → `Iguana_Run_3_A_B`). If two vmetas in one request share a title and output folder, the second gets `_2`, and so on. Without a title the video's file stem is used (for a stream, the vmeta file name minus GIFT's `stream-` prefix).

Re-running a session into the same folder replaces that run's files first, so nothing from the previous run is left mixed in. Instructor adjustments (`{title}_AnalysisOverrides.json`) are kept.

### `.vmeta.xml` format

The engine is driven by a **Vmeta** file (`.vmeta.xml`). This XML contains metadata about a single session/video and points the engine to:

- the video file to process
- basic identifiers such as title, start time, and offset
- the configuration file used for spatial/environment metadata

Below is a minimal example:

```xml
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<lom xmlns="http://ltsc.ieee.org/xsd/LOM">
    <technical>
        <location>videos/Scenario 1/SQ19-2.mp4</location>
    </technical>
    <general>
        <identifier>
            <catalog>start_time</catalog>
            <entry>1631202028000</entry>
        </identifier>
        <identifier>
            <catalog>offset</catalog>
            <entry>0</entry>
        </identifier>
        <identifier>
            <catalog>title</catalog>
            <entry>Test_Video</entry>
        </identifier>
        <identifier>
            <catalog>space_metadata_file</catalog>
            <entry>config.json</entry>
        </identifier>
    </general>
</lom>
```

> Note: Paths are case-sensitive on most systems. Make sure the folder name in the XML (e.g., `videos/`) matches your on-disk folder name exactly.

#### Fields

- `<technical><location>...` 
  - Relative (or absolute) path to the input video, **or a live stream URL** — e.g. GIFT's `udp://127.0.0.1:1234?pkt_size=1316`, a GoPro feed on another address/port, `rtsp://…`, `srt://…`. Any `scheme:` location other than `file:` is detected as a stream (Windows drive paths like `C:\…` are not), used as-is (never joined onto the course folder), and received live — see [STREAMING.md](STREAMING.md).
  - For a file: this must match the on-disk video filename. If you move/rename a video, update this path.

- `<general><identifier><catalog>start_time</catalog><entry>...` 
  - Session start time as a Unix epoch timestamp in **milliseconds**.

- `<general><identifier><catalog>offset</catalog><entry>...` 
  - Time offset (in milliseconds) applied relative to `start_time` (often `0`).

- `<general><identifier><catalog>title</catalog><entry>...` 
  - A human-readable session title. It labels the run and is the file-name prefix of every artifact (see [Output Folder](#output-folder)).

- `<general><identifier><catalog>space_metadata_file</catalog><entry>...` 
  - Name/path of the config file that provides spatial/environment metadata used by the pipeline.
  - Typically this points to a JSON file located in the Input Folder.


#### Notes

- The root element is `<lom>` with an IEEE LOM XML namespace; keep this structure as shown.
- The engine expects the `identifier/catalog` values above (especially `start_time`, `offset`, `title`, and `space_metadata_file`).

### Config file (space/environment metadata)

The config file referenced by the vmeta field `space_metadata_file` (for example `Iguana.json`) describes **one room**: its room files, the scoring settings, and a few processing choices. Make it with the [Config Builder](#2-config-builder-tool); you rarely need to edit it by hand.

A complete config looks like this:

```json
{
  "MapPath": "Misc-Data/Iguana/Iguana_map.png",
  "point_mapping_path": "Misc-Data/Iguana/Iguana_mapping.txt",
  "entry_polys_path": "Misc-Data/Iguana/Iguana_entry_polygons.txt",
  "Boundary": [[22, 0], [450, 0], [450, 316], [22, 316]],

  "team_size": 4,
  "HESITATION_THRESHOLD": 1.0,
  "HESITATION_THRESHOLD_SECOND": 2.0,
  "pod_sector_angle_degrees": 20.0,

  "enable_transcription": true,
  "drill_end_calls": ["room clear"],
  "transcription_device": "cpu",
  "enable_denoise": false,

  "device": "cpu",
  "streaming_transcription": true
}
```

The room files are required; every other key is optional and falls back to the value shown. Settings not listed here (models, tracker, overlay details) have fixed defaults in the engine (see [Optional engine settings](#optional-engine-settings)).

#### Path resolution

- Room files (`MapPath`, `point_mapping_path`, `entry_polys_path`) are **relative to the config file's folder** (absolute paths work too).
- Model weights (`det_weights`, `pose2d_weights`) are **relative to the repository root**.

#### Field reference

##### Room (the room folder)

| Key | Meaning |
|---|---|
| `MapPath` | The clean room map (`*_map.png`). Everything below is in its pixel coordinates. |
| `point_mapping_path` | Camera-to-map point pairs (`*_mapping.txt`). |
| `entry_polys_path` | Entry zones around the doors (`*_entry_polygons.txt`). |
| `Boundary` | The room outline as `[x, y]` map points (from `*_room_boundary.txt`, written inline). |

##### Scoring

| Key | Default | Meaning |
|---|---|---|
| `team_size` | 4 | Number of team members scored (the first N to enter). |
| `HESITATION_THRESHOLD` | 1.0 | Gap (s) allowed between consecutive entrants before it counts as hesitation. |
| `HESITATION_THRESHOLD_SECOND` | 2.0 | Gap (s) allowed between the 2nd and 3rd entrant (doctrine allows more time there). |
| `pod_sector_angle_degrees` | 20 | Width of each member's sector of fire for the two POD metrics (see [POD establishment & orientation metrics](#pod-establishment--orientation-metrics)). |

The wall metric, entrance vectors and the POD moment have no settings: they adapt to each person and room.

##### Speech and drill end

| Key | Default | Meaning |
|---|---|---|
| `enable_transcription` | true | Transcribe the audio to find the drill-end call (the drill end). |
| `drill_end_calls` | `["room clear"]` | The calls that end the drill, e.g. `["room clear", "all clear"]`. A call counts when all its words are heard in one sentence, in any order; any listed call counts and the earliest one heard ends the drill. |
| `transcription_device` | `cpu` | Device for speech recognition: `cpu`, `cuda` or `mps`. |
| `enable_denoise` | false | Clean noisy audio before transcription. |

More speech keys are in [TRANSCRIPTION.md](TRANSCRIPTION.md#config-keys).

##### Processing

| Key | Default | Meaning |
|---|---|---|
| `device` | `cpu` | Device for detection and pose: `cpu`, `cuda` or `mps`. ONNX/TensorRT files next to the weights are used automatically (see [accelerated runtime artifacts](#optional--accelerated-runtime-artifacts)). |
| `streaming_transcription` | true | Transcribe while the video is processed. `false` transcribes the whole recording first and frees the speech model before the video loop, for testing recorded videos on machines with little memory (see [Constrained machines](#constrained-machines-laptops-and-the-streaming-asr)). Ignored for live streams. |

##### Live streams

`stream_max_wait_sec`, `stream_preroll_sec`, `stream_connect_timeout_sec`, `stream_idle_timeout_sec`, `stream_max_after_drill_end_sec`, `stream_max_after_entry_sec`, `stream_max_duration_sec`, `stream_keep_capture`: waiting for the instructor's start press and the limits that end a session nobody stops. Only used when the vmeta points at a stream. See [Live streams & instructor start/stop](#config-keys).

##### Optional engine settings

Leave these out unless you have a reason; the engine uses the defaults below.

| Key | Default | Meaning |
|---|---|---|
| `det_model`, `det_weights` | `rtmdet-m-person-640`, `models/detect-best-mAP.pth` | Person detector. |
| `pose2d_config`, `pose2d_weights` | `rtmpose-x-halpe26-384x288`, `models/pose.pth` | Pose model. Other backends and sizes (`pose_backend`, `pose_model_size`, ...) are in [MODELS.md](MODELS.md). |
| `box_conf_threshold`, `pose_conf_threshold` | 0.3, 0.3 | Minimum detection and keypoint confidence. |
| `keypoint_indices` | `[15, 16]` | Keypoints (ankles) the tracker places on the map. |
| `boundary_pad_pct` | 0.05 | Margin around the room outline when checking positions. |
| `visual_angle_degrees` | 20 | Width of the gaze cone drawn in the gaze videos. |
| `preserve_audio` | true | Keep the audio in the camera-view videos. |

Older configs may still contain keys for metrics that were removed (`POD`, `pod_groups`, `pod_working_radius`, `pod_capture_threshold_sec`, `pod_time_limits`, `coverage_time_threshold`, `min_threat_interaction_time_sec`, `entry_time_threshold_sec`, `enemy_ids`, `frame_rate`). They are ignored; opening and saving the config in the Config Builder removes them. The older `drill_window_required_words` (`"room,clear"`) is read as one drill-end call, and the Config Builder saves it as `drill_end_calls`.

### Running the engine (backend)

Start the backend engine (XMLRPC server):

```bash
python run_engine.py [options]
```

Once started, the engine listens for **XMLRPC** traffic on the specified port to begin processing.

- GIFT starts a session with `mt_initialize`. For live streams the instructors' tablet buttons then reach the engine as `instructor_start` / `instructor_stop` calls while the session runs (each call is answered on its own thread). See [Live streams & instructor start/stop](#live-streams--instructor-startstop), and [GIFT_API.md](GIFT_API.md) for every call, its parameters and replies.
- One session at a time: a second `mt_initialize` while one is running returns `"busy"`.

#### Arguments

- `-p`, `--port` (int, default: `8000`)
  - Port to run the XMLRPC server on.

- `-f`, `--force_transcode` (flag)
  - Force re-encoding of videos before processing. Can help resolve issues with video format incompatibilities or corruption.

- `-v`, `--verbose` (flag)
  - Enable detailed logging (DEBUG). Without this flag, logging is limited to errors.

#### Examples

```bash
# Run on the default port (8000)
python run_engine.py

# Run on a custom port with verbose logs
python run_engine.py --port 9000 --verbose

# Force transcode before processing
python run_engine.py --force_transcode
```

### Running the local engine (without GIFT)

To run the engine locally for testing:

```bash
python run_engine_local.py <path/to/session.vmeta.xml> [options]
```

#### Required argument

- `vmeta` (positional)
  - Path to the `.vmeta.xml` file describing the session video.

#### Options

- `-f`, `--force_transcode` (flag)
  - Force re-encoding of videos before processing. Can help resolve issues with video format incompatibilities or corruption.

- `-v`, `--verbose` (flag)
  - Enable detailed logging (DEBUG). Without this flag, logging is limited to errors.

- `-o`, `--output_path` (str, default: `output/`)
  - This run's output folder — all artifacts (incl. `RunInfo.json`) are written flat into it. Give each run its own folder (e.g. `output/run1/`) so they sit as siblings under one parent for Compare.

- `--control-port` (int, live streams only)
  - Wait for instructor start/stop presses sent to this port (with `tools/stream_sim/instructor.py`) instead of starting at once. Without it, a live stream is analyzed as soon as it arrives.

#### Notes

- For legal reasons, example `.vmeta.xml` files are not included in the repository.
- The terminal shows one progress line (frames, video time, speed; for a stream, how far
  processing is behind live) and short milestones above it: first entry, drill end,
  drill window, then the final scores.
- Outputs (videos/logs/metrics) are written to `--output_path` (default: `output/`).
- For a live stream, point the vmeta location at the stream URL; see
  [STREAMING.md](STREAMING.md) for how to try it with a recorded video.

#### Constrained machines (laptops) and the streaming ASR

On memory-constrained machines (e.g. a MacBook Air), the streaming drill-end
transcription runs at the moment of peak load — pose models on GPU, the ~2.4 GB
Parakeet model, and the optional denoiser all live at once — and the per-chunk
ffmpeg audio extraction can fail under that pressure. Symptom: the transcript
stops after the first ~8 s chunk, the drill end is never matched, and
window-dependent scores (e.g. `STAY_ALONG_WALL`) shift because the window fell
back to the video end. Note the vision metrics themselves are deterministic
across machines — only this audio path is load-sensitive.

The engine defends against it: the reader probes the true audio duration up
front (so a mid-stream failure is never mistaken for end-of-audio), retries a
failed extraction once, logs an ERROR (visible without `--verbose`), and
records the truncation in `{base}_DrillWindow.json`'s `decision_reason`
(e.g. `...; audio_read_failed_at_25.1s_of_45.0s_audio`). If a run still ends
with a truncated transcript: check that reason field, re-run with nothing else
open (one video at a time), or set the drill end manually in the Analysis
Viewer — all window-dependent metrics recompute from caches.

For static-video testing on such machines, set `"streaming_transcription":
false` in the room config: the whole audio pipeline (one ffmpeg extraction,
optional denoise, one transcription pass) then runs BEFORE the vision loop and
the ASR model is released first, so nothing audio-related competes at peak
load. Streaming (`true`, the default) remains the live-stream-shaped path and
the main objective — see [TRANSCRIPTION.md](TRANSCRIPTION.md).

#### Examples

```bash
# Basic run
python run_engine_local.py input/test.vmeta.xml

# Verbose logs
python run_engine_local.py input/test.vmeta.xml --verbose

# Force transcode and write this run's outputs into its own folder
python run_engine_local.py input/test.vmeta.xml --force_transcode --output_path ./output/run1/

# Live stream, started and stopped by hand (see the next section)
python run_engine_local.py input/stream-run1.vmeta.xml -o output/run1_live --control-port 8765
```

### Live streams & instructor start/stop

A vmeta whose `location` is a stream URL (e.g. GIFT's `udp://127.0.0.1:1234?pkt_size=1316`) is analyzed **live**, and the instructors start and stop the analysis from their tablets through GIFT.

#### How a session runs (in plain English)

1. **GIFT calls `mt_initialize`.** The engine loads its models and listens to every stream of the session, but analyzes nothing yet. It can wait like this for hours at almost no cost.
2. **An instructor presses start.** The analysis begins, including the last 10 s before the press, so an entry right at the press is not missed. Every camera of the session starts together.
3. **More instructors can join.** Anyone may press start to observe the same drill; it stays one session.
4. **Every instructor who pressed start presses stop.** The analysis ends at the last of these stops, using the video that had arrived when that press reached the engine. A stop from someone who never pressed start, or a repeated press, is recorded but changes nothing.
5. **The results are computed** and `mt_initialize` returns `"ready"`.

#### Where the drill ends

- **"Room clear" heard:** the first call is the drill end. The metrics are computed there, exactly as if processing had stopped at that frame.
- **Processing goes on after the call** until the last stop. This lets the instructor move the drill end later (or earlier) in the Analysis Viewer, and later "room clear" calls are offered as alternative ends.
- **No call heard:** the drill ends at the **reference instructor's** stop press and is marked *uncertain*. By default the reference is the instructor who pressed start first, and the Analysis Viewer can choose another.

#### If nobody presses a button

| Situation | What happens |
|---|---|
| Nobody presses start within `stream_max_wait_sec` (4 h) | session cancelled, no results (`"cancelled"`) |
| Nobody presses stop, "room clear" was heard | ends `stream_max_after_drill_end_sec` (120 s) after the call |
| Nobody presses stop, no "room clear" | ends `stream_max_after_entry_sec` (600 s) after the first entry |
| The stream stops arriving | ends after `stream_idle_timeout_sec` (15 s) of silence |
| Very long session | ends after `stream_max_duration_sec` (1 h) of stream |
| GIFT calls `end_session()` | before the start: cancelled; after it: ends now, with results |

#### Config keys

Put these as **top-level keys in the room config JSON** (the file the vmeta's `space_metadata_file` points to, e.g. `config.json`). All are optional; a missing key uses the default. The Config Builder has them under *Advanced → Live stream*.

```json
{
  "stream_max_wait_sec": 14400,
  "stream_preroll_sec": 10,
  "stream_connect_timeout_sec": 120,
  "stream_idle_timeout_sec": 15,
  "stream_max_after_drill_end_sec": 120,
  "stream_max_after_entry_sec": 600,
  "stream_max_duration_sec": 3600
}
```

| Key | Default | Meaning |
|---|---|---|
| `stream_max_wait_sec` | 14400 | How long to wait for the first start press before cancelling. |
| `stream_preroll_sec` | 10 | Seconds of video kept from before the first start press. |
| `stream_connect_timeout_sec` | 120 | After the start press, how long to wait for the stream's video to arrive. |
| `stream_idle_timeout_sec` | 15 | No data for this long means the stream has ended. |
| `stream_max_after_drill_end_sec` | 120 | With no stop press: how long to keep processing after "room clear". |
| `stream_max_after_entry_sec` | 600 | With no stop press and no "room clear": how long after the first entry. |
| `stream_max_duration_sec` | 3600 | Upper limit on the analyzed stream time. |

Network and repair knobs (`stream_frame_rate`, `calibration_frame_size`, `stream_input_options`, `stream_keep_capture`, …) are listed in [STREAMING.md](STREAMING.md#config-keys-room-json-all-optional).

#### Try it without GIFT

Copy a session vmeta (e.g. `input/run1.vmeta.xml` to `input/stream-run1.vmeta.xml`) and set its `<location>` to `udp://127.0.0.1:1234?pkt_size=1316`. Then:

```bash
# terminal 1: the engine, armed and waiting for presses on port 8765
python run_engine_local.py input/stream-run1.vmeta.xml -o output/run1_live --control-port 8765

# terminal 2: send a recorded video as a live stream (the way GIFT does)
ffmpeg -re -i input/Videos/Iguana/3-TrimmedV2.mp4 -map 0:v:0 -map 0:a:0 \
  -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 128k \
  -f mpegts "udp://127.0.0.1:1234?pkt_size=1316"

# terminal 3: the instructor buttons
python tools/stream_sim/instructor.py start alice --port 8765
python tools/stream_sim/instructor.py status --port 8765
python tools/stream_sim/instructor.py stop alice --port 8765
```

Or script all of it in one command (presses in seconds after the video starts):

```bash
python tools/stream_sim/run_scenario.py --name two_instructors --out output/stream_sim \
  --source input/Videos/Iguana/3-TrimmedV2.mp4 --vmeta input/run1.vmeta.xml \
  --press "12:start:alice,14:start:bob,36:stop:alice,41:stop:bob"
```

#### What you get

Everything a recorded video produces, plus:

- `{title}.mp4`: the analyzed stream as a normal video; the artifact videos run to the last analyzed frame.
- `session_control` in `{title}_Analysis.json`: every press, the frame it marks, its effect, and why the session ended.
- `{title}_StreamReport.json` / `{title}_StreamCapture.ts`: what arrived and how it was repaired, and the raw received stream.
- `{title}_TrackerOutput_AfterDrillEnd.json` / `{title}_PositionCache_AfterDrillEnd.txt`: the frames after the drill end, used only when the end is moved later in the viewer.

See [STREAMING.md](STREAMING.md) for how streams are received and repaired, and [GIFT_API.md](GIFT_API.md) for the exact calls GIFT makes.

## POD establishment & orientation metrics

When the team enters the room and takes up its first collective hold, that moment is treated as the **point-of-dominance (POD) establishment**. The engine detects it automatically, estimates each member's **muzzle direction** from the pose skeleton, and scores two metrics at that single frame:

- **`POD_SECTOR_COVERAGE`** — the union of every member's sector-of-fire triangle (apex at the member, opening along the muzzle bearing, apex angle `pod_sector_angle_degrees`), intersected with the room polygon, divided by the room area. *"How much of the room does the team cover?"*
- **`POD_MUTUAL_FACING`** — `1 − violators / team_size`, where a violator is a member whose sector of fire contains at least one teammate. *"Is anyone covering their own team?"* Each violating pair raises a "teammate in sector of fire" flag.

Both report `-1` (and the run is marked **uncertain**) when no collective pause is found or fewer than two members have reliable orientations at the detected frame — the instructor can then set the frame manually in the Analysis Viewer.

### How it works (in plain English)

- **Pause detection** is parameter-free: per-member map speed is measured as net displacement over 0.5 s (so shuffling in place doesn't count as movement), the team-max speed distribution is split with Otsu's method, and the first sustained everyone-slow interval after the last member enters is the POD. A speed-contrast gate refuses to "find" a pause in runs where the team never actually stops.
- **Body facing** comes from paired same-height keypoints (shoulders, hips, heel→toe) projected through the floor homography and differenced — the pairing cancels the height parallax, which makes the body bearing fully camera-angle invariant. Left/right keypoint labels resolve which way is forward.
- **Muzzle direction** fuses four arm cues (wrist↔wrist grip axis signed by chest distance, both forearms, chest→hands). This cue set was chosen empirically over a "fully camera-invariant" wrist-only variant: A/B on two opposite-corner camera mounts showed the fusion is more accurate and far more stable frame-to-frame. A fused estimate pointing behind the shooter is discarded for the body facing.
- **Supported camera envelope**: elevated room-corner/wall mounts (≈3 m and up — the standard GIFT room setup), validated on two near-opposite-corner POVs. Body facing is POV-invariant regardless of mount; `test_orientation_invariance.py` (768 synthetic camera/map/facing combinations) locks these guarantees.

### Run artifacts

| File | What it is |
| --- | --- |
| `{base}_PodOrientation.json` | POD frame, member bearings, both scores, flagged pairs, sector geometry (`schema_version` stamped) |
| `{base}_OrientationCache.txt` | Per-frame smoothed body/muzzle bearings per track (lets the viewer recompute POD at any frame with no video/pose model) |
| `{base}_POD_Sectors.png` | Map render of the sectors, bearings, and both scores at the POD frame |
| `{base}_POD_CameraFrame.png` | The camera frame at POD establishment (with tracking overlays) |
| `{base}_Tracking_Map.mp4` | The map video additionally shows each member's live orientation arrow |

### Replay from caches (no video / pose model)

```bash
# Recompute POD + artifacts for an existing run folder (e.g. after changing the sector angle)
python -m src.orientation output/output1 --sector-angle 25
```

### Instructor adjustments in the Analysis Viewer

All adjustments live in the flag list (each info flag row carries its action) and are stored in a sidecar `{base}_AnalysisOverrides.json` next to the engine's Analysis.json — the engine output itself is never modified, and every adjustment recomputes the affected scores live from the run caches:

- **POD establishment** — *Adjust* (or *Set…* on uncertain runs) enters a drag/tap marker mode on the timeline against the original video; confirming recomputes sectors and both POD scores at the chosen frame.
- **Drill end** — *Adjust* moves the drill-end mark, earlier or later (processing continues past the detected end); every window-dependent metric (entry metrics, wall, POD) recomputes, with validation (end must be after start) and an explicit warning when the new end invalidates the established POD. While adjusting, the mark snaps to instructor stop presses and other "room clear" calls.
- **Other "room clear" calls** — each later call heard appears as an info flag (and a hollow diamond on the timeline) with *Use as end*.
- **Instructors (live streams)** — the *Instructors* list shows each instructor's start/stop presses (click to seek; repeated or uncounted presses are dashed) with a checkbox to show/hide their markers on the timeline's *Instructors* lane. *End here* sets the drill end to that instructor's stop. The *reference* choice says whose stop ends a drill in which no "room clear" was heard; changing it moves such an end to that instructor's stop (*Reset* returns to the instructor who pressed start first).
- **Flag deletion** — any violation flag can be deleted into a restorable bin; the owning metric's score is re-derived with that violation ignored (each metric has its own ignore semantics), and restoring reverts it.
