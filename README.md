# GIFT Multimodal EAE

The External Assessment Engine (EAE) scores a team's room entry from video. It tracks
each person, places them on a map of the room, finds the drill end from speech ("room
clear"), and scores six entry metrics. GIFT drives it over XML-RPC; it also runs on its
own for testing. Detection (RTMDet-m) and pose (RTMPose-x, Halpe-26) run from the in-repo
[`libs/giftpose/`](libs/giftpose/) library: PyTorch, numpy and OpenCV, no OpenMMLab at
runtime.

| Document | For |
|---|---|
| **README.md** (this file) | Install, map a room, run the engine, view the results, the metrics |
| [GIFT_API.md](GIFT_API.md) | GIFT developers: the XML-RPC calls, their parameters and replies |
| [STREAMING.md](STREAMING.md) | Live streams: instructor start/stop, limits, settings, testing with a recorded video |
| [TRANSCRIPTION.md](TRANSCRIPTION.md) | Speech recognition and how the drill end is found |
| [MODELS.md](MODELS.md) | The pose model backends and sizes |

## Contents

- [Installation](#installation)
- [The setup pipeline](#the-setup-pipeline)
- [1. Map Markers](#1-map-markers)
- [2. Config Builder](#2-config-builder)
- [3. Running the engine](#3-running-the-engine)
- [4. Analysis Viewer](#4-analysis-viewer)
- [Metrics](#metrics)

## Installation

Needs a recent Conda (Anaconda, Miniconda or Miniforge, 24.x or later).

```bash
git clone https://github.com/Surya-Rayala/GIFT-Multimodal-EAE-ECR.git
cd GIFT-Multimodal-EAE-ECR
conda env create --file environment.yml            # macOS / Linux
conda env create --file environment.windows.yml    # Windows
conda activate gift-meae
pip install --no-deps denoiser==0.1.5              # optional: only for enable_denoise
```

If `Solving environment` hangs, switch to the libmamba solver:

```bash
conda install -n base conda-libmamba-solver -y
conda config --set solver libmamba
```

**Model weights.** Put the fine-tuned `models/detect-best-mAP.pth` (detector) and
`models/pose.pth` (pose) into `models/`. They are not in the repository. Training
checkpoints load as they are.

**Hugging Face token.** Speech recognition downloads NVIDIA Parakeet (~2.4 GB) from
Hugging Face on the first run. Create a token with read scope at
<https://huggingface.co/settings/tokens>, then store it once:

```bash
hf auth login     # paste the hf_... token
python -c "from huggingface_hub import HfApi; print(HfApi().whoami())"   # check
```

**What the repository holds.** Source only. `input/` and `output/` ship empty,
`models/` holds no weights, and the desktop apps build their `node_modules/`, `dist/`
and `.build/` on first launch.

### NVIDIA GPUs (CUDA)

The environment's PyTorch is not always a CUDA build. Check:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda)"
```

If it prints `False` or `None`, install the CUDA build of the pinned versions (torch
2.8.0, torchvision 0.23.0, torchaudio 2.8.0; another version breaks torchvision). Pick
the wheel from your CUDA Toolkit version (`nvcc --version`; install the toolkit from
<https://developer.nvidia.com/cuda-downloads> if `nvcc` is missing): 12.6 -> `cu126`,
12.8 -> `cu128`, 12.9 or newer -> `cu129`. Use `nvcc`, not `nvidia-smi`: `nvidia-smi` shows
the highest CUDA the driver supports, which the wheel must not exceed.

```bash
pip uninstall -y torch torchvision torchaudio
pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu129
```

For the ONNX-CUDA backend, `pip install --force-reinstall onnxruntime-gpu`. For TensorRT,
install `tensorrt` for your CUDA version
([NVIDIA's guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/installing-tensorrt/install-pip.html)).

### Faster backends (optional)

The engine runs straight from the `.pth` weights. Exported models run faster:

```bash
python -m libs.giftpose.export.onnx_export                              # ONNX
python -m libs.giftpose.export.torchscript_export --device cuda --verify  # TorchScript (cpu / mps / cuda)
python -m libs.giftpose.export.trt_build --no-fp16                      # TensorRT, NVIDIA only
```

Build TensorRT engines in fp32 (`--no-fp16`): fp16 has produced worse detections and
poses with these models (fp16 on TensorRT 10.12+ also needs
`pip install onnxconverter-common`). The engine picks the fastest backend present for its device:

| `device` | Order |
|---|---|
| `cuda` | TensorRT -> ONNX (CUDA) -> TorchScript -> PyTorch |
| `cpu` | ONNX (CPU) -> TorchScript -> PyTorch |
| `mps` | TorchScript (MPS) -> PyTorch |

To see which one it picks (use your device instead of `mps`):

```bash
python -c "import sys; from libs.giftpose.runtime.autoselect import select_backend; print(type(select_backend('models/detect-best-mAP.pth', 'models/pose.pth', device=sys.argv[1])).__name__)" mps
```

## The setup pipeline

Run the tools in this order; each one feeds the next.

1. **[Map Markers](#1-map-markers)** (`python -m src.utils.map_markers`): place the room's
   floor markers on the map from tape measurements.
2. **[Config Builder](#2-config-builder)** (`python -m src.utils.config_builder`): map
   the room (camera points, entry zones, outline) and save its config.
3. **[Run the engine](#3-running-the-engine)** (`run_engine.py` for GIFT,
   `run_engine_local.py` on its own).
4. **[Analysis Viewer](#4-analysis-viewer)** (`python -m src.utils.analysis_viewer`):
   view and compare the results, and make instructor adjustments.

The three desktop apps are Tauri + Vue windows with a Python sidecar. **Node.js installs
itself:** each app uses a system Node 20+ if there is one, otherwise it downloads a
portable Node into `~/.cache/gift-meae/node/`. The first launch takes a minute; later
launches start in seconds.

## 1. Map Markers

Places the room's floor markers on the map from tape measurements. The marked map it
saves is the map to pick points on in the Config Builder, where clicks snap to the
markers.

```bash
conda activate gift-meae
python -m src.utils.map_markers
python -m src.utils.map_markers --project-dir input   # start with the save folder filled in
```

### Workflow

1) **Setup**: **New marker set** with the clean map (the floor plan without markers), or **Open saved** to change one. Choose the unit you measured in (ft-in, m, cm or mm): new lengths start in it.

2) **Walls**: click one end of a wall, then the other; clicks snap to the map's corners and lines. Type the real length of the walls you know: they set the map scale. With two or more lengths, each wall shows how far its map length is from the typed one (a big difference means a typo or the wrong wall). Trace every wall a marker was measured from, with or without a length. Tick **The map is stretched** if the plan is scaled differently across and down (needs lengths of walls in both directions).

3) **Markers**: click the map near a marker. The two nearest walls become **A** and **B**: type the marker's distance to each. Dashed lines show each measurement, and the marker lands where they meet. To measure from something else, click the letter, then the wall, corner or earlier marker on the map. Add a third measurement (**C**) to check the others. Enter adds the marker; click a marker to change it.

4) **Save**: choose the folder and a name, then **Save**. Existing files are replaced only after you confirm.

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

## 2. Config Builder

The engine places the people it sees in the **camera video** onto a **top-down map** of
the room. The Config Builder teaches it how: matching points between the camera view and
the map, the door regions where entries are detected, and the room's outline. It saves
these as the room's files and writes the room's config (scoring, speech and processing
settings). Seven steps, with help on each.

```bash
conda activate gift-meae
python -m src.utils.config_builder
python -m src.utils.config_builder --project-dir input   # start with the save folder filled in
```

### Workflow

1) **Setup**: **New config**, or **Open existing** to change one. Choose the save folder (usually your input folder, next to the vmeta files) and a file name such as `Iguana.json`.

2) **Room**: two ways in:
   - **Use a saved room**: choose its room folder; the maps, camera view and all points fill in. If the folder holds several rooms, pick one by name.
   - **Map a new room**: choose the **clean map** (no markers; the engine draws on it), the **map to pick points on** (the same map with markers, e.g. the `<name>_markers.png` from Map Markers; must be the same size), and the **camera view** (a video and frame, or a frame image).

   Every room has a **name** and a **room folder** (default: the config's save folder). The preview draws the outline (green), entry zones (blue) and camera points on the map.

3) **Map**: three tabs:
   - **Camera points**: click a spot on the camera view, then the same spot on the map. 4 or more well-spread pairs on the floor. On a `*_markers.png` map, map clicks snap to the nearest marker (blue ring).
   - **Entry zones**: click around each door region, then **Confirm zone**.
   - **Room outline**: click the room's corners in order, then confirm.

   Points loaded from a saved room or an older config show here and can be dragged, deleted or redone. Each canvas pans (drag) and zooms (Ctrl + scroll).

4) **Scoring**: team size, the two hesitation gaps (1 s; 2 s between the 2nd and 3rd entrant), and the sector-of-fire width (20°).

5) **Speech**: find the drill end from speech, the **drill-end calls** (one per line: add one for each way your teams say it, e.g. "room clear", "all clear"), where speech recognition runs, and noise cleanup.

6) **Processing**: where the video models run (`cpu` / `cuda` / `mps`), whether speech is transcribed alongside the video, and the **Live streams** limits (used only when the vmeta points at a stream URL; the defaults suit GIFT sessions).

7) **Save**: lists anything that needs fixing, every value (changed ones are marked), each room file (**new**, **replaced** or **up to date**) and the exact JSON. **Save** writes the room files that changed, then the config. Existing files are replaced only after you confirm.

Saving needs a room name and folder, the clean map, 4+ camera point pairs, 1+ entry zone,
a room outline of 3+ points, and the save folder and file name.

The config stores room files inside its own folder as relative paths, so the whole input
folder can be moved or copied; files elsewhere are stored as absolute paths. A
`_comments` entry explains each key in plain English.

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

### Opening an older config

Keys the engine no longer uses (e.g. `POD`, `pod_time_limits`, `coverage_time_threshold`) and keys equal to the built-in default (e.g. `det_model`, `keypoint_indices`) are left out. `drill_window_required_words` becomes `drill_end_calls`. Other keys the engine still reads are kept as they are. Setup and Save list what was left out and what was kept.

The room comes from the config's files: its map, points and stored outline. The room name and folder start as those of its mapping file (e.g. `project` for `project_mapping.txt`); give the room a proper name and Save writes it as a room folder. Re-saving gives the engine the same settings as the original.

## 3. Running the engine

### Inputs

A typical input folder:

```
input/
  session1.vmeta.xml       # one per video or camera
  Iguana.json              # the room config (Config Builder)
  videos/...               # the videos the vmetas point to
  Misc-Data/Iguana/        # the room folder (Config Builder)
```

Paths in a vmeta are relative to the vmeta's folder; paths in a config are relative to
the config's folder. Paths are case-sensitive on most systems. Example vmetas are not
included in the repository.

#### The vmeta file

A `.vmeta.xml` describes one video (IEEE LOM XML):

```xml
<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<lom xmlns="http://ltsc.ieee.org/xsd/LOM">
    <technical>
        <location>videos/Scenario 1/SQ19-2.mp4</location>
    </technical>
    <general>
        <identifier><catalog>start_time</catalog><entry>1631202028000</entry></identifier>
        <identifier><catalog>offset</catalog><entry>0</entry></identifier>
        <identifier><catalog>title</catalog><entry>Test_Video</entry></identifier>
        <identifier><catalog>space_metadata_file</catalog><entry>Iguana.json</entry></identifier>
        <identifier><catalog>role</catalog><entry>trainee</entry></identifier>
    </general>
</lom>
```

| Field | Meaning |
|---|---|
| `location` | The video file, or a live stream URL (`udp://...`, `rtsp://...`; see [STREAMING.md](STREAMING.md)). Required. |
| `start_time` | Session start, epoch milliseconds. Required. Returned with every score. |
| `space_metadata_file` | The room config. Required. |
| `title` | Names the run and every output file. Default: the video's file name (for a stream, the vmeta's file name without GIFT's `stream-` prefix). |
| `role` | `trainee` (default) or `expert`. Expert runs are marked as references in Compare. |
| `offset` | GIFT's playback offset; the engine does not use it. |

#### The config file

The config the vmeta's `space_metadata_file` names describes **one room**: its room
files, the scoring settings and a few processing choices. Make it with the
[Config Builder](#2-config-builder); you rarely need to edit it by hand.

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

The room files are required; every other key is optional and falls back to the value
shown. Room files are relative to the config's folder; model weights are relative to the
repository root.

| Key | Default | Meaning |
|---|---|---|
| `MapPath` | | The clean room map (`*_map.png`). Every point below is in its pixels. |
| `point_mapping_path` | | Camera-to-map point pairs (`*_mapping.txt`). |
| `entry_polys_path` | | Entry zones around the doors (`*_entry_polygons.txt`). |
| `Boundary` | | The room outline as `[x, y]` map points. |
| `team_size` | 4 | Team members scored: the N people tracked longest after coming through a door. |
| `HESITATION_THRESHOLD` | 1.0 | Gap (s) allowed between consecutive entrants. |
| `HESITATION_THRESHOLD_SECOND` | 2.0 | Gap (s) allowed between the 2nd and 3rd entrant. |
| `pod_sector_angle_degrees` | 20 | Width of each member's sector of fire ([POD metrics](#pod-establishment-and-orientation)). |
| `enable_transcription` | true | Transcribe the audio to find the drill end. |
| `drill_end_calls` | `["room clear"]` | The calls that end the drill. A call counts when all its words are heard in one sentence, in any order; the earliest call heard ends the drill. |
| `transcription_device` | `cpu` | Device for speech recognition: `cpu`, `cuda` or `mps`. |
| `enable_denoise` | false | Clean noisy audio before speech recognition. |
| `device` | `cpu` | Device for detection and pose: `cpu`, `cuda` or `mps`. |
| `streaming_transcription` | true | Transcribe while the video is processed. `false` transcribes first, for machines with little memory ([details](TRANSCRIPTION.md#machines-with-little-memory)). |

More keys, all optional:

- **Live streams** (`stream_max_wait_sec`, `stream_preroll_sec`, ...): [STREAMING.md](STREAMING.md#settings).
- **Speech** (chunk sizes, grace tail, ...): [TRANSCRIPTION.md](TRANSCRIPTION.md#settings).
- **Pose backends** (`pose_backend`, `pose_model_size`, ...): [MODELS.md](MODELS.md).
- **Engine settings**, best left out:

  | Key | Default | Meaning |
  |---|---|---|
  | `det_model`, `det_weights` | `rtmdet-m-person-640`, `models/detect-best-mAP.pth` | Person detector. |
  | `pose2d_config`, `pose2d_weights` | `rtmpose-x-halpe26-384x288`, `models/pose.pth` | Pose model. |
  | `box_conf_threshold`, `pose_conf_threshold` | 0.3, 0.3 | Minimum detection and keypoint confidence. |
  | `keypoint_indices` | `[15, 16]` | Keypoints (ankles) placed on the map. |
  | `boundary_pad_pct` | 0.05 | Margin around the room outline when checking positions. |
  | `visual_angle_degrees` | 20 | Width of the gaze cone in the gaze videos. |
  | `preserve_audio` | true | Keep the audio in the camera-view videos. |
  | `enabled_visualizations` | all four | Which overlay videos to make. |

Keys of removed metrics in older configs (`POD`, `pod_groups`, `pod_time_limits`,
`coverage_time_threshold`, `enemy_ids`, `frame_rate`, ...) are ignored; the Config
Builder removes them on save. The older `drill_window_required_words` (`"room,clear"`)
reads as one drill-end call.

### With GIFT: `run_engine.py`

```bash
python run_engine.py                  # XML-RPC server on localhost:8000
python run_engine.py --port 9000 --verbose
```

| Option | Meaning |
|---|---|
| `-p`, `--port` | Port (default 8000). |
| `-f`, `--force_transcode` | Re-encode videos before processing; helps with odd formats or corrupt files. |
| `-v`, `--verbose` | Debug logging. Without it only errors are logged. |

GIFT calls `mt_initialize` with the session's vmetas and an output folder, then reads the
scores with `get_assessment`. The calls are in [GIFT_API.md](GIFT_API.md).

### On its own: `run_engine_local.py`

```bash
python run_engine_local.py input/session1.vmeta.xml -o output/run1
```

| Option | Meaning |
|---|---|
| `vmeta` | The `.vmeta.xml` to process. |
| `-o`, `--output_path` | The run's folder (default `output/`). Give each run its own folder, side by side, so Compare finds them. |
| `-f`, `--force_transcode` | Re-encode the video before processing. |
| `-v`, `--verbose` | Debug logging. |
| `--control-port` | Live streams: wait for instructor presses on this port instead of starting at once ([STREAMING.md](STREAMING.md)). |

The terminal shows one progress line and the milestones: first entry, drill end, drill
window, then the scores.

### Live streams

A vmeta whose `location` is a stream URL (GIFT's `udp://127.0.0.1:1234?pkt_size=1316`, a
GoPro feed, ...) is analyzed live. The engine waits, armed, until an instructor presses
**start**, includes the 10 s before the press, and analyzes until every instructor who
pressed start has pressed **stop**. Scoring is the same as for a recorded video.
[STREAMING.md](STREAMING.md) has the rules, limits, settings and how to try it with a
recorded video.

### Output files

Every file goes straight into the run's output folder, named from the vmeta **title**.
The title is made filesystem-safe (`Iguana Run 3: A/B` -> `Iguana_Run_3_A_B`); a second
vmeta with the same title in the same folder gets `_2`. Running again into the same
folder replaces that title's files, except the instructor adjustments.

| File | What it is |
|---|---|
| `{title}_Analysis.json` | Everything the Analysis Viewer shows: scores with details, flags, timeline, people, drill window, file paths. |
| `{title}_Metrics.csv` | The six scores (`metric_name,score`). |
| `{title}_Tracking_Overlays.mp4` | The camera video with each person's track and skeleton. |
| `{title}_Tracking_Map.mp4` | The tracks on the map, with each member's facing. |
| `{title}_Gaze_Triangles.mp4` | The camera video with each person's gaze cone. |
| `{title}_Gaze_MapCleared.mp4` | Gaze coverage on the map. |
| `{title}_Transcription.json` | What was said, with word times. |
| `{title}_DrillWindow.json` | The drill start and end, how they were found, and the other calls heard. |
| `{title}_PodOrientation.json`, `_POD_Sectors.png`, `_POD_CameraFrame.png` | The [POD](#pod-establishment-and-orientation) moment: data, map snapshot, camera frame. |
| `{title}_AnalysisOverrides.json` | Instructor adjustments from the Analysis Viewer. The engine's files are never changed. |
| `RunInfo.json`, `EmptyMap.png` | The run's manifest (title, role) and the clean map, for the Analysis Viewer. |
| `{title}_TrackerOutput.json`, `_PositionCache.txt`, `_GazeCache.txt`, `_OrientationCache.txt`, `_RunMetadata.json` | Caches: the Analysis Viewer recomputes scores from them without the video. |

Live streams add a few files ([STREAMING.md](STREAMING.md#output-files)).
`enable_denoise` adds `{title}_denoised.wav`; the `pose3d` backend adds
`{title}_Pose3D_Skeletons.mp4`.

## 4. Analysis Viewer

Shows a run's videos, map, timeline, flags and scores, compares it with another run, and
records instructor adjustments.

```bash
conda activate gift-meae
python -m src.utils.analysis_viewer                  # then Open... a run folder
python -m src.utils.analysis_viewer output/run1      # open a run folder at start
```

**Compare** swaps the video for a side-by-side view: pick another run from the same
output folder (expert runs are marked) and a metric, and see both scores, the saved
visualizations and a plain-English summary. Grading is relative to the chosen
reference, because what counts as good varies from room to room.

### Instructor adjustments

Adjustments are saved to `{title}_AnalysisOverrides.json` (they survive a reload, and
*Reset* undoes each one), and every score they affect is recomputed from the caches at once:

- **Flags**: delete a wrong flag into a bin; its metric is re-scored without it.
  Restoring it reverts the score.
- **Drill end**: *Adjust* moves the end earlier or later (processing went on past it).
  Every metric that depends on the drill window is recomputed. While adjusting, the mark
  snaps to instructor stop presses and other "room clear" calls.
- **Other "room clear" calls**: each later call appears as a flag (and a hollow diamond
  on the timeline) with *Use as end*.
- **POD**: *Adjust* (or *Set...* when none was found) picks the POD frame on the
  timeline; the sectors and both POD scores are recomputed.
- **Instructors** (live streams): the *Instructors* list shows each instructor's
  presses; click one to seek. *End here* sets the drill end to that instructor's stop.
  The *reference* instructor decides where a drill with no "room clear" ends; only an
  instructor who pressed stop can be chosen.

### Host it on the network

Instead of the desktop window, serve the viewer from the machine with the output
folders, so people open sessions from their own laptops or tablets:

```bash
python -m src.utils.analysis_viewer --serve --outputs-root /path/to/output
# options: --host (default 0.0.0.0), --port (default 8000), --rebuild (force a UI rebuild)
```

It prints the address to share. Open a session by adding its folder path on the host:

```
http://<host-ip>:8000/analysis/?run=/path/to/output/run1     # the session
http://<host-ip>:8000/compare/?run=/path/to/output/run1      # straight to Compare
```

- `?run=` is the run folder (or its `_Analysis.json`) **on the host**, as an absolute
  path. Without it the app opens empty. Each browser tab is independent, so several
  people can view different sessions at once.
- `--outputs-root` limits which sessions can be opened (others get `403 Forbidden`);
  the videos and images a session references are still served. **Without it, any run
  folder the host user can read can be opened.**
- There is no login: anyone who can reach the address can view the sessions. Use a
  trusted network.
- The engine (`run_engine.py`) also defaults to port 8000: on the same machine, give one
  of them another port.
- Check from another device: `http://<host-ip>:8000/api/health` returns
  `{"ok": true, ...}`. If it can't connect, check that both are on the same network,
  the host's firewall allows the port, and the Wi-Fi doesn't isolate clients (common on
  guest networks).

## Metrics

Each run is scored from 0 to 1 (higher is better) on the team's `team_size` entrants,
over the drill window: from the first entry to the drill end. `-1` means a metric could
not be scored.

| Metric | Scores | Not scorable |
|---|---|---|
| `ENTRANCE_VECTORS` | Share of consecutive entrants (through the same door) who go the opposite way from the one before, judged from their first 2 s inside. | `-1`: fewer than 2 entrants |
| `ENTRANCE_HESITATION` | The gap between consecutive entrants: 1 within `HESITATION_THRESHOLD` (`_SECOND` between the 2nd and 3rd), falling off beyond it; averaged. | `-1`: fewer than 2 entrants |
| `TOTAL_TIME_OF_ENTRY` | Time from the first to the last entrant: 1 within the sum of the allowed gaps, falling off beyond it. | `0`: fewer than 2 entrants |
| `STAY_ALONG_WALL` | Share of the time each entrant stays within one upper-arm length (shoulder to elbow) of a wall, from the video start to the drill end; averaged. | `0`: no entrant could be scored |
| `POD_SECTOR_COVERAGE` | Share of the room the team's sectors of fire cover at the POD. | `-1`: see below |
| `POD_MUTUAL_FACING` | Share of the team with no teammate in its sector of fire at the POD. | `-1`: see below |

### POD establishment and orientation

The **point of dominance (POD)** is the team's first collective hold after everyone has
entered. The engine finds it, estimates each member's muzzle direction from the pose,
and scores two metrics at that frame:

- **`POD_SECTOR_COVERAGE`**: the union of the members' sectors of fire (a triangle from
  each member along the muzzle direction, `pod_sector_angle_degrees` wide), clipped to
  the room, divided by the room's area. *How much of the room does the team cover?*
- **`POD_MUTUAL_FACING`**: `1 - violators / team_size`, where a violator has a teammate
  in its sector of fire. Each such pair raises a "teammate in sector of fire" flag.
  *Is anyone covering their own team?*

Both are `-1`, and the run is marked uncertain, when no collective pause is found or
fewer than two members have a reliable facing at that frame. The instructor can then
set the POD in the Analysis Viewer.

How it works:

- **The pause** needs no settings: each member's speed is the net movement over 0.5 s
  (shuffling in place is not movement), the team's speeds are split into moving and
  still (Otsu's method), and the POD is the first sustained everyone-still stretch
  after the last member enters. A team that never really stops gets no POD.
- **Body facing** comes from left/right keypoint pairs at the same height (shoulders,
  hips, heel to toe) projected onto the floor, which cancels the camera angle.
- **Muzzle direction** combines four arm cues (the grip axis between the wrists, both
  forearms, chest to hands). It proved more accurate and steadier than wrists alone on
  two opposite corner cameras.
- **Cameras**: elevated corner or wall mounts (about 3 m and up, the standard GIFT
  room), validated on two near-opposite corners. `test_orientation_invariance.py`
  checks 768 synthetic camera, map and facing combinations.

Recompute the POD for a finished run, e.g. with another sector width (no video or pose
model needed):

```bash
python -m src.orientation output/run1 --sector-angle 25
```
