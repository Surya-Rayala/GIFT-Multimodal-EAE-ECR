"""The settings the Config Builder writes: one table, read by the API and the UI.

Everything else the engine needs has a built-in default
(``src.utils.config.ENGINE_DEFAULTS``), so a room config holds only the room
files below plus these fields.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List

# The config's room keys. They point at the room's files (made in the Room
# and Map steps, saved as <name>_* in the room folder); the outline is also
# stored inline as "Boundary": [[x, y], ...].
ROOM_FIELDS: List[Dict[str, Any]] = [
    {"key": "MapPath", "label": "Map image",
     "help": "Top-down map of the room without markers (the room's <name>_map.png). "
             "All map points are in its pixels."},
    {"key": "point_mapping_path", "label": "Camera-to-map points",
     "help": "Matching camera and map points (the room's <name>_mapping.txt). Places people on the map."},
    {"key": "entry_polys_path", "label": "Entry zones",
     "help": "Door regions on the map (the room's <name>_entry_polygons.txt). Entries are detected here."},
    {"key": "Boundary", "label": "Room outline",
     "help": "The room's walls on the map, as points (also saved as the room's <name>_room_boundary.txt)."},
]
ROOM_PATH_KEYS = ("MapPath", "point_mapping_path", "entry_polys_path")

STEPS: List[Dict[str, str]] = [
    {"key": "setup", "title": "Setup"},
    {"key": "room", "title": "Room"},
    {"key": "map", "title": "Map"},
    {"key": "scoring", "title": "Scoring"},
    {"key": "speech", "title": "Speech"},
    {"key": "processing", "title": "Processing"},
    {"key": "save", "title": "Save"},
]

_DEVICES = ["cpu", "cuda", "mps"]

FIELDS: List[Dict[str, Any]] = [
    # -- Scoring -------------------------------------------------------------
    {"key": "team_size", "step": "scoring", "label": "Team size", "type": "int",
     "default": 4, "min": 1, "max": 12, "increment": 1, "unit": "people",
     "help": "How many people enter the room. Entrance vectors, hesitation, total entry time "
             "and the POD metrics score this many entrants."},
    {"key": "HESITATION_THRESHOLD", "step": "scoring", "label": "Allowed gap between entrants",
     "type": "float", "default": 1.0, "min": 0.0, "max": 10.0, "increment": 0.1, "unit": "s",
     "help": "Longest pause between two people entering before it counts as hesitation "
             "(every gap except 2nd to 3rd). Also sets the allowance for total entry time."},
    {"key": "HESITATION_THRESHOLD_SECOND", "step": "scoring", "label": "Allowed gap, 2nd to 3rd entrant",
     "type": "float", "default": 2.0, "min": 0.0, "max": 10.0, "increment": 0.1, "unit": "s",
     "help": "Longest pause between the 2nd and 3rd person. Doctrine allows more time here "
             "in case something happens in the room."},
    {"key": "pod_sector_angle_degrees", "step": "scoring", "label": "Sector of fire width",
     "type": "float", "default": 20.0, "min": 5.0, "max": 90.0, "increment": 1.0, "unit": "deg",
     "help": "Width of each member's sector of fire at the point of domination. Used by "
             "POD sector coverage and POD mutual facing."},

    # -- Speech --------------------------------------------------------------
    {"key": "enable_transcription", "step": "speech", "label": "Find the drill end from speech",
     "type": "bool", "default": True,
     "help": "Listen for the drill-end call ('room clear'); the drill ends there and metrics are "
             "scored up to it. When off (or no call is heard), a video is scored to its last frame "
             "and a live stream to the instructor's stop."},
    {"key": "drill_end_calls", "step": "speech", "label": "Drill-end calls",
     "type": "phrases", "default": ["room clear"],
     "help": "The calls that end the drill, one per line - add one for each way your teams "
             "say it (e.g. 'room clear', 'all clear'). A call counts when all its words are heard "
             "in one sentence, in any order ('first room is clear'). The first call heard after "
             "the first entry ends the drill."},
    {"key": "transcription_device", "step": "speech", "label": "Speech recognition runs on",
     "type": "choice", "default": "cpu", "choices": _DEVICES,
     "help": "cpu keeps speech recognition running alongside the video models (recommended). "
             "cuda = NVIDIA GPU, mps = Apple GPU. Falls back to cpu if unavailable."},
    {"key": "enable_denoise", "step": "speech", "label": "Clean up noisy audio",
     "type": "bool", "default": False,
     "help": "Remove background noise before speech recognition. Downloads a small model on first "
             "use. Saved videos keep the original sound."},

    # -- Processing ----------------------------------------------------------
    {"key": "device", "step": "processing", "label": "Video models run on",
     "type": "choice", "default": "cpu", "choices": _DEVICES,
     "help": "Where person detection and pose run: cuda = NVIDIA GPU, mps = Apple GPU, cpu = no GPU (slow)."},
    {"key": "streaming_transcription", "step": "processing", "label": "Transcribe while processing video",
     "type": "bool", "default": True,
     "help": "On: speech is transcribed alongside the video (the normal mode). Off: low-memory "
             "mode for laptops - a recorded video's audio is transcribed first, then the video. "
             "Live streams always transcribe alongside."},

    # -- Processing / live streams --------------------------------------------
    {"key": "stream_max_wait_sec", "step": "processing", "section": "streams",
     "label": "Wait for the first start press", "type": "float", "default": 14400.0,
     "min": 1.0, "max": 86400.0, "increment": 60.0, "unit": "s",
     "help": "How long the EAE waits, armed, for an instructor to press start (4 h). Nothing is "
             "analyzed while it waits; the session is cancelled if nobody starts."},
    {"key": "stream_preroll_sec", "step": "processing", "section": "streams",
     "label": "Video kept before the start press", "type": "float", "default": 10.0,
     "min": 0.0, "max": 120.0, "increment": 1.0, "unit": "s",
     "help": "So an entry right at the start press is not missed."},
    {"key": "stream_connect_timeout_sec", "step": "processing", "section": "streams",
     "label": "Wait for video after start", "type": "float", "default": 120.0,
     "min": 1.0, "max": 3600.0, "increment": 5.0, "unit": "s",
     "help": "After the start press, how long to wait for the stream's video before giving up."},
    {"key": "stream_idle_timeout_sec", "step": "processing", "section": "streams",
     "label": "Stream counts as ended after", "type": "float", "default": 15.0,
     "min": 1.0, "max": 600.0, "increment": 1.0, "unit": "s",
     "help": "No data for this long ends the stream. Shorter outages stay as gaps on the timeline."},
    {"key": "stream_max_after_drill_end_sec", "step": "processing", "section": "streams",
     "label": "Keep going after the call", "type": "float", "default": 120.0,
     "min": 0.0, "max": 3600.0, "increment": 10.0, "unit": "s",
     "help": "If nobody presses stop, processing ends this long after the call, so the instructor "
             "can still move the drill end later in the Analysis Viewer."},
    {"key": "stream_max_after_entry_sec", "step": "processing", "section": "streams",
     "label": "Give up without a call after", "type": "float", "default": 600.0,
     "min": 1.0, "max": 7200.0, "increment": 10.0, "unit": "s",
     "help": "If no drill-end call is heard and nobody presses stop, processing ends this long "
             "after the first entry."},
    {"key": "stream_max_duration_sec", "step": "processing", "section": "streams",
     "label": "Longest analyzed stream", "type": "float", "default": 3600.0,
     "min": 1.0, "max": 86400.0, "increment": 60.0, "unit": "s",
     "help": "Hard limit on the stream time analyzed in one session (1 h)."},
    {"key": "stream_keep_capture", "step": "processing", "section": "streams",
     "label": "Keep the received stream", "type": "bool", "default": True,
     "help": "Save the raw stream next to the results ({name}_StreamCapture.ts) to re-run or "
             "inspect a session."},
]

SECTIONS: Dict[str, Dict[str, str]] = {
    "streams": {
        "title": "Live streams",
        "help": "Used only when the vmeta points at a stream URL (udp://, rtsp://, srt://). "
                "The defaults suit GIFT sessions.",
    },
}

FIELD_BY_KEY: Dict[str, Dict[str, Any]] = {f["key"]: f for f in FIELDS}


def defaults() -> Dict[str, Any]:
    return {f["key"]: copy.deepcopy(f["default"]) for f in FIELDS}


def schema_payload() -> Dict[str, Any]:
    return {"steps": STEPS, "room": ROOM_FIELDS, "fields": FIELDS, "sections": SECTIONS}
