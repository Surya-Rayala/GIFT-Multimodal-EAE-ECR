"""Reading, building, checking and writing room config files.

Pure functions (no FastAPI) so they can be tested directly. A built config
holds exactly: the three room-file paths (relative inside the config's
folder, absolute elsewhere), the inline "Boundary", every schema field, any
key kept from an opened config, and a "_comments" object explaining each key.
The room itself (its files, and editing them) is in ``roomplan.py``.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from src.utils.config import ENGINE_DEFAULTS, LEGACY_KEYS, RENAMED_KEYS
from src.utils.drill_window import parse_end_calls
from src.utils.paths import relativize_path, resolve_config_path

from . import roomplan
from .schema import FIELD_BY_KEY, FIELDS, ROOM_FIELDS, defaults

# Keys whose default is another key's value (the engine falls back to it).
_SAME_AS = {"denoise_device": "transcription_device"}


# ---------------------------------------------------------------------------
# Values
# ---------------------------------------------------------------------------

def coerce(key: str, value: Any) -> Any:
    """A schema field's value in its declared type (raises ValueError)."""
    f = FIELD_BY_KEY[key]
    t = f["type"]
    if t == "bool":
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)
    if t == "int":
        return int(round(float(value)))
    if t == "float":
        return float(value)
    if t == "choice":
        v = str(value).strip().lower()
        if v not in f["choices"]:
            raise ValueError(f"{f['label']}: must be one of {', '.join(f['choices'])}")
        return v
    if t == "phrases":
        # One phrase per item (or per line of a string); stored as its
        # lower-case words joined by spaces, empty and repeated ones dropped.
        items = value.splitlines() if isinstance(value, str) else value
        if not isinstance(items, (list, tuple)):
            raise ValueError(f"{f['label']}: expected a list")
        return [" ".join(c) for c in parse_end_calls(list(items))]
    return str(value).strip()


def open_config(path: str) -> Dict[str, Any]:
    """Load an existing config for editing.

    Returns the schema values, the room (see ``roomplan``: its map, points,
    entry zones and inline outline; name and folder from the mapping file),
    the keys kept as they are, and what was dropped: keys nothing reads
    anymore (``legacy``) and keys equal to the engine's built-in default
    (``redundant``).
    """
    path = os.path.abspath(path)
    with open(path, "r", encoding="utf-8") as fh:
        raw = json.load(fh)
    if not isinstance(raw, dict):
        raise ValueError("Not a config file (expected a JSON object).")
    cfg_dir = os.path.dirname(path)

    values = defaults()
    notes: List[str] = []
    for old, new in RENAMED_KEYS.items():
        if old in raw and new not in raw:
            raw[new] = raw[old]
            notes.append(f"{old} is now {new}.")
    for key in FIELD_BY_KEY:
        if key in raw:
            try:
                values[key] = coerce(key, raw[key])
            except (TypeError, ValueError):
                notes.append(f"{key}: could not read {raw[key]!r}; using the default.")

    room, room_notes = roomplan.room_from_config(raw, cfg_dir, resolve_config_path)
    notes.extend(room_notes)

    known = set(FIELD_BY_KEY) | {f["key"] for f in ROOM_FIELDS} | set(RENAMED_KEYS)
    legacy, redundant, kept = [], [], {}
    for key, value in raw.items():
        if key in known or key.startswith("_"):
            continue
        if key in LEGACY_KEYS:
            legacy.append(key)
        elif key in ENGINE_DEFAULTS and value == ENGINE_DEFAULTS[key]:
            redundant.append(key)
        elif key in _SAME_AS and value == values.get(_SAME_AS[key]):
            redundant.append(key)
        else:
            kept[key] = value
    return {
        "path": path,
        "folder": cfg_dir,
        "filename": os.path.basename(path),
        "values": values,
        "room": room,
        "kept": kept,
        "dropped": {"legacy": sorted(legacy), "redundant": sorted(redundant)},
        "notes": notes,
    }


def validate(save_dir: str, filename: str, values: Dict[str, Any],
             room: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """``(errors, warnings)`` for a normalized room (``roomplan.normalize``).
    Saving is refused while there are errors."""
    errors: List[str] = []
    warnings: List[str] = []

    if not save_dir:
        errors.append("Pick a save folder (Setup).")
    elif not os.path.isdir(save_dir):
        errors.append(f"Save folder does not exist: {save_dir}")
    if not filename.strip():
        errors.append("Enter a file name (Setup).")
    elif not filename.lower().endswith(".json"):
        errors.append("The file name must end in .json.")

    room_errors, room_warnings, _ = roomplan.check(room)
    errors.extend(room_errors)
    warnings.extend(room_warnings)

    for f in FIELDS:
        key = f["key"]
        try:
            v = coerce(key, values.get(key, f["default"]))
        except (TypeError, ValueError) as exc:
            errors.append(f"{f['label']}: {exc}")
            continue
        if f["type"] in ("int", "float") and not (f["min"] <= v <= f["max"]):
            errors.append(f"{f['label']}: must be between {f['min']} and {f['max']}.")

    try:
        calls = coerce("drill_end_calls", values.get("drill_end_calls", []))
    except (TypeError, ValueError):
        calls = []
    if values.get("enable_transcription", True):
        if not calls:
            errors.append("Drill-end calls: enter at least one call.")
        for call in calls:
            if len(call.split()) == 1:
                warnings.append(f"The drill-end call '{call}' is one word: any sentence with it "
                                "ends the drill.")
    try:
        if float(values.get("HESITATION_THRESHOLD_SECOND", 2.0)) < float(values.get("HESITATION_THRESHOLD", 1.0)):
            warnings.append("The 2nd-to-3rd gap is shorter than the normal gap; doctrine usually allows more time there.")
    except (TypeError, ValueError):
        pass
    if values.get("enable_denoise") and not values.get("enable_transcription", True):
        warnings.append("Clean up noisy audio has no effect while speech is off.")
    return errors, warnings


def _config_path(path: str, cfg_dir: str) -> str:
    """A room file as stored in the config: relative when it sits in the
    config's folder (the folder can then move as a whole), absolute
    otherwise (a long ``../../..`` chain would break as soon as either side
    moves)."""
    rel = relativize_path(os.path.abspath(path), base_dir=cfg_dir)
    if os.path.isabs(rel) or rel == ".." or rel.startswith("../"):
        return os.path.abspath(path).replace(os.sep, "/")
    return rel


def build_config(save_path: str, values: Dict[str, Any], room: Dict[str, Any],
                 kept: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The JSON object written to ``save_path``; its room keys point at the
    room's files (``roomplan.target_files``) and hold its outline."""
    cfg_dir = os.path.dirname(os.path.abspath(save_path))
    paths = roomplan.config_paths(room)
    out: Dict[str, Any] = {}
    comments: Dict[str, str] = {}
    for f in ROOM_FIELDS:
        key = f["key"]
        if key == "Boundary":
            out[key] = [[int(p[0]), int(p[1])] for p in room.get("boundary") or []]
        else:
            out[key] = _config_path(paths[key], cfg_dir)
        comments[key] = f["help"]
    for f in FIELDS:
        out[f["key"]] = coerce(f["key"], values.get(f["key"], f["default"]))
        comments[f["key"]] = f["help"]
    for key, value in (kept or {}).items():
        if key in out or key.startswith("_") or key in LEGACY_KEYS or key in RENAMED_KEYS:
            continue
        out[key] = value
        comments[key] = "Kept from the opened config."
    out["_comments"] = comments
    return out


def save_config(save_path: str, config: Dict[str, Any]) -> None:
    tmp = save_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(config, fh, indent=4)
        fh.write("\n")
    os.replace(tmp, save_path)
