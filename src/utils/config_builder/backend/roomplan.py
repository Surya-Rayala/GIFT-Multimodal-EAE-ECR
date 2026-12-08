"""The room inside the Config Builder: load it, check it, plan and write its files.

A room is edited as one state object (the Room and Map steps):

    folder, name          where its files go: <folder>/<name>_*
    clean_map             top-down map without markers (copied as <name>_map<ext>)
    picking_map           the map the points are picked on (markers are fine);
                          '' = the clean map. Must be the same pixel size.
    camera_video,
    camera_frame          the camera view the camera points are picked on: a
    camera_image          frame of a video, or a still image
    pairs                 [[cam_x, cam_y, map_x, map_y], ...]
    entry_polygons        [[[x, y], ...], ...]
    boundary              [[x, y], ...] (the outline; also inline in the config)

Saving writes the room files whose content differs from what is on disk, then
the config, which points at them. File names and formats come from
``src/utils/room_files.py``. Pure functions, so they can be tested directly.
"""
from __future__ import annotations

import filecmp
import os
import shutil
from typing import Any, Dict, List, Optional, Tuple

from src.utils import room_files as rf

ROOM_KEYS = ("folder", "name", "clean_map", "picking_map", "camera_video", "camera_frame",
             "camera_image", "pairs", "entry_polygons", "boundary")

# Kinds of room files, in the order they are listed and written (manifest last).
FILE_KINDS = ("map", "mapping", "entry_polygons", "room_boundary", "manifest")
FILE_LABELS = {
    "map": "Clean map",
    "mapping": "Camera-to-map points",
    "entry_polygons": "Entry zones",
    "room_boundary": "Room outline",
    "manifest": "Room manifest",
}


def empty_room() -> Dict[str, Any]:
    return {"folder": "", "name": "", "clean_map": "", "picking_map": "", "camera_video": "",
            "camera_frame": 0, "camera_image": "", "pairs": [], "entry_polygons": [], "boundary": []}


def _abs(p: Any) -> str:
    return os.path.abspath(os.path.expanduser(p.strip())) if isinstance(p, str) and p.strip() else ""


def _ints(seq: Any, n: int) -> List[int]:
    vals = [int(round(float(v))) for v in seq]
    if len(vals) != n:
        raise ValueError(f"expected {n} numbers, got {len(vals)}")
    return vals


def normalize(room: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The room with absolute paths and integer points (bad points are dropped)."""
    room = dict(room or {})
    out = empty_room()
    for key in ("folder", "clean_map", "picking_map", "camera_video", "camera_image"):
        out[key] = _abs(room.get(key))
    out["name"] = str(room.get("name") or "").strip()
    try:
        out["camera_frame"] = max(0, int(room.get("camera_frame") or 0))
    except (TypeError, ValueError):
        out["camera_frame"] = 0
    for p in room.get("pairs") or []:
        try:
            out["pairs"].append(_ints(p, 4))
        except (TypeError, ValueError):
            continue
    for poly in room.get("entry_polygons") or []:
        try:
            pts = [_ints(pt, 2) for pt in poly]
        except (TypeError, ValueError):
            continue
        if pts:
            out["entry_polygons"].append(pts)
    try:
        out["boundary"] = [_ints(pt, 2) for pt in room.get("boundary") or []]
    except (TypeError, ValueError):
        out["boundary"] = []
    return out


# ---------------------------------------------------------------------------
# Images
# ---------------------------------------------------------------------------

def image_size(path: str) -> Optional[Tuple[int, int]]:
    """``(width, height)`` of an image file, or None when it can't be read."""
    if not path or not os.path.isfile(path):
        return None
    try:
        from PIL import Image
        with Image.open(path) as im:
            return int(im.size[0]), int(im.size[1])
    except Exception:
        pass
    try:
        import cv2
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is not None:
            return int(img.shape[1]), int(img.shape[0])
    except Exception:
        pass
    return None


def is_image(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in rf.IMAGE_EXTS


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _read_parts(room: Dict[str, Any], files: Dict[str, str], notes: List[str],
                boundary: bool = True) -> None:
    readers = [("mapping", "pairs", rf.read_mapping), ("entry_polygons", "entry_polygons", rf.read_entry_polygons)]
    if boundary:
        readers.append(("room_boundary", "boundary", rf.read_boundary))
    for kind, key, reader in readers:
        p = files.get(kind)
        if not p:
            continue
        try:
            room[key] = reader(p)
        except (OSError, ValueError) as exc:
            notes.append(f"{os.path.basename(p)}: {exc}")


def _apply_sources(room: Dict[str, Any], manifest: Optional[Dict[str, Any]], folder: str,
                   notes: List[str]) -> None:
    """Picking map and camera view recorded in a room's manifest."""
    src = (manifest or {}).get("sources") or {}
    if not isinstance(src, dict):
        return
    for key, field in (("picking_map", "picking_map"), ("camera_video", "camera_video"),
                       ("camera_image", "camera_image")):
        p = rf.resolve_source(src.get(key), folder)
        if not p:
            continue
        if os.path.isfile(p):
            room[field] = p
        else:
            notes.append(f"Recorded {key.replace('_', ' ')} not found: {p}")
    if room["camera_video"]:
        try:
            room["camera_frame"] = max(0, int(src.get("camera_frame") or 0))
        except (TypeError, ValueError):
            room["camera_frame"] = 0


def load_room(folder: str, name: str) -> Tuple[Dict[str, Any], Dict[str, bool], List[str]]:
    """A saved room: ``(room, found, notes)``. ``found`` says which of its files
    exist; parts whose file is missing or unreadable stay empty."""
    folder = os.path.abspath(folder)
    files = rf.room_files(folder, name)
    notes: List[str] = []
    room = empty_room()
    room.update(folder=folder, name=name, clean_map=files.get("map", ""))
    _read_parts(room, files, notes)
    _apply_sources(room, rf.read_manifest(folder, name), folder, notes)
    if not room["picking_map"]:
        room["picking_map"] = room["clean_map"]
    found = {kind: kind in files for kind in FILE_KINDS}
    return room, found, notes


def room_from_config(raw: Dict[str, Any], cfg_dir: str, resolve) -> Tuple[Dict[str, Any], List[str]]:
    """The room an existing config describes: its map (clean and picking),
    the pairs and entry zones from its files, the outline stored inline.
    Room name and folder come from the mapping file (``<name>_mapping.txt``);
    a manifest found there adds the picking map and camera view."""
    notes: List[str] = []
    room = empty_room()
    paths = {k: resolve(raw.get(k, ""), config_dir=cfg_dir, anchor="config")
             for k in ("MapPath", "point_mapping_path", "entry_polys_path")}
    mapping = paths["point_mapping_path"]
    ref = mapping or paths["entry_polys_path"] or paths["MapPath"]
    room["folder"] = os.path.dirname(ref) if ref else cfg_dir
    base = os.path.basename(mapping) if mapping else ""
    room["name"] = (base[: -len(rf.TEXT_SUFFIXES["mapping"])] if base.endswith(rf.TEXT_SUFFIXES["mapping"])
                    else os.path.splitext(base)[0]) or os.path.splitext(os.path.basename(cfg_dir))[0] or "room"
    room["clean_map"] = paths["MapPath"] if paths["MapPath"] and os.path.isfile(paths["MapPath"]) else ""
    if paths["MapPath"] and not room["clean_map"]:
        notes.append(f"Map not found: {paths['MapPath']}")
    room["picking_map"] = room["clean_map"]
    files = {}
    for kind, key in (("mapping", "point_mapping_path"), ("entry_polygons", "entry_polys_path")):
        p = paths[key]
        if p and os.path.isfile(p):
            files[kind] = p
        elif p:
            notes.append(f"Not found: {p}")
    _read_parts(room, files, notes, boundary=False)
    try:
        room["boundary"] = [[int(round(float(p[0]))), int(round(float(p[1])))]
                            for p in raw.get("Boundary") or []]
    except (TypeError, ValueError, IndexError):
        room["boundary"] = []
        notes.append("Boundary: could not read the stored outline.")
    manifest = rf.read_manifest(room["folder"], room["name"])
    if manifest:
        _apply_sources(room, manifest, room["folder"], notes)
    return room, notes


# ---------------------------------------------------------------------------
# Checking and planning
# ---------------------------------------------------------------------------

def target_files(room: Dict[str, Any]) -> Dict[str, str]:
    """Absolute paths of the room's files (by kind). Needs folder and name."""
    folder, name = room.get("folder") or "", rf.safe_name(room.get("name") or "")
    if not folder:
        return {}
    ext = os.path.splitext(room.get("clean_map") or "")[1].lower() or ".png"
    return {kind: os.path.join(folder, rf.file_name(name, kind, ext)) for kind in FILE_KINDS}


def sources(room: Dict[str, Any]) -> Dict[str, Any]:
    """What the manifest records about how the points were picked."""
    folder = room["folder"]
    out: Dict[str, Any] = {}
    picking = room.get("picking_map") or ""
    if picking and os.path.abspath(picking) != os.path.abspath(room.get("clean_map") or ""):
        out["picking_map"] = rf.source_path(picking, folder)
    if room.get("camera_video"):
        out["camera_video"] = rf.source_path(room["camera_video"], folder)
        out["camera_frame"] = int(room.get("camera_frame") or 0)
    elif room.get("camera_image"):
        out["camera_image"] = rf.source_path(room["camera_image"], folder)
    return out


def crosses_itself(poly: List[List[int]]) -> bool:
    """True if two non-adjacent edges of the closed polygon properly cross."""
    n = len(poly)
    if n < 4:
        return False

    def side(a, b, c) -> int:
        v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        return (v > 0) - (v < 0)

    edges = [(poly[i], poly[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue  # these two share the closing corner
            (a, b), (c, d) = edges[i], edges[j]
            s1, s2, s3, s4 = side(a, b, c), side(a, b, d), side(c, d, a), side(c, d, b)
            if s1 * s2 < 0 and s3 * s4 < 0:
                return True
    return False


def check(room: Dict[str, Any]) -> Tuple[List[str], List[str], Optional[Tuple[int, int]]]:
    """``(errors, warnings, map_size)`` for a normalized room."""
    errors: List[str] = []
    warnings: List[str] = []
    if not room["name"]:
        errors.append("Room name is missing (Room).")
    folder = room["folder"]
    if not folder:
        errors.append("Room folder is missing (Room).")
    elif not os.path.isdir(folder):
        if os.path.isdir(os.path.dirname(folder)):
            warnings.append(f"The room folder will be created: {folder}")
        else:
            errors.append(f"Room folder does not exist: {folder}")

    size = None
    clean = room["clean_map"]
    if not clean:
        errors.append("Clean map is missing (Room).")
    elif not os.path.isfile(clean):
        errors.append(f"Clean map not found: {clean}")
    elif not is_image(clean):
        errors.append("The clean map must be an image (png, jpg, ...).")
    else:
        size = image_size(clean)
        if size is None:
            errors.append(f"Clean map could not be read: {clean}")
    picking = room["picking_map"]
    if picking and size and os.path.abspath(picking) != os.path.abspath(clean):
        psize = image_size(picking) if os.path.isfile(picking) else None
        if psize is None:
            errors.append(f"Map to pick points on could not be read: {picking}")
        elif psize != size:
            errors.append(f"The map to pick points on is {psize[0]} x {psize[1]} and the clean map "
                          f"is {size[0]} x {size[1]}; they must be the same size (Room).")

    n = len(room["pairs"])
    if n < 4:
        errors.append(f"Camera points: needs at least 4 point pairs, found {n} (Map).")
    if not room["entry_polygons"]:
        errors.append("Entry zones: mark at least one (Map).")
    elif any(len(p) < 3 for p in room["entry_polygons"]):
        errors.append("Entry zones: each zone needs at least 3 points (Map).")
    if len(room["boundary"]) < 3:
        errors.append("Room outline is missing (Map): it needs at least 3 points.")
    elif crosses_itself(room["boundary"]):
        warnings.append("Room outline crosses itself (Map): check the order of its corners.")
    crossing = [i + 1 for i, p in enumerate(room["entry_polygons"]) if crosses_itself(p)]
    if crossing:
        warnings.append("Entry zone " + ", ".join(map(str, crossing))
                        + " crosses itself (Map): check the order of its corners.")
    if size:
        w, h = size
        pts = [(p[2], p[3]) for p in room["pairs"]] + [tuple(q) for poly in room["entry_polygons"] for q in poly] \
            + [tuple(q) for q in room["boundary"]]
        if any(not (0 <= x < w and 0 <= y < h) for x, y in pts):
            warnings.append(f"Some map points lie outside the {w} x {h} map.")
    if room["camera_video"] and not os.path.isfile(room["camera_video"]):
        warnings.append(f"Camera video not found: {room['camera_video']}")
    if room["camera_image"] and not os.path.isfile(room["camera_image"]):
        warnings.append(f"Camera image not found: {room['camera_image']}")
    return errors, warnings, size


def _texts(room: Dict[str, Any]) -> Dict[str, str]:
    return {
        "mapping": rf.format_mapping(room["pairs"]),
        "entry_polygons": rf.format_entry_polygons(room["entry_polygons"]),
        "room_boundary": rf.format_boundary(room["boundary"]),
    }


def _manifest(room: Dict[str, Any], targets: Dict[str, str], size) -> Dict[str, Any]:
    names = {k: os.path.basename(p) for k, p in targets.items() if k != "manifest"}
    return rf.manifest_data(rf.safe_name(room["name"]), names, map_size=size, sources=sources(room))


def _same_text(path: str, text: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as fh:     # universal newlines
            return fh.read() == text
    except (OSError, UnicodeDecodeError):
        return False


def _same_manifest(path: str, data: Dict[str, Any]) -> bool:
    import json
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh) == data
    except (OSError, ValueError):
        return False


def plan(room: Dict[str, Any], size: Optional[Tuple[int, int]] = None) -> List[Dict[str, Any]]:
    """Each room file: ``{kind, label, file, path, action}``, where action is
    ``new`` (no file yet), ``replace`` (the file differs) or ``same``. Call
    on a room without errors."""
    targets = target_files(room)
    if not targets:
        return []
    texts = _texts(room)
    out = []
    for kind in FILE_KINDS:
        path = targets[kind]
        if not os.path.isfile(path):
            action = "new"
        elif kind == "map":
            same = (os.path.abspath(path) == os.path.abspath(room["clean_map"])
                    or filecmp.cmp(path, room["clean_map"], shallow=False))
            action = "same" if same else "replace"
        elif kind == "manifest":
            action = "same" if _same_manifest(path, _manifest(room, targets, size)) else "replace"
        else:
            action = "same" if _same_text(path, texts[kind]) else "replace"
        out.append({"kind": kind, "label": FILE_LABELS[kind], "file": os.path.basename(path),
                    "path": path, "action": action})
    return out


def write(room: Dict[str, Any], size: Optional[Tuple[int, int]] = None) -> List[str]:
    """Write the room files that are new or differ; returns their paths."""
    targets = target_files(room)
    os.makedirs(room["folder"], exist_ok=True)
    texts = _texts(room)
    written = []
    for item in plan(room, size):
        if item["action"] == "same":
            continue
        kind, path = item["kind"], item["path"]
        if kind == "map":
            tmp = path + ".tmp"
            shutil.copyfile(room["clean_map"], tmp)
            os.replace(tmp, path)
        elif kind == "manifest":
            rf.write_text(path, rf.manifest_text(_manifest(room, targets, size)))
        else:
            rf.write_text(path, texts[kind])
        written.append(path)
    return written


def config_paths(room: Dict[str, Any]) -> Dict[str, str]:
    """The config's room keys: where the room files are (after saving)."""
    t = target_files(room)
    return {"MapPath": t.get("map", ""), "point_mapping_path": t.get("mapping", ""),
            "entry_polys_path": t.get("entry_polygons", "")}
