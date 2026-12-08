"""A room folder: what it holds, and how to read and write it.

The Config Builder saves one room as files named after the room, in one folder:

    <name>_map.png             clean top-down map (no markers); every map point
                               below is in this image's pixels
    <name>_mapping.txt         camera-to-map points, one pair per line:
                               ``cam_x, cam_y, map_x, map_y``
    <name>_entry_polygons.txt  door zones, one polygon per line:
                               ``x1,y1, x2,y2, ...``
    <name>_room_boundary.txt   the room outline, one line: ``x1,y1, x2,y2, ...``
    <name>_mapper.json         manifest: the files above, the map size, and the
                               images the points were picked on

The Config Builder fills its Room step from such a folder and reopens the
room for editing. Folders saved before the manifest existed (only the three
.txt files, written by the former Mapper app) still read; their map is then
not known.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

FORMAT = "gift-mapper/1"
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

# File kinds and their name suffixes. The map keeps its image extension.
TEXT_SUFFIXES = {
    "mapping": "_mapping.txt",
    "entry_polygons": "_entry_polygons.txt",
    "room_boundary": "_room_boundary.txt",
}
MAP_SUFFIX = "_map"
MANIFEST_SUFFIX = "_mapper.json"

Point = List[int]

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+")


# ---------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------

def safe_name(name: str) -> str:
    """A room name usable as a file prefix (keeps letters, digits, ``._-``)."""
    name = (name or "").strip()
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)
    return safe or "room"


def file_name(name: str, kind: str, map_ext: str = ".png") -> str:
    if kind == "map":
        return f"{name}{MAP_SUFFIX}{map_ext.lower()}"
    if kind == "manifest":
        return f"{name}{MANIFEST_SUFFIX}"
    return f"{name}{TEXT_SUFFIXES[kind]}"


def room_names(folder: str) -> List[str]:
    """Names of the rooms saved in ``folder`` (by any of their files)."""
    names = set()
    try:
        entries = os.listdir(folder)
    except OSError:
        return []
    for fn in entries:
        for suffix in (*TEXT_SUFFIXES.values(), MANIFEST_SUFFIX):
            if fn.endswith(suffix) and len(fn) > len(suffix):
                names.add(fn[: -len(suffix)])
        stem, ext = os.path.splitext(fn)
        if ext.lower() in IMAGE_EXTS and stem.endswith(MAP_SUFFIX) and len(stem) > len(MAP_SUFFIX):
            names.add(stem[: -len(MAP_SUFFIX)])
    return sorted(names)


def read_manifest(folder: str, name: str) -> Optional[Dict[str, Any]]:
    path = os.path.join(folder, file_name(name, "manifest"))
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def room_files(folder: str, name: str) -> Dict[str, str]:
    """Absolute paths of the room's files that exist: ``map``, ``mapping``,
    ``entry_polygons``, ``room_boundary`` and ``manifest``."""
    folder = os.path.abspath(folder)
    out: Dict[str, str] = {}
    manifest = read_manifest(folder, name)
    listed = (manifest or {}).get("files") or {}
    for kind in ("map", *TEXT_SUFFIXES):
        candidates = []
        if isinstance(listed.get(kind), str):
            candidates.append(listed[kind])
        if kind == "map":
            candidates += [file_name(name, "map", ext) for ext in IMAGE_EXTS]
        else:
            candidates.append(file_name(name, kind))
        for fn in candidates:
            p = os.path.join(folder, fn)
            if os.path.isfile(p):
                out[kind] = p
                break
    if manifest is not None:
        out["manifest"] = os.path.join(folder, file_name(name, "manifest"))
    return out


# ---------------------------------------------------------------------------
# Reading the text files (tolerant: blank lines and # comments are skipped)
# ---------------------------------------------------------------------------

def _numbers(text: str) -> List[float]:
    return [float(n) for n in _NUM_RE.findall(text)]


def _lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.strip().startswith("#")]


def read_mapping(path: str) -> List[List[int]]:
    """``[[cam_x, cam_y, map_x, map_y], ...]``."""
    rows = []
    for ln in _lines(path):
        nums = _numbers(ln)
        if len(nums) >= 4:
            rows.append([int(round(v)) for v in nums[:4]])
    if not rows:
        raise ValueError("No point pairs in the file.")
    return rows


def read_entry_polygons(path: str) -> List[List[Point]]:
    """One polygon per line."""
    polys: List[List[Point]] = []
    for ln in _lines(path):
        nums = _numbers(ln)
        if len(nums) < 6 or len(nums) % 2:
            raise ValueError(f"Bad entry-zone line: {ln[:60]!r}")
        polys.append([[int(round(nums[i])), int(round(nums[i + 1]))] for i in range(0, len(nums), 2)])
    if not polys:
        raise ValueError("No entry zones in the file.")
    return polys


def read_boundary(path: str) -> List[Point]:
    """The outline: one line ``x1,y1, x2,y2, ...`` or one ``x, y`` per line."""
    nums: List[float] = []
    for ln in _lines(path):
        nums.extend(_numbers(ln))
    if len(nums) % 2:
        raise ValueError("The outline file has an odd number of values.")
    pts = [[int(round(nums[i])), int(round(nums[i + 1]))] for i in range(0, len(nums), 2)]
    if len(pts) < 3:
        raise ValueError("The room outline needs at least 3 points.")
    return pts


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------

def format_mapping(pairs: Sequence[Sequence[int]]) -> str:
    return "".join(f"{int(a)}, {int(b)}, {int(c)}, {int(d)}\n" for a, b, c, d in pairs)


def _poly_line(poly: Sequence[Sequence[int]]) -> str:
    return ", ".join(f"{int(x)},{int(y)}" for x, y in poly)


def format_entry_polygons(polygons: Sequence[Sequence[Sequence[int]]]) -> str:
    return "".join(_poly_line(p) + "\n" for p in polygons if len(p) >= 3)


def format_boundary(points: Sequence[Sequence[int]]) -> str:
    return _poly_line(points) + "\n"


def write_text(path: str, text: str) -> None:
    """Write ``text`` atomically, with LF line ends on every OS."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    os.replace(tmp, path)


def source_path(path: str, folder: str) -> str:
    """How the manifest records an image the points were picked on: relative
    when inside the room folder, absolute otherwise."""
    if not path:
        return ""
    p = os.path.abspath(path)
    rel = os.path.relpath(p, folder) if os.path.splitdrive(p)[0] == os.path.splitdrive(folder)[0] else p
    if os.path.isabs(rel) or rel == ".." or rel.startswith(".." + os.sep):
        return p.replace(os.sep, "/")
    return rel.replace(os.sep, "/")


def resolve_source(value: Any, folder: str) -> str:
    """A path recorded by :func:`source_path`, made absolute again ('' if unset)."""
    if not isinstance(value, str) or not value.strip():
        return ""
    p = os.path.expanduser(value.strip())
    if not os.path.isabs(p):
        p = os.path.join(folder, p)
    return os.path.normpath(p)


def manifest_data(name: str, files: Dict[str, str], *, map_size: Optional[Sequence[int]] = None,
                  sources: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The manifest's content: ``files`` maps kinds to file names in the folder."""
    data: Dict[str, Any] = {"format": FORMAT, "name": name,
                            "files": {k: files[k] for k in ("map", *TEXT_SUFFIXES) if files.get(k)}}
    if map_size:
        data["map_size"] = [int(map_size[0]), int(map_size[1])]
    if sources:
        data["sources"] = sources
    return data


def manifest_text(data: Dict[str, Any]) -> str:
    return json.dumps(data, indent=2) + "\n"


def write_manifest(folder: str, name: str, *, files: Optional[Dict[str, str]] = None,
                   map_size: Optional[Sequence[int]] = None,
                   sources: Optional[Dict[str, Any]] = None) -> str:
    """Write ``<name>_mapper.json``. ``files`` (kind -> file name) lists the
    room's files; by default, the room files present in ``folder``."""
    folder = os.path.abspath(folder)
    if files is None:
        files = {kind: os.path.basename(p) for kind, p in room_files(folder, name).items()
                 if kind != "manifest"}
    path = os.path.join(folder, file_name(name, "manifest"))
    write_text(path, manifest_text(manifest_data(name, files, map_size=map_size, sources=sources)))
    return path
