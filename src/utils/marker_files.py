"""A marker set: floor markers placed on a map, and how to read and write it.

The Map Markers app places the room's floor markers on the clean map from tape
measurements and saves them as three files named after the set, in one folder:

    <name>_markers.png    the map with the markers drawn and numbered; choose
                          it in the Config Builder as the map to pick points on
    <name>_markers.txt    one marker per line, ``x, y`` in map pixels; line n
                          is marker n
    <name>_markers.json   the editable set: the map, walls, and each
                          marker's measurements (reopens in Map Markers)

Each wall length and distance is stored in the unit it is shown in, with that
unit beside it: ``"length": 42.583333, "unit": "ft"`` (feet, shown as feet and
inches), or ``m``, ``cm``, ``mm``. The top-level ``unit`` is the one new
lengths start in.

The Config Builder snaps map clicks to the markers of a ``*_markers.png``
(see :func:`markers_for_map`). Projects saved by the former Scaled Point
Viewer (``*_scaler_project.json``) still open: :func:`read_project` converts
them.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence

from src.utils.room_files import resolve_source, source_path, write_text

FORMAT = "gift-markers/1"
SUFFIXES = {"image": "_markers.png", "points": "_markers.txt", "project": "_markers.json"}
UNITS = ("ft", "m", "cm", "mm")
# Units older files may use: (factor, unit) converts a value into UNITS.
_OLD_UNITS = {"in": (1 / 12, "ft"), "yd": (3.0, "ft")}

_NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")


def safe_name(name: str) -> str:
    """A set name usable as a file prefix (keeps letters, digits, ``._-``)."""
    name = (name or "").strip()
    for suffix in SUFFIXES.values():  # "map_markers.png" given as a name
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name)
    return safe or "map"


def file_paths(folder: str, name: str) -> Dict[str, str]:
    """Paths of the set's three files (kind -> path)."""
    folder = os.path.abspath(folder)
    return {kind: os.path.join(folder, f"{name}{suffix}") for kind, suffix in SUFFIXES.items()}


# ---------------------------------------------------------------------------
# Points file
# ---------------------------------------------------------------------------

def format_points(points: Sequence[Sequence[float]]) -> str:
    return "".join(f"{_num(p[0])}, {_num(p[1])}\n" for p in points)


def _num(v: float) -> str:
    return f"{float(v):.1f}"


def read_points(path: str) -> List[List[float]]:
    """``x, y`` lines; blank or unreadable lines are skipped."""
    out: List[List[float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            nums = [float(n) for n in _NUM_RE.findall(line)]
            if len(nums) >= 2:
                out.append([nums[0], nums[1]])
    return out


def markers_for_map(map_path: str) -> List[List[float]]:
    """The markers drawn on a ``<name>_markers.png`` (from the ``.txt``, or
    else the ``.json`` beside it); ``[]`` for any other image."""
    stem, _ = os.path.splitext(os.path.abspath(map_path or ""))
    if not stem.endswith(SUFFIXES["image"][: -len(".png")]):
        return []
    txt = stem + ".txt"
    if os.path.isfile(txt):
        try:
            return read_points(txt)
        except (OSError, UnicodeDecodeError):
            pass
    project = stem + ".json"
    if os.path.isfile(project):
        try:
            data = read_project(project)
        except (OSError, ValueError):
            return []
        return [[m["x"], m["y"]] for m in data["markers"]]
    return []


# ---------------------------------------------------------------------------
# Project file
# ---------------------------------------------------------------------------

def _point(v: Any) -> Optional[List[float]]:
    if isinstance(v, (list, tuple)) and len(v) >= 2:
        try:
            return [float(v[0]), float(v[1])]
        except (TypeError, ValueError):
            return None
    return None


def _length(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 else None


def _unit(v: Any, default: tuple) -> tuple:
    """(factor, unit) for a stored unit name: the factor converts a value
    into the unit. Missing or unknown names get ``default``."""
    if v in UNITS:
        return 1.0, v
    return _OLD_UNITS.get(v, default)


def _ref(v: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(v, dict):
        return None
    kind = v.get("kind")
    try:
        rid = int(v.get("id"))
    except (TypeError, ValueError):
        return None
    if kind == "wall" or kind == "marker":
        return {"kind": kind, "id": rid}
    if kind == "corner" and v.get("end") in ("a", "b"):
        return {"kind": "corner", "id": rid, "end": v["end"]}
    return None


def _measurement(v: Any, default_unit: tuple) -> Optional[Dict[str, Any]]:
    if not isinstance(v, dict):
        return None
    ref = _ref(v.get("ref"))
    try:
        distance = float(v.get("distance"))
    except (TypeError, ValueError):
        return None
    if ref is None or distance < 0:
        return None
    k, unit = _unit(v.get("unit"), default_unit)
    out = {"ref": ref, "distance": distance * k, "unit": unit}
    if ref["kind"] == "wall":
        out["side"] = -1 if v.get("side") == -1 else 1
    return out


def normalize(data: Dict[str, Any], folder: str) -> Dict[str, Any]:
    """A project read from ``folder``, with every field present and typed and
    the map path made absolute."""
    default_unit = _unit(data.get("unit"), (1.0, "ft"))
    walls = []
    for w in data.get("walls") or []:
        a, b = _point(w.get("a")), _point(w.get("b"))
        if a is None or b is None:
            continue
        try:
            wid = int(w.get("id"))
        except (TypeError, ValueError):
            continue
        k, unit = _unit(w.get("unit"), default_unit)
        length = _length(w.get("length"))
        walls.append({"id": wid, "a": a, "b": b, "length": None if length is None else length * k, "unit": unit})
    markers = []
    for m in data.get("markers") or []:
        try:
            mid, x, y = int(m.get("id")), float(m.get("x")), float(m.get("y"))
        except (TypeError, ValueError):
            continue
        measurements = [mm for mm in (_measurement(x, default_unit) for x in m.get("measurements") or []) if mm]
        markers.append({"id": mid, "x": x, "y": y,
                        "guess": _point(m.get("guess")) or [x, y],
                        "measurements": measurements})
    size = data.get("map_size")
    return {
        "format": FORMAT,
        "name": safe_name(str(data.get("name") or "")),
        "map": resolve_source(data.get("map"), folder),
        "map_size": [int(size[0]), int(size[1])] if isinstance(size, (list, tuple)) and len(size) == 2 else None,
        "unit": default_unit[1],
        "stretched": bool(data.get("stretched")),
        "walls": walls,
        "markers": markers,
    }


def _from_scaler(data: Dict[str, Any]) -> Dict[str, Any]:
    """A Scaled Point Viewer project (``*_scaler_project.json``) as a marker set.
    Each point's two walls become its two measurements; the side of each wall
    is the side the point was placed on."""
    walls = [{"id": w.get("id"), "a": w.get("p1"), "b": w.get("p2"), "length": w.get("realLength")}
             for w in data.get("walls") or []]
    by_id = {w["id"]: w for w in walls}
    markers = []
    for p in data.get("points") or []:
        x, y = p.get("x"), p.get("y")
        measurements = []
        for wid, dist in ((p.get("wallAId"), p.get("distFromA")), (p.get("wallBId"), p.get("distFromB"))):
            w = by_id.get(wid)
            if w is None or _point(w["a"]) is None or _point(w["b"]) is None:
                continue
            measurements.append({"ref": {"kind": "wall", "id": wid}, "distance": dist,
                                 "side": _side(w["a"], w["b"], [x, y])})
        markers.append({"id": p.get("id"), "x": x, "y": y, "guess": [x, y], "measurements": measurements})
    return {"unit": data.get("unit"), "walls": walls, "markers": markers}


def _side(a: Sequence[float], b: Sequence[float], p: Sequence[float]) -> int:
    """Which side of the line a->b the point lies on, as the frontend's wall
    normal (-dy, dx) sees it."""
    try:
        nx, ny = -(float(b[1]) - float(a[1])), float(b[0]) - float(a[0])
        s = nx * (float(p[0]) - float(a[0])) + ny * (float(p[1]) - float(a[1]))
    except (TypeError, ValueError):
        return 1
    return -1 if s < 0 else 1


def read_project(path: str) -> Dict[str, Any]:
    """Read a marker set (or a Scaled Point Viewer project) as a normalized
    project. Raises ``ValueError`` when the file is not one."""
    with open(path, "r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Not a JSON file: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("Not a marker set.")
    folder = os.path.dirname(os.path.abspath(path))
    if data.get("format") == FORMAT:
        out = normalize(data, folder)
        out["legacy"] = False
    elif "points" in data and "walls" in data:
        out = normalize(_from_scaler(data), folder)
        base = os.path.basename(path)
        out["name"] = safe_name(base[: -len("_scaler_project.json")] if base.endswith("_scaler_project.json") else "")
        out["legacy"] = True
    else:
        raise ValueError("Not a marker set (no walls or markers found).")
    return out


def project_data(name: str, folder: str, project: Dict[str, Any]) -> Dict[str, Any]:
    """The JSON to save: ``project`` as the frontend sends it, normalized, with
    the map stored relative to ``folder`` when it is inside it."""
    folder = os.path.abspath(folder)
    data = normalize({**project, "name": name, "map": ""}, folder)
    data.pop("legacy", None)
    data["map"] = source_path(project.get("map") or "", folder)
    # Map pixels to 1/1000, lengths to 6 decimals: far below what can be
    # measured, and the file stays readable.
    for w in data["walls"]:
        w["a"], w["b"] = _rounded(w["a"], 3), _rounded(w["b"], 3)
        if w["length"] is not None:
            w["length"] = round(w["length"], 6)
    for m in data["markers"]:
        m["x"], m["y"] = round(m["x"], 3), round(m["y"], 3)
        m["guess"] = _rounded(m["guess"], 3)
        for mm in m["measurements"]:
            mm["distance"] = round(mm["distance"], 6)
    return data


def _rounded(p: Sequence[float], digits: int) -> List[float]:
    return [round(float(v), digits) for v in p]


_NUMBER_LIST = re.compile(r"\[\s+(-?[\d.eE+-]+(?:,\s+-?[\d.eE+-]+)*)\s+\]")


def project_json(data: Dict[str, Any]) -> str:
    """The project file's text: indented, with number pairs on one line."""
    text = json.dumps(data, indent=2)
    return _NUMBER_LIST.sub(lambda m: "[" + ", ".join(v.strip() for v in m.group(1).split(",")) + "]", text) + "\n"


def write_set(folder: str, name: str, project: Dict[str, Any], png: bytes) -> Dict[str, str]:
    """Write the set's three files; returns kind -> path."""
    paths = file_paths(folder, name)
    data = project_data(name, folder, project)
    tmp = paths["image"] + ".tmp"
    with open(tmp, "wb") as fh:
        fh.write(png)
    os.replace(tmp, paths["image"])
    write_text(paths["points"], format_points([[m["x"], m["y"]] for m in data["markers"]]))
    write_text(paths["project"], project_json(data))
    return paths
