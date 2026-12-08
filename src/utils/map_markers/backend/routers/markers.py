"""Open and save marker sets (see ``src/utils/marker_files.py``).

- ``POST /open``  ``{path}`` -> the project in a ``*_markers.json`` (or an old
                  ``*_scaler_project.json``), with notes for the user
- ``POST /plan``  ``{folder, name}`` -> the three files and which exist
- ``POST /save``  writes the three files; 409 when one exists and
                  ``overwrite`` is not set

The markers' positions are solved in the frontend (``utils/geometry.ts``);
the backend stores them and draws the image.
"""
from __future__ import annotations

import os
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from src.utils import marker_files as mf

from ..render import markers_png

router = APIRouter()


class PathRequest(BaseModel):
    path: str


class PlanRequest(BaseModel):
    folder: str
    name: str


class SaveRequest(BaseModel):
    folder: str
    name: str
    project: Dict[str, Any] = Field(default_factory=dict)
    numbered: bool = True
    overwrite: bool = False


def _folder(folder: str) -> str:
    p = os.path.abspath(os.path.expanduser(folder or ""))
    if not folder or not os.path.isdir(p):
        raise HTTPException(status_code=404, detail=f"Folder not found: {p}")
    return p


def _plan(folder: str, name: str) -> Dict[str, Any]:
    paths = mf.file_paths(folder, name)
    return {"folder": folder, "name": name,
            "files": [{"kind": k, "path": p, "exists": os.path.isfile(p)} for k, p in paths.items()]}


@router.post("/open")
def post_open(req: PathRequest) -> dict:
    p = os.path.abspath(os.path.expanduser(req.path or ""))
    if not req.path or not os.path.isfile(p):
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    try:
        project = mf.read_project(p)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not open {os.path.basename(p)}: {exc}") from exc
    notes = []
    if project.get("legacy"):
        notes.append("This is a Scaled Point Viewer project. Each point's two walls became its two "
                     f"measurements. Saving writes {project['name']}_markers.json and the other marker files.")
    if not project["map"]:
        notes.append("The project does not name its map image: choose the map it was made on.")
    elif not os.path.isfile(project["map"]):
        notes.append(f"Its map image was not found: {project['map']}. Choose it again.")
    return {"path": p, "folder": os.path.dirname(p), "project": project, "notes": notes}


@router.post("/plan")
def post_plan(req: PlanRequest) -> dict:
    return _plan(_folder(req.folder), mf.safe_name(req.name))


@router.post("/save")
def post_save(req: SaveRequest) -> dict:
    folder = _folder(req.folder)
    name = mf.safe_name(req.name)
    map_path = os.path.abspath(os.path.expanduser(str(req.project.get("map") or "")))
    if not req.project.get("map") or not os.path.isfile(map_path):
        raise HTTPException(status_code=400, detail=f"Map image not found: {map_path}")
    markers = req.project.get("markers") or []
    if not markers:
        raise HTTPException(status_code=400, detail="There are no markers to save.")
    plan = _plan(folder, name)
    existing = [f["path"] for f in plan["files"] if f["exists"]]
    if existing and not req.overwrite:
        raise HTTPException(status_code=409, detail={"message": "These files exist already.", "files": existing})
    project = {**req.project, "map": map_path}
    data = mf.project_data(name, folder, project)
    try:
        png = markers_png(map_path, [[m["x"], m["y"]] for m in data["markers"]], req.numbered)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    paths = mf.write_set(folder, name, project, png)
    return {"ok": True, "files": paths, "count": len(data["markers"])}
