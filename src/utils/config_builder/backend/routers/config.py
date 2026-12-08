"""Schema, open, preview and save endpoints."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .. import roomplan
from ..configfile import build_config, open_config, save_config, validate
from ..schema import schema_payload

router = APIRouter()


class OpenRequest(BaseModel):
    path: str


class ConfigRequest(BaseModel):
    save_dir: str = ""
    filename: str = ""
    values: Dict[str, Any] = Field(default_factory=dict)
    room: Dict[str, Any] = Field(default_factory=dict)
    kept: Dict[str, Any] = Field(default_factory=dict)
    overwrite: bool = False


def _abs(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p)) if p else ""


def _evaluate(req: ConfigRequest) -> Dict[str, Any]:
    """Everything preview and save need: the checks, the room-file plan, and
    the files that exist and would change."""
    save_dir = _abs(req.save_dir)
    room = roomplan.normalize(req.room)
    errors, warnings = validate(save_dir, req.filename, req.values, room)
    path = os.path.join(save_dir, req.filename.strip()) if save_dir and req.filename.strip() else ""
    room_errors, _, size = roomplan.check(room)
    files = roomplan.plan(room, size) if not room_errors else []
    replace: List[str] = [f["path"] for f in files if f["action"] == "replace"]
    exists = bool(path) and os.path.isfile(path)
    if exists:
        replace.append(path)
    return {"save_dir": save_dir, "room": room, "errors": errors, "warnings": warnings,
            "path": path, "exists": exists, "size": size, "files": files, "replace": replace}


@router.get("/schema")
def get_schema() -> dict:
    return schema_payload()


@router.post("/open_config")
def post_open_config(req: OpenRequest) -> dict:
    path = _abs(req.path)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    try:
        return open_config(path)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Could not read {path}: {exc}")


@router.post("/preview_config")
def post_preview_config(req: ConfigRequest) -> dict:
    ev = _evaluate(req)
    text = ""
    if not ev["errors"]:
        text = json.dumps(build_config(ev["path"], req.values, ev["room"], req.kept), indent=4)
    return {"path": ev["path"], "exists": ev["exists"], "errors": ev["errors"],
            "warnings": ev["warnings"], "json": text, "room_files": ev["files"],
            "replace": ev["replace"]}


@router.post("/save_config")
def post_save_config(req: ConfigRequest) -> dict:
    ev = _evaluate(req)
    if ev["errors"]:
        raise HTTPException(status_code=400, detail=" ".join(ev["errors"]))
    if ev["replace"] and not req.overwrite:
        raise HTTPException(status_code=409, detail="These files exist and would be replaced: "
                                                    + ", ".join(ev["replace"]))
    path, room = ev["path"], ev["room"]
    try:
        written = roomplan.write(room, ev["size"])
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not write the room files: {exc}")
    save_config(path, build_config(path, req.values, room, req.kept))
    return {"ok": True, "path": path, "room_files": written}
