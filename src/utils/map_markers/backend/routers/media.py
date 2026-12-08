"""Map image endpoints: the image itself, its size, and the lines drawn on it.

- ``GET  /image?path=``       the image file
- ``POST /image_size``        ``{path}`` -> ``{width, height}``
- ``GET  /lines?path=``       the map's lines and snap points (see ``lines.py``)
"""
from __future__ import annotations

import mimetypes
import os
from typing import Dict, Tuple

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from ..lines import find_lines

router = APIRouter()

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_PIXELS = 40_000_000  # line finding on larger images is skipped

_lines_cache: Dict[Tuple[str, float], dict] = {}


class PathRequest(BaseModel):
    path: str


def image_file(path: str) -> str:
    p = os.path.abspath(os.path.expanduser(path or ""))
    if not path or not os.path.isfile(p):
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    if os.path.splitext(p)[1].lower() not in IMAGE_EXTS:
        raise HTTPException(status_code=400, detail=f"Not an image file: {os.path.basename(p)}")
    return p


@router.get("/image")
def get_image(path: str = Query(..., description="Absolute path to an image file")):
    p = image_file(path)
    return FileResponse(p, media_type=mimetypes.guess_type(p)[0] or "image/png",
                        headers={"Cache-Control": "no-store"})


@router.post("/image_size")
def post_image_size(req: PathRequest) -> dict:
    p = image_file(req.path)
    img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise HTTPException(status_code=400, detail=f"Not a readable image: {os.path.basename(p)}")
    return {"path": p, "width": int(img.shape[1]), "height": int(img.shape[0])}


@router.get("/lines")
def get_lines(path: str = Query(..., description="Absolute path to the map image")) -> dict:
    p = image_file(path)
    key = (p, os.path.getmtime(p))
    if key in _lines_cache:
        return _lines_cache[key]
    gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise HTTPException(status_code=400, detail=f"Not a readable image: {os.path.basename(p)}")
    if gray.size > MAX_PIXELS:
        out = {"lines": [], "points": [], "note": "The map is too large to find its lines; walls won't snap."}
    else:
        out = {**find_lines(gray), "note": ""}
    _lines_cache.clear()  # one map at a time
    _lines_cache[key] = out
    return out
