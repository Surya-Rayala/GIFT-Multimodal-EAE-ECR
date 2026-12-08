"""Room endpoints: load a saved room folder, image sizes, the markers on a
Map Markers image, and the map and camera images (a still image, or a frame
of a video)."""
from __future__ import annotations

import io
import mimetypes
import os

import cv2
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from src.utils import marker_files as mf
from src.utils import room_files as rf

from .. import roomplan

router = APIRouter()

# Anything cv2.VideoCapture will reasonably open; a file it can't read still
# gets a clear error from /video_probe.
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm", ".wmv", ".flv",
              ".mpg", ".mpeg", ".mts", ".m2ts", ".ts", ".3gp"}


class PathRequest(BaseModel):
    path: str


class FolderRequest(BaseModel):
    folder: str
    name: str = ""


def _file(path: str, exts=None) -> str:
    p = os.path.abspath(os.path.expanduser(path or ""))
    if not path or not os.path.isfile(p):
        raise HTTPException(status_code=404, detail=f"File not found: {p}")
    if exts is not None and os.path.splitext(p)[1].lower() not in exts:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {os.path.basename(p)}")
    return p


@router.post("/room_folder")
def post_room_folder(req: FolderRequest) -> dict:
    """The rooms saved in a folder; with one room (or ``name``), the room."""
    folder = os.path.abspath(os.path.expanduser(req.folder or ""))
    if not req.folder or not os.path.isdir(folder):
        raise HTTPException(status_code=404, detail=f"Folder not found: {folder}")
    names = rf.room_names(folder)
    name = req.name.strip() or (names[0] if len(names) == 1 else "")
    if name and name not in names:
        raise HTTPException(status_code=404, detail=f"No room named {name!r} in {folder}")
    out = {"folder": folder, "names": names, "name": name, "room": None, "found": {}, "notes": []}
    if name:
        room, found, notes = roomplan.load_room(folder, name)
        out.update(room=room, found=found, notes=notes)
    return out


@router.post("/image_size")
def post_image_size(req: PathRequest) -> dict:
    p = _file(req.path, rf.IMAGE_EXTS)
    size = roomplan.image_size(p)
    if size is None:
        raise HTTPException(status_code=400, detail=f"Not a readable image: {os.path.basename(p)}")
    return {"path": p, "width": size[0], "height": size[1]}


@router.post("/map_markers")
def post_map_markers(req: PathRequest) -> dict:
    """The markers drawn on a Map Markers image (``*_markers.png``), for map
    clicks to snap to; none for any other image."""
    p = os.path.abspath(os.path.expanduser(req.path or ""))
    return {"path": p, "points": mf.markers_for_map(p) if req.path and os.path.isfile(p) else []}


@router.get("/image")
def get_image(path: str = Query(..., description="Absolute path to an image file")):
    p = _file(path)
    if os.path.splitext(p)[1].lower() not in rf.IMAGE_EXTS:
        raise HTTPException(status_code=400, detail="Not an image file.")
    # no-store: a copy cached by a plain <img> (no CORS headers) would break
    # the canvases that load the same image, and an edited file shows at once.
    return FileResponse(p, media_type=mimetypes.guess_type(p)[0] or "image/png",
                        headers={"Cache-Control": "no-store"})


@router.get("/video_probe")
def video_probe(path: str = Query(..., description="Absolute path to a video file")) -> dict:
    p = _file(path, VIDEO_EXTS)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Could not open the video: {os.path.basename(p)}")
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if frames <= 0:
        raise HTTPException(status_code=400, detail="The video has no frames.")
    return {"path": p, "frame_count": frames, "fps": fps, "width": width, "height": height}


@router.get("/video_frame")
def video_frame(path: str = Query(..., description="Absolute path to a video file"),
                frame: int = Query(0, ge=0, description="Zero-based frame index")):
    p = _file(path, VIDEO_EXTS)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise HTTPException(status_code=400, detail=f"Could not open the video: {os.path.basename(p)}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(total - 1, int(frame))))
        ok, bgr = cap.read()
    finally:
        cap.release()
    if not ok or bgr is None:
        raise HTTPException(status_code=400, detail=f"Could not read frame {frame}.")
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode the frame.")
    return StreamingResponse(io.BytesIO(buf.tobytes()), media_type="image/png",
                             headers={"Cache-Control": "no-store"})
