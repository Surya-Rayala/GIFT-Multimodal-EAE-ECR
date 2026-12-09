"""Instructor-adjustment endpoints — flag delete/restore, POD-frame
override, drill-end override, and the reference instructor of a live stream.

All five mutate the instructor-owned ``{basename}_AnalysisOverrides.json``
sidecar next to the run's Analysis.json (the engine output itself is never
touched) and return the freshly re-merged session payload, so the frontend
simply replaces its session store with the response.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import enforce_under_root
from ..loader import SessionLoadError, collect_whitelist_paths, load_session
from ..overrides import load_overrides, reference_stop_frame, save_overrides
from ..security import WHITELIST

router = APIRouter()


class FlagRequest(BaseModel):
    path: str
    flag_id: str


class PodFrameRequest(BaseModel):
    path: str
    frame: Optional[int] = None  # None resets to the engine's automatic result


class DrillEndRequest(BaseModel):
    path: str
    frame: Optional[int] = None  # None resets to the engine's detected end


class ReferenceRequest(BaseModel):
    path: str
    instructor_id: Optional[str] = None  # None resets to the engine's choice


def _reload(path: str) -> Dict[str, Any]:
    try:
        data = load_session(path)
    except SessionLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    json_path = data["session_json_path"]
    WHITELIST.register(json_path, collect_whitelist_paths(data, json_path),
                       root_dir=os.path.dirname(json_path))
    return data


def _validated_session_json_path(path: str) -> str:
    """Resolve AND validate the target before any sidecar write.

    Loading the session up front (schema check included) means a bogus
    ``path`` can never cause an ``_AnalysisOverrides.json`` to be created
    next to an arbitrary file on disk.
    """
    try:
        data = load_session(path)
    except SessionLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return data["session_json_path"]


@router.post("/flags/delete")
def delete_flag(req: FlagRequest) -> Dict[str, Any]:
    path = enforce_under_root(req.path)
    json_path = _validated_session_json_path(path)
    overrides = load_overrides(json_path)
    if req.flag_id not in overrides["deleted_flag_ids"]:
        overrides["deleted_flag_ids"].append(req.flag_id)
        save_overrides(json_path, overrides)
    return _reload(path)


@router.post("/flags/restore")
def restore_flag(req: FlagRequest) -> Dict[str, Any]:
    path = enforce_under_root(req.path)
    json_path = _validated_session_json_path(path)
    overrides = load_overrides(json_path)
    if req.flag_id in overrides["deleted_flag_ids"]:
        overrides["deleted_flag_ids"].remove(req.flag_id)
        save_overrides(json_path, overrides)
    return _reload(path)


@router.post("/pod/frame")
def set_pod_frame(req: PodFrameRequest) -> Dict[str, Any]:
    path = enforce_under_root(req.path)
    json_path = _validated_session_json_path(path)
    if req.frame is not None and req.frame < 1:
        raise HTTPException(status_code=400, detail="frame must be >= 1")

    # Validate the recompute BEFORE persisting anything, so a failure never
    # leaves a broken override on disk (state divergence + a failed recompute
    # on every subsequent load).
    effective_frame: Optional[int] = None
    if req.frame is not None:
        from src.orientation import recompute_pod_for_run

        run_dir = os.path.dirname(json_path)
        try:
            pod_data = recompute_pod_for_run(
                run_dir, int(req.frame),
                drill_end=load_overrides(json_path).get("drill_end_override"))
        except (KeyboardInterrupt, SystemExit) as exc:
            raise HTTPException(status_code=422,
                                detail="POD recompute aborted") from exc
        except Exception as exc:
            raise HTTPException(status_code=422,
                                detail=f"POD recompute failed: {exc}") from exc
        # Persist the EFFECTIVE frame: recompute clamps to the processed
        # range, and a sidecar holding a different value than what is applied
        # would silently diverge (the drill-end path notices its clamp; here
        # the clamped value simply becomes the override).
        effective_frame = int(pod_data.get("pod_frame") or int(req.frame))

    overrides = load_overrides(json_path)
    overrides["pod_frame_override"] = effective_frame
    save_overrides(json_path, overrides)
    return _reload(path)


@router.post("/drill/end")
def set_drill_end(req: DrillEndRequest) -> Dict[str, Any]:
    """Instructor-set drill end. Validates end > start and dry-runs the full
    recompute BEFORE persisting, so a failure never leaves a broken override."""
    path = enforce_under_root(req.path)
    json_path = _validated_session_json_path(path)

    if req.frame is not None:
        from ..recompute import apply_drill_end_to_payload

        # Dry-run against a fresh copy of the session (validates the frame
        # against the drill start and exercises the metric recompute).
        try:
            probe = load_session(path)
        except SessionLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            apply_drill_end_to_payload(probe, os.path.dirname(json_path), int(req.frame))
        except (KeyboardInterrupt, SystemExit) as exc:
            raise HTTPException(status_code=422,
                                detail="drill-end recompute aborted") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422,
                                detail=f"drill-end recompute failed: {exc}") from exc

    overrides = load_overrides(json_path)
    overrides["drill_end_override"] = int(req.frame) if req.frame is not None else None
    save_overrides(json_path, overrides)
    return _reload(path)


@router.post("/session/reference")
def set_reference_instructor(req: ReferenceRequest) -> Dict[str, Any]:
    """Choose whose stop press ends a drill in which no "room clear" call was
    heard. Choosing one replaces a hand-set drill end in that case, so the
    end visibly follows the choice; with a heard call the end stays."""
    from ..overrides import end_from_speech

    path = enforce_under_root(req.path)
    try:
        data = load_session(path)
    except SessionLoadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    json_path = data["session_json_path"]
    who = (req.instructor_id or "").strip() or None
    known = {p.get("instructor_id") for p in
             ((data.get("session_control") or {}).get("presses") or [])}
    if who is not None and who not in known:
        raise HTTPException(status_code=400, detail=f"unknown instructor {who!r}")
    if who is not None:
        stop = reference_stop_frame(data, who)
        start = int((data.get("drill_window") or {}).get("start_frame") or 1)
        if stop is None or stop <= start:
            raise HTTPException(status_code=400,
                                detail=f"{who} has no stop press after the drill start")

    overrides = load_overrides(json_path)
    overrides["reference_instructor"] = who
    engine_dw = _engine_drill_window(json_path)
    if who is not None and not end_from_speech(engine_dw):
        overrides["drill_end_override"] = None
    save_overrides(json_path, overrides)
    return _reload(path)


def _engine_drill_window(json_path: str) -> Dict[str, Any]:
    """The drill window as the engine wrote it (before any override)."""
    import json

    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            dw = (json.load(fh) or {}).get("drill_window")
    except (OSError, ValueError):
        dw = None
    return dw if isinstance(dw, dict) else {}
