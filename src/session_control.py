"""Instructor start/stop of a live-stream session.

GIFT calls ``mt_initialize`` with the session's vmetas; for live streams the
EAE then *arms*: the recorders listen and keep only a short pre-roll in
memory, the models load, and nothing is analyzed. Instructors control the
analysis from their tablets through GIFT:

- the first ``start`` press begins it (every stream of the session records
  from a few seconds before the press);
- several instructors may observe one drill: each one who pressed start must
  press stop, and the analysis ends when the last of them does;
- presses are idempotent, a stop from someone who never started is recorded
  but does not count, and every press is kept for the Analysis Viewer.

One drill per ``mt_initialize``. Safety nets for buttons that are never
pressed live in the engine and the stream settings (maximum wait for the
start, maximum processing time, the stream ending) and in ``end_session``.

A press is placed on the video by *when the EAE received it*: it marks the
video that had arrived at that moment, so the tablet, GIFT and the EAE need
no common clock. GIFT's own press time is kept for the record.

Thread-safe: the XML-RPC server handles presses on other threads while
``mt_initialize`` runs.
"""

from __future__ import annotations

import bisect
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

# Session states, in order. ``waiting`` = armed, before the first start.
IDLE, WAITING, RUNNING, FINISHING, DONE, CANCELLED = (
    "idle", "waiting", "running", "finishing", "done", "cancelled")


def _wall_iso(t: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t)) + f".{int((t % 1) * 1000):03d}"


class SessionControl:
    """State of the current session and every instructor press."""

    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._reset(IDLE)

    def _reset(self, state: str) -> None:
        self.state = state
        self.session_id: Optional[str] = None
        self.presses: List[Dict[str, Any]] = []
        self.active: List[str] = []        # started and not stopped yet
        self.started_by: List[str] = []    # everyone who pressed start, in order
        self.start_mono: Optional[float] = None
        self.stop_mono: Optional[float] = None
        self.end_reason: Optional[str] = None
        self.armed_mono: Optional[float] = None
        self.streams: List[Any] = []       # StreamIngest objects of the session
        self.progress: Dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Engine side
    # ------------------------------------------------------------------
    def arm(self, streams: List[Any]) -> str:
        """A stream session begins waiting for the first start press."""
        with self._cv:
            self._reset(WAITING)
            self.session_id = uuid.uuid4().hex[:12]
            self.armed_mono = time.monotonic()
            self.streams = list(streams)
            self._cv.notify_all()
            return self.session_id

    def start_now(self, instructor_id: str = "local") -> None:
        """Begin at once (local test runs without a tablet)."""
        self.press("start", instructor_id)

    def wait_for_start(self, max_wait_sec: float) -> bool:
        """Block until the analysis starts (True) or the session is cancelled
        / nobody pressed start within ``max_wait_sec`` (False)."""
        deadline = time.monotonic() + max(0.0, float(max_wait_sec))
        with self._cv:
            while self.state == WAITING:
                left = deadline - time.monotonic()
                if left <= 0:
                    self._cancel_locked("no_start_within_stream_max_wait_sec")
                    break
                self._cv.wait(min(left, 1.0))
            return self.state in (RUNNING, FINISHING)

    def processing_ended(self, reason: str, at: Optional[float] = None) -> None:
        """The engine stopped processing on its own (stream ended, a cap):
        the session ends at the video received by ``at`` (monotonic; now when
        unknown) for every stream, as if the last stop had been pressed then."""
        with self._cv:
            if self.state == RUNNING:
                self._end_locked(reason, at if at is not None else time.monotonic())
                self._cv.notify_all()

    def finish(self, cancelled: bool = False) -> None:
        """End of ``mt_initialize``: the results are ready (or cancelled)."""
        with self._cv:
            if self.state != CANCELLED:
                self.state = CANCELLED if cancelled else DONE
            self.streams = []
            self._cv.notify_all()

    def set_progress(self, **info: Any) -> None:
        with self._cv:
            self.progress.update(info)

    @property
    def stop_at(self) -> Optional[float]:
        """Monotonic time of the last stop press (None while running)."""
        return self.stop_mono

    def snapshot(self) -> Dict[str, Any]:
        """Presses and outcome for the run's artifacts."""
        with self._cv:
            return {
                "session_id": self.session_id,
                "started_by": list(self.started_by),
                "reference_instructor": self.started_by[0] if self.started_by else None,
                "end_reason": self.end_reason,
                "start_mono": self.start_mono,
                "stop_mono": self.stop_mono,
                "presses": [dict(p) for p in self.presses],
            }

    # ------------------------------------------------------------------
    # GIFT side
    # ------------------------------------------------------------------
    def press(self, action: str, instructor_id: Any, gift_time_ms: Any = None) -> Dict[str, Any]:
        action = str(action).strip().lower()
        who = str(instructor_id).strip() if instructor_id is not None else ""
        now = time.monotonic()
        with self._cv:
            if not who:
                return self._status_locked(accepted=False, effect="missing_instructor_id")
            if self.state in (IDLE, DONE, CANCELLED):
                return self._status_locked(accepted=False, effect="no_session_waiting")
            effect = self._apply_locked(action, who, now)
            self.presses.append({
                "instructor_id": who,
                "action": action,
                "effect": effect,
                "counted": effect in ("started", "joined", "stopped", "ended"),
                "received_mono": now,
                "received_at": _wall_iso(time.time()),
                "gift_time_ms": _as_ms(gift_time_ms),
            })
            self._cv.notify_all()
            return self._status_locked(accepted=True, effect=effect)

    def _apply_locked(self, action: str, who: str, now: float) -> str:
        if action == "start":
            if self.state == WAITING:
                self.state = RUNNING
                self.start_mono = now
                self.active.append(who)
                self.started_by.append(who)
                for s in self.streams:
                    s.begin()
                return "started"
            if self.state == RUNNING:
                if who in self.active:
                    return "already_started"
                self.active.append(who)
                if who not in self.started_by:
                    self.started_by.append(who)
                return "joined"
            return "after_end"
        if action == "stop":
            if self.state != RUNNING:
                return "after_end" if self.state == FINISHING else "not_started"
            if who not in self.active:
                return "already_stopped" if who in self.started_by else "not_started"
            self.active.remove(who)
            if self.active:
                return "stopped"
            self._end_locked("instructor_stop", now)
            return "ended"
        return "unknown_action"

    def end_session(self) -> Dict[str, Any]:
        """GIFT ends the session: before the start it is cancelled (no
        results); after it, the analysis finishes now, with results."""
        with self._cv:
            if self.state == WAITING:
                self._cancel_locked("ended_by_gift")
            elif self.state == RUNNING:
                self._end_locked("ended_by_gift", time.monotonic())
            self._cv.notify_all()
            return self._status_locked(accepted=True, effect=self.state)

    def _end_locked(self, reason: str, now: float) -> None:
        self.state = FINISHING
        self.end_reason = reason
        self.stop_mono = now
        for s in self.streams:
            s.end_at(now)

    def _cancel_locked(self, reason: str) -> None:
        self.state = CANCELLED
        self.end_reason = reason

    def status(self) -> Dict[str, Any]:
        with self._cv:
            return self._status_locked()

    def _status_locked(self, accepted: Optional[bool] = None, effect: Optional[str] = None) -> Dict[str, Any]:
        now = time.monotonic()
        out: Dict[str, Any] = {
            "state": self.state,
            "session_id": self.session_id or "",
            "active_instructors": list(self.active),
            "started_by": list(self.started_by),
            "presses": len(self.presses),
            "end_reason": self.end_reason or "",
            "waiting_sec": round(now - self.armed_mono, 1) if self.armed_mono and self.state == WAITING else 0.0,
            "running_sec": round((self.stop_mono or now) - self.start_mono, 1) if self.start_mono else 0.0,
            "streams": [s.status() for s in self.streams],
            "progress": {k: v for k, v in self.progress.items() if v is not None},
        }
        if accepted is not None:
            out["accepted"] = bool(accepted)
        if effect is not None:
            out["effect"] = effect
        return out


def place_presses(presses: List[Dict[str, Any]], arrivals: List[Optional[float]],
                  fps: float) -> List[Dict[str, Any]]:
    """Put the presses on the video. ``arrivals[i]`` is when processed frame
    ``i + 1`` reached the EAE (monotonic; None when unknown). A press marks the
    last frame that had reached the EAE when the press did (frame 1 when none
    had yet), so no clock is shared with the tablet or GIFT."""
    clean: List[float] = []
    last = float("-inf")
    for a in arrivals:
        if a is not None and a > last:
            last = a
        clean.append(last)
    out = []
    for p in presses:
        frame = max(1, min(len(clean), bisect.bisect_right(clean, p["received_mono"]))) if clean else None
        out.append({
            "instructor_id": p["instructor_id"],
            "action": p["action"],
            "effect": p["effect"],
            "counted": p["counted"],
            "frame": frame,
            "time_sec": round((frame - 1) / fps, 3) if frame and fps > 0 else None,
            "received_at": p["received_at"],
            "gift_time_ms": p.get("gift_time_ms"),
        })
    return out


def stop_ending_the_drill(presses: List[Dict[str, Any]], started_by: List[str],
                          start_frame: int, last_frame: int) -> Tuple[Optional[str], Optional[int]]:
    """With no drill-end call heard, whose stop press ends the drill, and at
    which frame. The reference is the instructor who pressed start first; when
    they pressed no stop after the drill start, the next instructor in start
    order who did stands in. ``(None, None)`` when nobody did. ``presses`` are
    placed presses (``place_presses``); an instructor's last counted stop counts."""
    for who in started_by:
        frames = [p["frame"] for p in presses
                  if p["instructor_id"] == who and p["action"] == "stop"
                  and p["counted"] and p.get("frame")]
        if frames and int(start_frame) < int(frames[-1]) <= int(last_frame):
            return who, int(frames[-1])
    return None, None


def _as_ms(value: Any) -> Optional[float]:
    """GIFT's press time (epoch ms). XML-RPC integers are 32-bit, so it may
    arrive as a string or a double."""
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
