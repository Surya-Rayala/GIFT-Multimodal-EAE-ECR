"""Draw the markers on the map: the ``<name>_markers.png`` image.

Each marker is a dark dot with a white halo, numbered beside it (optional),
sized to the map so it reads the same on a small or a large plan.
"""
from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


def draw_markers(image: np.ndarray, points: Sequence[Sequence[float]], numbered: bool = True) -> np.ndarray:
    """A copy of ``image`` (BGR) with ``points`` drawn; marker n is labelled n."""
    out = image.copy()
    h, w = out.shape[:2]
    unit = max(1.0, min(h, w) / 760.0)  # 1 on a 760 px tall map
    halo, dot = int(round(5 * unit)), int(round(3 * unit))
    scale, thick = 0.42 * unit, max(1, int(round(unit)))
    for i, (x, y) in enumerate(points, start=1):
        cx = int(round(max(0, min(w - 1, float(x)))))
        cy = int(round(max(0, min(h - 1, float(y)))))
        cv2.circle(out, (cx, cy), halo, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(out, (cx, cy), dot, (0, 0, 0), -1, lineType=cv2.LINE_AA)
        if numbered:
            org = (cx + halo + 1, cy - halo)
            cv2.putText(out, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255),
                        thick + 2, lineType=cv2.LINE_AA)
            cv2.putText(out, str(i), org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0),
                        thick, lineType=cv2.LINE_AA)
    return out


def markers_png(map_path: str, points: Sequence[Sequence[float]], numbered: bool = True) -> bytes:
    """The map at ``map_path`` with the markers drawn, PNG-encoded."""
    image = cv2.imread(map_path, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read the map image: {map_path}")
    ok, buf = cv2.imencode(".png", draw_markers(image, points, numbered))
    if not ok:
        raise ValueError("Could not encode the markers image.")
    return buf.tobytes()
