import csv
import math
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon


# ----------------------------------------------------------------------
# Drill-window helpers
# ----------------------------------------------------------------------


def _in_window(frame_idx: int, start_frame: Optional[int], end_frame: Optional[int]) -> bool:
    """Return True when ``frame_idx`` is within the inclusive drill window.

    Either bound may be ``None`` to disable that side of the clamp. When both
    are ``None`` the call is a no-op and every frame is in-window.
    """
    if start_frame is not None and frame_idx < start_frame:
        return False
    if end_frame is not None and frame_idx > end_frame:
        return False
    return True


def _windowed_frame_range(
    max_frame: int, start_frame: Optional[int], end_frame: Optional[int]
) -> range:
    """Return a clamped 1-indexed inclusive range over ``[start, end] ∩ [1, max_frame]``."""
    s = max(1, int(start_frame)) if start_frame is not None else 1
    e = min(int(max_frame), int(end_frame)) if end_frame is not None else int(max_frame)
    return range(s, e + 1) if e >= s else range(0)


# ----------------------------------------------------------------------
# Frame source helpers: stream frames from a video file.
# ----------------------------------------------------------------------


def _open_video_capture(video_path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Unable to open video_path: {video_path}")
    return cap


def _get_frame_stream(video_path: str):
    """Return (cap, get_frame_fn) where get_frame_fn(frame_idx_1based) -> frame|None."""
    if not video_path:
        raise ValueError("video_path must be set for streaming frame access.")

    cap = _open_video_capture(video_path)
    state = {"cur": 0, "last": None}

    def _get(frame_idx_1based: int):
        if frame_idx_1based <= 0:
            return None

        if frame_idx_1based <= state["cur"]:
            return state["last"]

        while state["cur"] < frame_idx_1based:
            ok, fr = cap.read()
            if not ok or fr is None:
                return None
            state["cur"] += 1
            state["last"] = fr

        return state["last"]

    return cap, _get


# ----------------------------------------------------------------------
# General helpers
# ----------------------------------------------------------------------


def _normalize_inroom_ids(inroom_ids: Optional[List[int]] = None) -> set:
    if inroom_ids is None:
        return set()
    return set(inroom_ids)


def _build_track_color_cache() -> Tuple[List[Tuple[int, int, int]], Dict[int, Tuple[int, int, int]]]:
    predefined_colors = [
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
        (255, 255, 0),
        (255, 0, 255),
        (0, 255, 255),
        (128, 0, 0),
        (0, 128, 0),
        (0, 0, 128),
        (128, 128, 0),
        (128, 0, 128),
        (0, 128, 128),
    ]
    return predefined_colors, {}


def _get_track_color(
    track_id: int,
    inroom_ids: set,
    track_colors: Dict[int, Tuple[int, int, int]],
    predefined_colors: List[Tuple[int, int, int]],
) -> Tuple[int, int, int]:
    if track_id in inroom_ids:
        return (255, 255, 255)
    return track_colors.setdefault(track_id, predefined_colors[track_id % len(predefined_colors)])


# ----------------------------------------------------------------------
# PixelMapper safety helpers
# ----------------------------------------------------------------------


def _pm_xy(pixel_mapper, pt) -> Optional[Tuple[float, float]]:
    """Robustly get a finite (x, y) from pixel_mapper.pixel_to_map for a single point."""
    if pixel_mapper is None:
        return None
    try:
        xy = pixel_mapper.pixel_to_map(pt)
    except Exception:
        return None
    xy = np.asarray(xy, dtype=float).reshape(-1)
    if xy.size < 2 or (not np.isfinite(xy[:2]).all()):
        return None
    return float(xy[0]), float(xy[1])


def safe_intersection(a, b):
    """Return a.intersection(b) but robust to invalid geometries."""
    if a is None or b is None:
        return None

    try:
        return a.intersection(b)
    except GEOSException:
        try:
            a2 = a.buffer(0)
            b2 = b.buffer(0)
            return a2.intersection(b2)
        except Exception:
            return None


def _extract_polygons(geom):
    """Return only polygonal pieces from any shapely geometry."""
    if geom is None or geom.is_empty:
        return []

    if isinstance(geom, Polygon):
        return [geom]

    if isinstance(geom, MultiPolygon):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]

    if isinstance(geom, GeometryCollection):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]

    if hasattr(geom, "geoms"):
        return [g for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]

    return []

# ----------------------------------------------------------------------
# Configurable Halpe26 face keypoint indices
# ----------------------------------------------------------------------

_DEFAULT_FACE_KP = {
    "NOSE": 0,
    "LEYE": 1,
    "REYE": 2,
    "LEAR": 3,
    "REAR": 4,
}

FACE_KP = dict(_DEFAULT_FACE_KP)
NOSE = FACE_KP["NOSE"]
LEYE = FACE_KP["LEYE"]
REYE = FACE_KP["REYE"]
LEAR = FACE_KP["LEAR"]
REAR = FACE_KP["REAR"]


def initialize_keypoint_indices(config: Optional[dict] = None) -> None:
    """Initialize or reset face keypoint indices."""
    global FACE_KP, NOSE, LEYE, REYE, LEAR, REAR

    FACE_KP = dict(_DEFAULT_FACE_KP)

    if isinstance(config, dict):
        kp_map = config.get("gaze_keypoint_map", {})
        if isinstance(kp_map, dict):
            for k, v in kp_map.items():
                if not isinstance(k, str):
                    continue
                kk = k.strip().upper()
                if kk in FACE_KP:
                    try:
                        FACE_KP[kk] = int(v)
                    except Exception:
                        pass

    NOSE = FACE_KP["NOSE"]
    LEYE = FACE_KP["LEYE"]
    REYE = FACE_KP["REYE"]
    LEAR = FACE_KP["LEAR"]
    REAR = FACE_KP["REAR"]


def compute_gaze_vector(keypoints: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Compute a 2D gaze vector from Halpe26-format keypoints."""
    if keypoints.ndim != 2 or keypoints.shape[0] != 26 or keypoints.shape[1] < 3:
        return None

    def is_valid(idx: int) -> bool:
        return keypoints[idx, 2] > 0.3

    eyes = []
    if is_valid(LEYE):
        eyes.append(keypoints[LEYE, :2])
    if is_valid(REYE):
        eyes.append(keypoints[REYE, :2])

    if len(eyes) == 2:
        origin = np.mean(eyes, axis=0)
    elif is_valid(NOSE):
        origin = keypoints[NOSE, :2]
    elif len(eyes) == 1:
        origin = eyes[0]
    else:
        return None

    ears = []
    if is_valid(LEAR):
        ears.append(keypoints[LEAR, :2])
    if is_valid(REAR):
        ears.append(keypoints[REAR, :2])

    if len(ears) == 2:
        ear_mid = np.mean(ears, axis=0)
        direction = origin - ear_mid
    elif len(ears) == 1:
        direction = origin - ears[0]
    else:
        return None

    norm = np.linalg.norm(direction)
    if norm <= 0:
        return None

    return origin, direction / norm


# ----------------------------------------------------------------------
# Drawing helpers
# ----------------------------------------------------------------------


def _draw_dotted_polygon(
    img: np.ndarray,
    pts: np.ndarray,
    color: Tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 10,
    gap_length: int = 5,
):
    n = len(pts)
    for i in range(n):
        start = np.array(pts[i], dtype=np.float32)
        end = np.array(pts[(i + 1) % n], dtype=np.float32)
        edge_vec = end - start
        length = np.linalg.norm(edge_vec)
        if length == 0:
            continue
        direction = edge_vec / length
        step = dash_length + gap_length
        num_dashes = int(length // step) + 1
        for d in range(num_dashes):
            seg_start = start + direction * (d * step)
            seg_end = start + direction * (d * step + dash_length)
            cv2.line(img, tuple(seg_start.astype(int)), tuple(seg_end.astype(int)), color, thickness)


def _draw_point_with_border(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    fill_color: Tuple[int, int, int],
    border_color: Tuple[int, int, int] = (0, 0, 0),
    border_thickness: int = 2,
) -> None:
    if border_thickness > 0:
        cv2.circle(img, center, radius + border_thickness, border_color, -1)
    cv2.circle(img, center, radius, fill_color, -1)


def _gaze_triangle(
    origin: Tuple[float, float],
    direction: Tuple[float, float],
    half_angle_deg: float,
    length: float = 10000.0,
) -> np.ndarray:
    d = np.asarray(direction, dtype=np.float32)
    n = np.linalg.norm(d)
    if n == 0:
        return np.zeros((3, 2), dtype=np.float32)
    d /= n

    ang = math.radians(half_angle_deg)
    cos_a, sin_a = math.cos(ang), math.sin(ang)
    rot_left = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
    rot_right = np.array([[cos_a, sin_a], [-sin_a, cos_a]], dtype=np.float32)

    left_vec = rot_left @ d * length
    right_vec = rot_right @ d * length

    o = np.asarray(origin, dtype=np.float32)
    p_left = o + left_vec
    p_right = o + right_vec
    return np.stack([o, p_left, p_right], axis=0)


# ----------------------------------------------------------------------
# Camera-view annotations
#
# Every camera-view overlay follows the same recipe: stream the source
# video, copy each frame, draw, write. Decoding the source dominates that
# cost, so ``annotate_camera_videos_combined`` writes N overlays in a single
# decode pass. Each overlay contributes ``(out_path, draw_fn)`` built by a
# ``*_overlay_spec`` factory; the public ``annotate_*`` functions remain as
# signature-compatible single-spec wrappers.
# ----------------------------------------------------------------------

_CAMERA_SKELETON = [
    (15, 13), (13, 11), (11, 19),
    (16, 14), (14, 12), (12, 19),
    (17, 18), (18, 19),
    (18, 5), (5, 7), (7, 9),
    (18, 6), (6, 8), (8, 10),
    (1, 2), (0, 1), (0, 2),
    (1, 3), (2, 4), (3, 5),
    (4, 6), (15, 20), (15, 22),
    (15, 24), (16, 21), (16, 23),
    (16, 25),
]


def annotate_camera_videos_combined(
    tracker_output: List[Dict],
    frame_rate: int,
    specs: Sequence[Tuple[str, Any]],
    *,
    video_path: Optional[str] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> None:
    """Write N camera-view overlay videos in one pass over the source video.

    ``specs`` is a sequence of ``(out_path, draw_fn)`` where
    ``draw_fn(frame, frame_data)`` mutates its private copy of the decoded
    frame for that overlay.
    """
    if not specs:
        return
    if start_frame is not None or end_frame is not None:
        tracker_output = [
            f for f in tracker_output if _in_window(int(f.get("frame", 0)), start_frame, end_frame)
        ]

    cap, get_frame = _get_frame_stream(video_path)
    writers: List[Tuple[cv2.VideoWriter, Any]] = []
    try:
        first_idx = tracker_output[0]["frame"] if tracker_output else 1
        first_frame = get_frame(first_idx)
        if first_frame is None:
            raise ValueError(
                "Unable to read first frame for camera annotations: "
                + ", ".join(os.path.basename(p) for p, _ in specs)
            )

        height, width = first_frame.shape[:2]
        for out_path, draw_fn in specs:
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
            writers.append(
                (
                    cv2.VideoWriter(
                        out_path, cv2.VideoWriter_fourcc(*"avc1"), frame_rate, (width, height)
                    ),
                    draw_fn,
                )
            )

        for frame_data in tracker_output:
            frame = get_frame(frame_data["frame"])
            if frame is None:
                break
            for writer, draw_fn in writers:
                overlay = frame.copy()
                draw_fn(overlay, frame_data)
                writer.write(overlay)
    finally:
        for writer, _ in writers:
            writer.release()
        if cap is not None:
            cap.release()


def _draw_track_boxes(
    frame: np.ndarray,
    frame_data: Dict,
    inroom_ids: set,
    track_colors: Dict[int, Tuple[int, int, int]],
    predefined_colors: List[Tuple[int, int, int]],
) -> None:
    """Box + ID label for every tracked object (shared overlay first pass)."""
    for obj in frame_data["objects"]:
        trk_id = obj["id"]
        x1, y1, x2, y2 = obj["bbox"]
        color = _get_track_color(trk_id, inroom_ids, track_colors, predefined_colors)
        id_text = f"ID: InRoom {trk_id}" if trk_id in inroom_ids else f"ID: {trk_id}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        cv2.putText(frame, id_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 3)


from libs.giftpose.meta.wholebody133 import SKELETON as _WB_SKELETON


def camera_tracking_overlay_spec(
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    gaze_conf_threshold: float = 0.3,
) -> Tuple[str, Any]:
    inroom = _normalize_inroom_ids(inroom_ids)
    predefined_colors, track_colors = _build_track_color_cache()
    out_path = os.path.join(output_directory, f"{video_basename}_Tracking_Overlays.mp4")

    def draw(frame: np.ndarray, frame_data: Dict) -> None:
        for obj in frame_data["objects"]:
            trk_id = obj["id"]
            x1, y1, x2, y2 = obj["bbox"]
            color = _get_track_color(trk_id, inroom, track_colors, predefined_colors)

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            id_text = f"ID: InRoom {trk_id}" if trk_id in inroom else f"ID: {trk_id}"
            cv2.putText(frame, id_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 3)

            wb = obj.get("keypoints_wb")
            wbs = obj.get("keypoint_scores_wb")
            if wb and wbs and len(wb) == 133:
                # Whole-body backends: draw the FULL 133-kp skeleton — body +
                # feet + hand finger links (edges from the COCO-WholeBody
                # metainfo) and the 68 face landmarks as fine dots. The
                # canonical-26 subset is NOT drawn on top (it is derived from
                # these same points and would double the limb lines).
                for i1, i2 in _WB_SKELETON:
                    if wbs[i1] >= gaze_conf_threshold and wbs[i2] >= gaze_conf_threshold:
                        cv2.line(frame, (int(wb[i1][0]), int(wb[i1][1])),
                                 (int(wb[i2][0]), int(wb[i2][1])), color, 1)
                # attach hands to the arms (wrist -> hand root)
                for wr, hr in ((9, 91), (10, 112)):
                    if wbs[wr] >= gaze_conf_threshold and wbs[hr] >= gaze_conf_threshold:
                        cv2.line(frame, (int(wb[wr][0]), int(wb[wr][1])),
                                 (int(wb[hr][0]), int(wb[hr][1])), color, 1)
                for i in range(23):              # body + feet points
                    if wbs[i] >= gaze_conf_threshold:
                        cv2.circle(frame, (int(wb[i][0]), int(wb[i][1])), 3, color, -1)
                for i in range(23, 91):          # face landmarks (dots only)
                    if wbs[i] >= gaze_conf_threshold:
                        cv2.circle(frame, (int(wb[i][0]), int(wb[i][1])), 1, color, -1)
                for i in range(91, 133):         # hand points
                    if wbs[i] >= gaze_conf_threshold:
                        cv2.circle(frame, (int(wb[i][0]), int(wb[i][1])), 2, color, -1)
                continue

            kps = obj.get("keypoints", [])
            scores = obj.get("keypoint_scores", [])
            if len(kps) == 26 and len(scores) == 26:
                for (x, y), s in zip(kps, scores):
                    if s >= gaze_conf_threshold:
                        cv2.circle(frame, (int(x), int(y)), 3, color, -1)

                for i1, i2 in _CAMERA_SKELETON:
                    if scores[i1] >= gaze_conf_threshold and scores[i2] >= gaze_conf_threshold:
                        p1 = (int(kps[i1][0]), int(kps[i1][1]))
                        p2 = (int(kps[i2][0]), int(kps[i2][1]))
                        cv2.line(frame, p1, p2, color, 1)

    return out_path, draw


def gaze_triangle_overlay_spec(
    gaze_info: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    half_angle_deg: float = 30.0,
    alpha: float = 0.2,
    show_inroom_gaze: bool = True,
) -> Tuple[str, Any]:
    inroom = _normalize_inroom_ids(inroom_ids)
    predefined_colors, track_colors = _build_track_color_cache()
    out_path = os.path.join(output_directory, f"{video_basename}_Gaze_Triangles.mp4")

    def draw(frame: np.ndarray, frame_data: Dict) -> None:
        _draw_track_boxes(frame, frame_data, inroom, track_colors, predefined_colors)

        tri_len = math.hypot(frame.shape[1], frame.shape[0]) * 1.5
        for obj in frame_data["objects"]:
            trk_id = obj["id"]
            if trk_id in inroom and not show_inroom_gaze:
                continue

            gaze = gaze_info.get((frame_data["frame"], trk_id))
            if gaze is None:
                continue

            color = _get_track_color(trk_id, inroom, track_colors, predefined_colors)
            ox, oy, dx, dy = gaze
            tri = _gaze_triangle((ox, oy), (dx, dy), half_angle_deg, length=tri_len).astype(int)

            tri_overlay = np.zeros_like(frame, dtype=np.uint8)
            cv2.fillConvexPoly(tri_overlay, tri, color)
            cv2.addWeighted(tri_overlay, alpha, frame, 1.0, 0, dst=frame)

    return out_path, draw


def annotate_camera_video(
    tracker_output: List[Dict],
    frame_rate: int,
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    gaze_conf_threshold: float = 0.3,
    *,
    video_path: Optional[str] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
):
    annotate_camera_videos_combined(
        tracker_output,
        frame_rate,
        [camera_tracking_overlay_spec(output_directory, video_basename, inroom_ids, gaze_conf_threshold)],
        video_path=video_path,
        start_frame=start_frame,
        end_frame=end_frame,
    )


def annotate_camera_with_gaze_triangle(
    tracker_output: List[Dict],
    gaze_info: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    frame_rate: int,
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    half_angle_deg: float = 30.0,
    alpha: float = 0.2,
    show_inroom_gaze: bool = True,
    *,
    video_path: Optional[str] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
):
    annotate_camera_videos_combined(
        tracker_output,
        frame_rate,
        [
            gaze_triangle_overlay_spec(
                gaze_info,
                output_directory,
                video_basename,
                inroom_ids,
                half_angle_deg,
                alpha,
                show_inroom_gaze,
            )
        ],
        video_path=video_path,
        start_frame=start_frame,
        end_frame=end_frame,
    )


# ----------------------------------------------------------------------
# Map-view annotations
# ----------------------------------------------------------------------


def annotate_map_video(
    map_image: np.ndarray,
    all_map_points: List[Tuple[int, int, float, float]],
    frame_rate: int,
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    total_frames: Optional[int] = None,
    *,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    orientation_by_frame: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
):
    """Trajectory map video. When ``orientation_by_frame`` maps
    ``(frame, track_id) -> (dx, dy)`` (unit map-space muzzle bearings from the
    POD-orientation family), each tracked member additionally gets a
    translucent black-bordered "person orientation" arrowhead at their
    current position. Only the live arrow is drawn — orientation history is
    deliberately NOT stamped into the trail (it cluttered the map)."""
    from .orientation import draw_orientation_arrow

    inroom_ids = _normalize_inroom_ids(inroom_ids)
    predefined_colors, track_colors = _build_track_color_cache()

    map_out = os.path.join(output_directory, f"{video_basename}_Tracking_Map.mp4")
    h, w = map_image.shape[:2]
    writer = cv2.VideoWriter(map_out, cv2.VideoWriter_fourcc(*"avc1"), frame_rate, (w, h))

    points_per_frame: Dict[int, List[Tuple[int, float, float]]] = {}
    for frm, tid, mx, my in all_map_points:
        points_per_frame.setdefault(frm, []).append((tid, mx, my))

    max_frame = total_frames if total_frames is not None else (max(points_per_frame.keys()) if points_per_frame else 0)
    permanent_vis = map_image.copy()
    last_pos: Dict[int, Tuple[float, float]] = {}

    for frame_num in _windowed_frame_range(max_frame, start_frame, end_frame):
        temp_vis = permanent_vis.copy()
        for tid, mx, my in points_per_frame.get(frame_num, []):
            color = _get_track_color(tid, inroom_ids, track_colors, predefined_colors)
            _draw_point_with_border(temp_vis, (int(mx), int(my)), 8, color)

            if orientation_by_frame:
                d = orientation_by_frame.get((frame_num, tid))
                if d is not None:
                    draw_orientation_arrow(temp_vis, (mx, my), d, color,
                                           size=26.0, alpha=0.55, border=2)

            if tid not in inroom_ids:
                prev = last_pos.get(tid)
                if prev is not None:
                    cv2.line(permanent_vis, (int(prev[0]), int(prev[1])), (int(mx), int(my)), color, 2)
                last_pos[tid] = (mx, my)

        writer.write(temp_vis)

    writer.release()


# ----------------------------------------------------------------------
# Cache writers
# ----------------------------------------------------------------------


def save_position_cache(
    all_map_points: List[Tuple[int, int, float, float]],
    output_directory: str,
    video_basename: str,
):
    cache_path = os.path.join(output_directory, f"{video_basename}_PositionCache.txt")
    with open(cache_path, "w") as f:
        f.write("frame,id,mapX,mapY\n")
        for frm, tid, mx, my in all_map_points:
            f.write(f"{frm},{tid},{mx},{my}\n")


def save_gaze_cache(
    gaze_info: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    output_directory: str,
    video_basename: str,
):
    cache_path = os.path.join(output_directory, f"{video_basename}_GazeCache.txt")
    with open(cache_path, "w") as f:
        f.write("frame,id,ox,oy,dx,dy\n")
        for (frm, tid), (ox, oy, dx, dy) in sorted(gaze_info.items()):
            f.write(f"{frm},{tid},{ox},{oy},{dx},{dy}\n")


def save_metrics_cache(
    metrics: Iterable[Dict[str, Any]],
    output_directory: str,
    video_basename: str,
) -> None:
    os.makedirs(output_directory, exist_ok=True)
    cache_path = os.path.join(output_directory, f"{video_basename}_Metrics.csv")
    with open(cache_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric_name", "score"])
        for entry in metrics:
            writer.writerow([entry["metric_name"], entry["score"]])


# ----------------------------------------------------------------------
# Threat clearance
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Map gaze / coverage
# ----------------------------------------------------------------------


def annotate_map_with_gaze(
    map_image: np.ndarray,
    pixel_mapper,
    gaze_info: Dict[Tuple[int, int], Tuple[float, float, float, float]],
    room_boundary_coords: List[Tuple[float, float]],
    frame_rate: int,
    output_directory: str,
    video_basename: str,
    inroom_ids: List[int] = None,
    show_inroom_gaze: bool = True,
    half_angle_deg: float = 20.0,
    alpha: float = 0.3,
    enable_alpha: bool = True,
    enable_fill: bool = True,
    enable_boundary: bool = True,
    total_frames: Optional[int] = None,
    accumulated_clear: bool = False,
    *,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
):
    inroom_ids = _normalize_inroom_ids(inroom_ids)

    gaze_by_frame: Dict[int, List[Tuple[int, Tuple[float, float, float, float]]]] = {}
    for (fidx, tid), g in gaze_info.items():
        gaze_by_frame.setdefault(fidx, []).append((tid, g))

    room_polygon = Polygon(room_boundary_coords)
    max_frame = total_frames if total_frames is not None else (
        max(frame_idx for (frame_idx, _) in gaze_info.keys()) if gaze_info else None
    )
    if max_frame is None:
        raise ValueError("`total_frames` must be provided if `gaze_info` is empty.")

    predefined_colors, track_colors = _build_track_color_cache()

    xs = [pt[0] for pt in room_boundary_coords]
    ys = [pt[1] for pt in room_boundary_coords]
    width = max(xs) - min(xs)
    height = max(ys) - min(ys)
    diag_px = math.hypot(width, height)
    length_map = diag_px * 1.5

    os.makedirs(output_directory, exist_ok=True)
    output_name = f"{video_basename}_Gaze_MapCleared.mp4" if accumulated_clear else f"{video_basename}_Gaze_Map.mp4"
    video_path = os.path.join(output_directory, output_name)
    map_h, map_w = map_image.shape[:2]
    writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"avc1"), frame_rate, (map_w, map_h))

    if accumulated_clear:
        room_mask = np.zeros((map_h, map_w), dtype=np.uint8)
        room_poly_xy = np.array(room_boundary_coords, dtype=np.int32)
        cv2.fillPoly(room_mask, [room_poly_xy], 1)
        covered_mask = np.zeros((map_h, map_w), dtype=np.uint8)

        for frame_idx in _windowed_frame_range(max_frame, start_frame, end_frame):
            for trk_id, (ox_px, oy_px, dx, dy) in gaze_by_frame.get(frame_idx, []):
                if trk_id in inroom_ids:
                    continue

                o_xy = _pm_xy(pixel_mapper, (ox_px, oy_px))
                ref_xy = _pm_xy(pixel_mapper, (ox_px + dx, oy_px + dy))
                if o_xy is None or ref_xy is None:
                    continue

                o_map_x, o_map_y = o_xy
                ref_map_x, ref_map_y = ref_xy
                dir_map = np.array([ref_map_x - o_map_x, ref_map_y - o_map_y], dtype=np.float32)
                norm_dir = np.linalg.norm(dir_map)
                if norm_dir == 0:
                    continue
                dir_map /= norm_dir

                tri_map = _gaze_triangle((o_map_x, o_map_y), tuple(dir_map.tolist()), half_angle_deg, length_map)
                tri_polygon = Polygon([(float(pt[0]), float(pt[1])) for pt in tri_map])
                clipped = safe_intersection(tri_polygon, room_polygon)
                if clipped is None or clipped.is_empty:
                    continue

                polys = _extract_polygons(clipped)
                if not polys:
                    continue

                for sub_poly in polys:
                    coords = np.array(list(sub_poly.exterior.coords), dtype=np.int32)
                    temp_mask = np.zeros((map_h, map_w), dtype=np.uint8)
                    cv2.fillConvexPoly(temp_mask, coords, 1)
                    covered_mask |= (temp_mask & room_mask)

            visible_frame = map_image.copy()
            black_overlay = np.zeros_like(map_image, dtype=np.uint8)
            cv2.fillPoly(black_overlay, [room_poly_xy], (0, 0, 0))
            blurred_overlay = cv2.GaussianBlur(black_overlay, (51, 51), sigmaX=0, sigmaY=0)

            mask_uncovered = ((room_mask == 1) & (covered_mask == 0)).astype(np.uint8)
            mask_uncovered_3ch = cv2.merge([mask_uncovered, mask_uncovered, mask_uncovered])
            alpha_blur = 0.6
            blend = cv2.addWeighted(visible_frame, 1.0 - alpha_blur, blurred_overlay, alpha_blur, 0)
            visible_frame[mask_uncovered_3ch.astype(bool)] = blend[mask_uncovered_3ch.astype(bool)]

            for trk_id, (ox_px, oy_px, dx, dy) in gaze_by_frame.get(frame_idx, []):
                if trk_id in inroom_ids and not show_inroom_gaze:
                    continue

                color = _get_track_color(trk_id, inroom_ids, track_colors, predefined_colors)

                o_xy = _pm_xy(pixel_mapper, (ox_px, oy_px))
                ref_xy = _pm_xy(pixel_mapper, (ox_px + dx, oy_px + dy))
                if o_xy is None or ref_xy is None:
                    continue

                o_map_x, o_map_y = o_xy
                ref_map_x, ref_map_y = ref_xy
                dir_map = np.array([ref_map_x - o_map_x, ref_map_y - o_map_y], dtype=np.float32)
                norm_dir = np.linalg.norm(dir_map)
                if norm_dir == 0:
                    continue
                dir_map /= norm_dir

                tri_map = _gaze_triangle((o_map_x, o_map_y), tuple(dir_map.tolist()), half_angle_deg, length_map)
                tri_polygon = Polygon([(int(pt[0]), int(pt[1])) for pt in tri_map])
                clipped = safe_intersection(tri_polygon, room_polygon)
                if clipped is None or clipped.is_empty:
                    continue

                polys = _extract_polygons(clipped)
                if not polys:
                    continue

                for sub_poly in polys:
                    coords = np.array(list(sub_poly.exterior.coords), dtype=np.int32)
                    tri_overlay = np.zeros_like(visible_frame, dtype=np.uint8)
                    if enable_fill:
                        cv2.fillConvexPoly(tri_overlay, coords, color)
                        if enable_alpha:
                            cv2.addWeighted(tri_overlay, alpha, visible_frame, 1.0, 0, dst=visible_frame)
                        else:
                            tri_mask = np.any(tri_overlay != 0, axis=2)
                            visible_frame[tri_mask] = tri_overlay[tri_mask]
                        if enable_boundary:
                            _draw_dotted_polygon(visible_frame, coords, color, thickness=2)
                    else:
                        _draw_dotted_polygon(tri_overlay, coords, color, thickness=2)
                        tri_mask = np.any(tri_overlay != 0, axis=2)
                        visible_frame[tri_mask] = tri_overlay[tri_mask]

            writer.write(visible_frame)

        writer.release()
        return

    for frame_idx in _windowed_frame_range(max_frame, start_frame, end_frame):
        base_map = map_image.copy()
        for trk_id, (ox_px, oy_px, dx, dy) in gaze_by_frame.get(frame_idx, []):
            if trk_id in inroom_ids and not show_inroom_gaze:
                continue

            color = _get_track_color(trk_id, inroom_ids, track_colors, predefined_colors)

            o_xy = _pm_xy(pixel_mapper, (ox_px, oy_px))
            ref_xy = _pm_xy(pixel_mapper, (ox_px + dx, oy_px + dy))
            if o_xy is None or ref_xy is None:
                continue

            o_map_x, o_map_y = o_xy
            ref_map_x, ref_map_y = ref_xy
            dir_map = np.array([ref_map_x - o_map_x, ref_map_y - o_map_y], dtype=np.float32)
            norm_dir = np.linalg.norm(dir_map)
            if norm_dir == 0:
                continue
            dir_map /= norm_dir

            tri_map = _gaze_triangle((o_map_x, o_map_y), tuple(dir_map.tolist()), half_angle_deg, length_map)
            tri_polygon = Polygon([(float(pt[0]), float(pt[1])) for pt in tri_map])
            clipped = safe_intersection(tri_polygon, room_polygon)
            if clipped is None or clipped.is_empty:
                continue

            polys = _extract_polygons(clipped)
            if not polys:
                continue

            for sub_poly in polys:
                poly_xy = np.array(list(sub_poly.exterior.coords), dtype=np.int32)
                tri_overlay = np.zeros_like(base_map, dtype=np.uint8)
                if enable_fill:
                    cv2.fillConvexPoly(tri_overlay, poly_xy, color)
                    if enable_alpha:
                        cv2.addWeighted(tri_overlay, alpha, base_map, 1.0, 0, dst=base_map)
                    else:
                        tri_mask = np.any(tri_overlay != 0, axis=2)
                        base_map[tri_mask] = tri_overlay[tri_mask]
                    if enable_boundary:
                        _draw_dotted_polygon(base_map, poly_xy, color, thickness=2)
                else:
                    _draw_dotted_polygon(tri_overlay, poly_xy, color, thickness=2)
                    tri_mask = np.any(tri_overlay != 0, axis=2)
                    base_map[tri_mask] = tri_overlay[tri_mask]

        writer.write(base_map)

    writer.release()


# ----------------------------------------------------------------------
# POD helpers
# ----------------------------------------------------------------------


