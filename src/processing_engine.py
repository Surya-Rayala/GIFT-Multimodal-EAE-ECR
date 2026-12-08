import json
import logging
import os
import sys
import threading
import time
import warnings
from typing import Any, Dict, List, Optional, Tuple

# torchvision's image extension imports a host libjpeg.9.dylib that the conda
# stack does not ship — we never use ``torchvision.io``, so silence its
# import-time warning before the first transitive import of torchvision.
warnings.filterwarnings(
    "ignore",
    message="Failed to load image Python extension.*",
    category=UserWarning,
)
# The vendored tracker imports the deprecated pkg_resources at import time.
warnings.filterwarnings("ignore", message="pkg_resources is deprecated.*", category=UserWarning)

import cv2
import numpy as np
from libs.giftpose.adapters import to_canonical
from libs.giftpose.inferencer import MMPoseInferencer
from shapely.geometry import Point, Polygon
from shapely.ops import nearest_points
from tqdm import tqdm

from libs.Track import OCSORT
from libs.Track.processing.utils import load_entry_polygons, load_pixel_mapper
from loguru import logger as _track_logger

# The vendored tracker logs through loguru at INFO (e.g. "Updated max
# observations"); keep only its errors so the terminal stays readable.
_track_logger.remove()
_track_logger.add(sys.stderr, level="ERROR")
from src.helper_functions import (
    annotate_camera_videos_combined,
    annotate_map_pod_video,
    annotate_map_pod_with_paths_video,
    annotate_map_video,
    annotate_map_with_gaze,
    camera_tracking_overlay_spec,
    clearance_overlay_spec,
    compute_gaze_vector,
    compute_room_coverage,
    compute_threat_clearance,
    gaze_triangle_overlay_spec,
    initialize_keypoint_indices,
    run_pod_analysis,
    save_gaze_cache,
    save_metrics_cache,
    save_position_cache,
    save_room_coverage_cache,
    save_threat_clearance_cache,
    tracking_with_clearance_overlay_spec,
)

from .metrics import *
from .metrics._shared import (
    after_drill_end_path, load_door_axes, tracker_output_until, tracks_until,
)
from .metrics.context import MetricContext
from .metrics.metric import AbstractMetric
from .analysis import build_analysis_session
from .orientation import (
    compute_pod_data,
    pod_data_public,
    render_pod_sectors_png,
    save_orientation_cache,
    save_pod_camera_frame,
)
from .utils.audio import attach_audio_in_place, has_audio_stream
from .utils.config import load_config, load_vmeta
from .utils.media_source import is_stream_url, redact_url, safe_basename
from .session_control import SessionControl, place_presses
from .utils.stream_ingest import StreamError, StreamIngest
from .utils.run_info import load_run_info, make_run_id, save_run_info
from .utils.run_metadata import load_run_metadata, save_run_metadata
from .utils.drill_window import (
    GRACE_TAIL_SEC,
    DrillWindow,
    call_end_frame,
    compute_drill_window,
    find_drill_start_frame,
    save_drill_window_sidecar,
)
from .utils.torch_memory import free_torch_memory
from .utils.transcode import transcode
from .utils.transcription import save_transcription_sidecar
from .utils.video import count_video_frames, get_video_framerate
from .utils.vmeta import generate_vmeta

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

logging.getLogger("libs.Track.trackers.basetracker").setLevel(logging.ERROR)


# Frame-count stand-in for a live stream (no known length) wherever an upper
# bound is required up front; windows are clamped to the frames actually
# processed once the stream ends.
STREAM_FRAME_SENTINEL = 10 ** 9


def _file_frames(vs: "cv2.VideoCapture", frame_total: int):
    """File input: ``(frame_num, frame, None)`` for frames 1..frame_total."""
    for frame_num in range(1, frame_total + 1):
        ret, frame = vs.read()
        if not ret or frame is None:
            return
        yield frame_num, frame, None


# Files a run writes as ``{basename}<suffix>``. A re-run into the same folder
# removes them first, so nothing a run does not regenerate (no entry → no
# transcript, no POD → no POD images, overlays switched off) is left behind to
# be shown with the new results. Instructor edits
# (``_AnalysisOverrides.json``) and stream files (handled by the stream
# session) are not in the list.
_RUN_ARTIFACT_SUFFIXES = (
    "_Analysis.json", "_DrillWindow.json", "_Transcription.json", "_denoised.wav",
    "_prepass_audio.wav", "_Metrics.csv", "_RunMetadata.json", "_TrackerOutput.json",
    "_PositionCache.txt", "_GazeCache.txt", "_OrientationCache.txt", "_PodCache.txt",
    "_TrackerOutput_AfterDrillEnd.json", "_PositionCache_AfterDrillEnd.txt",
    "_PodOrientation.json", "_RoomCoverageCache.txt", "_ThreatClearanceCache.txt",
    "_POD_Sectors.png", "_POD_CameraFrame.png",
    "_Tracking_Overlays.mp4", "_Tracking_Map.mp4", "_Tracking_Map_Orientation.mp4",
    "_Tracking_WithClearance.mp4", "_Tracking_PodAreas.mp4", "_Tracking_PodAreasWithTrails.mp4",
    "_Clearance_Callouts.mp4", "_Gaze_Triangles.mp4", "_Gaze_Map.mp4", "_Gaze_MapCleared.mp4",
    "_Pose3D_Skeletons.mp4",
)


def _clear_previous_run(output_dir: str, basename: str) -> None:
    removed = 0
    for suffix in _RUN_ARTIFACT_SUFFIXES:
        try:
            os.remove(os.path.join(output_dir, f"{basename}{suffix}"))
            removed += 1
        except OSError:
            pass
    if removed:
        logging.info("Removed %d artifact(s) of a previous %s run in %s.", removed, basename, output_dir)


def _say(msg: str) -> None:
    """One line of run progress, printed above an active progress bar rather
    than through it."""
    tqdm.write(msg, file=sys.stderr)


def _elapsed(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m}m {s:02d}s" if m else f"{s}s"


class _FrameProgress:
    """The frame loop's one terminal line: frames, media time and processing
    speed, and for a live stream how far processing runs behind what has
    arrived (the stream is buffered to disk, so falling behind loses nothing)."""

    def __init__(self, frames, *, title: str, total: Optional[int], fps: float, stream=None,
                 on_update=None) -> None:
        self.fps = float(fps or 30.0)
        self.stream = stream
        self.on_update = on_update
        self.bar = tqdm(frames, total=total, desc=title, unit=" frames",
                        dynamic_ncols=True, mininterval=0.5, file=sys.stderr)

    def __iter__(self):
        return iter(self.bar)

    def update(self, frame_num: int) -> None:
        if frame_num % 15:
            return
        t = frame_num / self.fps
        info = f"t={t:.1f}s"
        behind = None
        if self.stream is not None:
            received = self.stream.timeline.duration_sec
            if received > 0:
                behind = max(0.0, received - t)
                info += f", {behind:.1f}s behind live"
        self.bar.set_postfix_str(info, refresh=False)
        if self.on_update is not None:
            self.on_update(t, behind)

    def close(self, frames_done: int, finished: bool) -> None:
        self.bar.n = frames_done  # a break skips counting the last frame
        if finished and self.bar.total and self.bar.n < self.bar.total:
            # Stopped at the drill end, or the container counted frames its
            # edit list drops: nothing is left to do, so show it complete.
            self.bar.total = self.bar.n
        self.bar.refresh()
        self.bar.close()


def _build_speech_models(config: Dict[str, Any]):
    """Load the ASR session (and the denoiser if enabled) for the drill-end
    locator: ``(asr, denoise_or_None)``."""
    from .utils.asr_session import build_session
    session = build_session(config)
    session.load()
    denoise_session = None
    if bool(config.get("enable_denoise", False)):
        try:
            from .utils.denoise import DenoiseSession
            denoise_session = DenoiseSession(
                model_name="dns48",
                dry=float(config.get("denoise_dry", 0.5)),
                device=config.get("denoise_device") or config.get("transcription_device", "cpu"),
            )
            denoise_session.load()
        except Exception:
            logging.warning("Denoise session init failed; continuing without denoise.", exc_info=True)
            denoise_session = None
    return session, denoise_session


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _extras_key(kps: np.ndarray) -> tuple:
    """Stable per-detection key for re-attaching extended-keypoint metadata
    after the tracker pass. Built from the canonical block's first rows,
    rounded so float32/float64 round-trips through the tracker still match.
    """
    arr = np.asarray(kps, dtype=np.float64)
    return tuple(np.round(arr[:5, :2], 2).ravel().tolist())


VIS_VMETA_SUFFIX: Dict[str, str] = {
    "annotate_camera_video": "_Tracking_Overlays",
    "annotate_camera_with_gaze_triangle": "_Gaze_Triangles",
    "annotate_clearance_video": "_Clearance_Callouts",
    "annotate_camera_tracking_with_clearance": "_Tracking_WithClearance",
    "annotate_map_video": "_Tracking_Map",
    "annotate_map_pod_video": "_Tracking_PodAreas",
    "annotate_map_pod_with_paths_video": "_Tracking_PodAreasWithTrails",
    "annotate_map_with_gaze": "_Gaze_MapCleared",
}

DEFAULT_ENABLED_VISUALIZATIONS: List[str] = [
    # Visualizations produced on every run, regardless of which metrics are
    # active. Each one declares its compute dependencies in
    # ``VIS_COMPUTE_DEPS`` below — enabling a viz here automatically pulls
    # in the helpers it needs. Plain camera/map tracking is dependency-free;
    # the gaze pair only needs the per-frame gaze vectors that the pose
    # loop already produces, so it's free to keep on.
    "annotate_camera_video",
    "annotate_map_video",
    "annotate_camera_with_gaze_triangle",
    "annotate_map_with_gaze",
]

# Master toggle for which metrics run during ``ProcessingEngine.__assess()``.
# Disabled entries keep their class definitions intact (still imported via
# ``from .metrics import *``) so re-enabling is a one-line flip here. The
# downstream heavy-compute helpers (POD analysis, threat clearance, room
# coverage) are gated below against METRIC_COMPUTE_DEPS so flipping a metric
# back on automatically restores its inputs.
ENABLED_METRICS: Dict[str, bool] = {
    "EntranceVectors_Metric": True,
    "EntranceHesitation_Metric": True,
    "TotalEntryTime_Metric": True,
    "MoveAlongWall_Metric": True,
    "PodSectorCoverage_Metric": True,
    "PodMutualFacing_Metric": True,
    "IdentifyAndCapturePods_Metric": False,
    "CapturePodTime_Metric": False,
    "ThreatClearance_Metric": False,
    "TeammateCoverage_Metric": False,
    "ThreatCoverage_Metric": False,
    "RoomCoverage_Metric": False,
    "TotalRoomCoverageTime_Metric": False,
}

# Compute families — each name is a feature flag that, when True, makes the
# corresponding helper run inside ``__assess``. The dependency maps below
# resolve to a set of these names per active metric / visualization.
#
#   "pod"              → run_pod_analysis (assignment, dynamic_work_areas,
#                        pod_capture_data; populates context.pod_capture)
#   "threat_clearance" → compute_threat_clearance (clearance_map; populates
#                        context.threat_clearance)
#   "room_coverage"    → compute_room_coverage (coverage_data; populates
#                        context.room_coverage)
#
# Future compute families: declare the constant here, give it a gating
# branch in ``__assess``, and add it to whichever metrics / visualizations
# need it.
METRIC_COMPUTE_DEPS: Dict[str, frozenset] = {
    "EntranceVectors_Metric": frozenset(),
    "EntranceHesitation_Metric": frozenset(),
    "TotalEntryTime_Metric": frozenset(),
    # The POD-orientation family runs unconditionally when its metrics are
    # enabled (pure numpy over tracker output — no heavy video/gaze pass).
    "PodSectorCoverage_Metric": frozenset(),
    "PodMutualFacing_Metric": frozenset(),
    # MoveAlongWall reads pod_capture for per-track end-frames but treats it
    # as optional (empty dict → full scoring window). Per product spec wall
    # adherence is scored from frame 1 → drill_end_frame, so we deliberately
    # don't pull POD in for it.
    "MoveAlongWall_Metric": frozenset(),
    "IdentifyAndCapturePods_Metric": frozenset({"pod"}),
    "CapturePodTime_Metric": frozenset({"pod"}),
    "ThreatClearance_Metric": frozenset({"threat_clearance"}),
    "TeammateCoverage_Metric": frozenset({"room_coverage"}),
    "ThreatCoverage_Metric": frozenset({"room_coverage"}),
    "RoomCoverage_Metric": frozenset({"room_coverage"}),
    "TotalRoomCoverageTime_Metric": frozenset({"room_coverage"}),
}

VIS_COMPUTE_DEPS: Dict[str, frozenset] = {
    "annotate_camera_video": frozenset(),
    "annotate_camera_with_gaze_triangle": frozenset(),
    "annotate_map_video": frozenset(),
    "annotate_map_with_gaze": frozenset(),
    "annotate_clearance_video": frozenset({"threat_clearance"}),
    "annotate_camera_tracking_with_clearance": frozenset({"threat_clearance"}),
    "annotate_map_pod_video": frozenset({"pod"}),
    "annotate_map_pod_with_paths_video": frozenset({"pod"}),
}


# Human-readable labels for the comparison payload. Keyed by upper-snake metric
# id as understood by ``compare_expert``.
_COMPARE_METRIC_LABELS: Dict[str, str] = {
    "ENTRANCE_HESITATION": "Entrance Hesitation",
    "ENTRANCE_VECTORS": "Entrance Vectors",
    "STAY_ALONG_WALL": "Stay Along Wall",
    "IDENTIFY_AND_HOLD_DESIGNATED_AREA": "Hold Designated Area",
    "TOTAL_TIME_OF_ENTRY": "Total Time of Entry",
    "IDENTIFY_AND_CAPTURE_POD": "Identify & Capture PODs",
    "POD_CAPTURE_TIME": "POD Capture Time",
    "THREAT_CLEARANCE": "Threat Clearance",
    "TEAMMATE_COVERAGE": "Teammate Coverage",
    "THREAT_COVERAGE": "Threat Coverage",
    "FLOOR_COVERAGE": "Floor Coverage",
    "TOTAL_FLOOR_COVERAGE_TIME": "Total Floor Coverage Time",
}


# Default visualization captions per metric id. Two-image metrics use
# ("current", "other") tuple ordering; one-image metrics use a single string.
# Layman-friendly, no jargon. Each caption is written from the trainee's POV.
_COMPARE_CAPTIONS: Dict[str, Tuple[str, ...]] = {
    "ENTRANCE_VECTORS": (
        "Your team's entry directions. Each arrow shows where one teammate was facing as they crossed the door.",
        "The reference team's entry directions. Compare how the arrows fan out across sides.",
    ),
    "ENTRANCE_HESITATION": (
        "Pause time at the door per entrant — shorter bars are better. Your run vs the reference are overlaid for direct comparison.",
    ),
    "TOTAL_TIME_OF_ENTRY": (
        "Total elapsed time from the first to the last entrant. Shorter is generally better.",
    ),
    "STAY_ALONG_WALL": (
        "Your team's paths from door to first position. Lines staying close to the walls (the shaded safe band) are preferred.",
        "The reference team's paths along the wall.",
    ),
    "IDENTIFY_AND_CAPTURE_POD": (
        "Which Points-Of-Domination (PODs) your team identified and reached.",
        "The reference team's POD coverage.",
    ),
    "IDENTIFY_AND_HOLD_DESIGNATED_AREA": (
        "Designated areas your team held over the drill.",
        "The reference team's designated-area coverage.",
    ),
    "POD_CAPTURE_TIME": (
        "Time-to-capture for each POD. Shorter bars are better.",
    ),
    "THREAT_CLEARANCE": (
        "Where and when threats were cleared during the drill.",
    ),
    "THREAT_COVERAGE": (
        "Visual coverage of threats over time.",
    ),
    "TEAMMATE_COVERAGE": (
        "How well teammates covered each other's sectors.",
    ),
    "FLOOR_COVERAGE": (
        "Heatmap of where the room was visually swept. Brighter areas were attended to more.",
    ),
    "TOTAL_FLOOR_COVERAGE_TIME": (
        "How long the floor was under visual coverage. Longer / fuller is better.",
    ),
}


def _read_metrics_csv(run_dir: str) -> Dict[str, float]:
    """Return ``{metric_name: score}`` from a run folder's ``*_Metrics.csv``.

    Used to populate the comparison payload with the score the live engine
    actually computed, without re-running ``metric.getFinalScore`` against
    cached data.
    """
    import csv as _csv
    import glob as _glob

    matches = _glob.glob(os.path.join(run_dir, "*_Metrics.csv"))
    if not matches:
        return {}
    matches.sort(key=os.path.getmtime, reverse=True)
    out: Dict[str, float] = {}
    try:
        with open(matches[0], "r", encoding="utf-8", newline="") as fh:
            reader = _csv.DictReader(fh)
            for row in reader:
                name = (row.get("metric_name") or "").strip()
                if not name:
                    continue
                try:
                    out[name] = float(row.get("score") or 0.0)
                except (TypeError, ValueError):
                    pass
    except OSError:
        return {}
    return out


def _harvest_visualizations(
    legacy: Dict[str, object],
    metric_id: str,
    source_dir: str,
    output_dir: str,
) -> List[Dict[str, object]]:
    """Move legacy comparison images out of the run folder into ``output_dir``.

    The legacy ``expertCompare`` return dict carries image paths under various
    keys (``ImgLocation``, ``ReferenceImageLocation``, ``TraineeImageLocation``).
    We move each into ``output_dir`` and pair it with a per-metric caption so
    the viewer never sees the verbose legacy ``Text`` / ``TxtLocation`` fields.
    """
    import shutil as _shutil

    if not isinstance(legacy, dict):
        return []

    captions = _COMPARE_CAPTIONS.get(metric_id, ())

    def _emit(src: Optional[str], default_label: str, caption_idx: int) -> Optional[Dict[str, object]]:
        if not isinstance(src, str) or not src:
            return None
        if not os.path.isfile(src):
            return None
        dest = os.path.join(output_dir, os.path.basename(src))
        try:
            if os.path.abspath(src) != os.path.abspath(dest):
                _shutil.move(src, dest)
        except OSError:
            try:
                _shutil.copyfile(src, dest)
            except OSError:
                return None
        caption = captions[caption_idx] if caption_idx < len(captions) else ""
        return {
            "image_path": os.path.abspath(dest),
            "label": default_label,
            "caption": caption,
        }

    out: List[Dict[str, object]] = []
    trainee_img = legacy.get("TraineeImageLocation") or legacy.get("ImgLocation")
    reference_img = legacy.get("ReferenceImageLocation")

    if trainee_img and reference_img:
        a = _emit(trainee_img, "Your run", 0)
        b = _emit(reference_img, "Reference", 1)
        if a is not None:
            out.append(a)
        if b is not None:
            out.append(b)
    elif trainee_img:
        a = _emit(trainee_img, "Comparison", 0)
        if a is not None:
            out.append(a)

    # Discard any legacy TXT dumps to keep the run folder clean and avoid
    # leaking the verbose tabular content into the new payload.
    txt = legacy.get("TxtLocation")
    if isinstance(txt, str) and os.path.isfile(txt):
        try:
            os.remove(txt)
        except OSError:
            pass

    return out


class ProcessingEngine:
    def __init__(self, force_transcode: bool = False, config=None):
        self.force_transcode = force_transcode
        self.metrics = []
        self.processed_vmetas = set()
        self.playback_time = 0
        self.metric_names = set()
        self.output_directory = ""
        self.video_basename = ""
        self.writeXML = True
        self.config = config if config is not None else None
        # Live-stream sessions: recorders armed ahead of their turn (keyed by
        # abs vmeta path) and the one being processed now.
        self._stream_ingests: Dict[str, StreamIngest] = {}
        self.stream: Optional[StreamIngest] = None
        # Title-derived artifact basenames, unique per output folder.
        self._basenames: Dict[str, str] = {}
        self._used_basenames: Dict[str, set] = {}
        # Instructor start/stop of stream sessions (see session_control.py).
        # One mt_initialize at a time; presses arrive on other server threads.
        self.session = SessionControl()
        self._run_lock = threading.Lock()
        self.start_streams_now = False   # local runs: begin without a press
        self._preloaded_speech: Optional[Tuple[Any, Any]] = None
        logging.debug("Ready to receive requests.")

    def _output_basename(self, vmeta_path: str, title: str, output_path: str) -> str:
        """Artifact file stem for a vmeta: its title, made filesystem-safe.

        Never derived from the video location (a stream URL would yield names
        like ``1234?pkt_size=1316_Analysis.json``). Two vmetas with the same
        title writing into the same folder get ``_2``, ``_3``… so neither
        overwrites the other's artifacts.
        """
        key = os.path.abspath(vmeta_path)
        if key in self._basenames:
            return self._basenames[key]
        base = safe_basename(title)
        used = self._used_basenames.setdefault(os.path.abspath(output_path), set())
        name, n = base, 2
        while name in used:
            name = f"{base}_{n}"
            n += 1
        used.add(name)
        self._basenames[key] = name
        return name

    def _prearm_streams(self, vmeta_paths, output_path) -> None:
        """Start receiving every stream vmeta of this request immediately.

        vmetas are processed one after another, but live streams (e.g. several
        GoPros) all start sending now — each gets its recorder before any
        processing so nothing a later stream sends in the meantime is lost.
        """
        for vmeta_path in vmeta_paths:
            key = os.path.abspath(vmeta_path)
            if vmeta_path in self.processed_vmetas or key in self._stream_ingests:
                continue
            try:
                cfg_path, video, _st, _role, title = load_vmeta(vmeta_path)
            except Exception:
                continue  # reported when its turn comes
            if not is_stream_url(video):
                continue
            try:
                base = self._output_basename(vmeta_path, title, output_path)
                ingest = StreamIngest(video, output_path, base, _read_json(cfg_path))
                self._stream_ingests[key] = ingest.start()
            except Exception:
                logging.exception("Could not start receiving %s", redact_url(video))

    def _close_streams(self) -> None:
        for ingest in [self.stream, *self._stream_ingests.values()]:
            if ingest is not None:
                try:
                    ingest.close()
                except Exception:
                    logging.warning("Stream cleanup failed", exc_info=True)
        self._stream_ingests.clear()
        self.stream = None

    @staticmethod
    def _resolve_pose_selection(config: dict) -> tuple[str, str]:
        """Resolve (pose_tag, pose_weights_path) from the pose-backend keys.

        Config surface (all optional — omitting every key reproduces the
        legacy behavior exactly):
          - ``pose_backend``: "body2d" (default) | "wholebody" | "pose3d"
          - ``pose_model_size``: "t"/"s"/"m"/"l"/"x" (meaning depends on the
            backend; body2d "x" = the project's fine-tuned checkpoint)
          - ``auto_download_models``: allow fetching official checkpoints
          - ``pose2d_config`` / ``pose2d_weights``: explicit architecture tag
            and weights — always win when the new keys are absent, and serve
            as the weights override when they are present (e.g. a future
            fine-tuned RTMW).
        """
        from libs.giftpose.registry import resolve_pose
        from libs.giftpose.weights.download import resolve_weights

        backend = str(config.get("pose_backend") or "body2d").lower()
        size = config.get("pose_model_size")
        auto_dl = bool(config.get("auto_download_models", False))

        legacy_tag = config.get("pose2d_config", "rtmpose-x-halpe26-384x288")
        legacy_weights = config.get("pose2d_weights", "models/pose.pth")

        if backend == "body2d" and size in (None, "", "x"):
            # Default path — identical to the pre-backend-selection engine.
            return legacy_tag, legacy_weights

        if backend == "body2d":
            tag = f"rtmpose-{size}-halpe26-256x192"
        elif backend == "wholebody":
            tag = f"rtmw-{size or 'l'}-cocktail14-133"
        elif backend == "pose3d":
            tag = f"rtmw3d-{size or 'l'}-cocktail14-133"
        else:
            raise ValueError(
                f"Unknown pose_backend {backend!r}; expected one of "
                f"'body2d', 'wholebody', 'pose3d'."
            )

        spec = resolve_pose(tag)  # raises with the supported-tag list
        # ``pose_backend_weights`` (dedicated key) overrides the registry
        # download for non-default backends — this is how a future fine-tuned
        # checkpoint for e.g. RTMW gets plugged in. ``pose2d_weights`` is
        # deliberately NOT reused here: it names the body2d default weights
        # (and is path-absolutized by load_config), so borrowing it would
        # feed a 26-kp checkpoint to a 133-kp architecture.
        weights = resolve_weights(
            spec,
            configured_path=config.get("pose_backend_weights"),
            models_dir="models",
            auto_download=auto_dl,
        )
        return tag, weights

    def _initialize_components(self, vmeta_path: Optional[str] = None):
        if vmeta_path is None:
            return

        # ``load_config`` already resolved point_mapping_path to absolute via
        # the central path-anchor registry; no further joining needed.
        self.mapper = load_pixel_mapper(
            self.config["point_mapping_path"],
            ransac_reproj_threshold=float(self.config.get("homography_ransac_thresh", 3.0)),
            confidence=float(self.config.get("homography_confidence", 0.999)),
            max_iters=int(self.config.get("homography_max_iters", 2000)),
        )

        # entry_polys_path is also pre-resolved by load_config.
        self.entry_polys = load_entry_polygons(self.config["entry_polys_path"])

        self.boundary = self.config.get("Boundary", None)
        if self.boundary is not None and not hasattr(self.boundary, "contains"):
            try:
                self.boundary = Polygon(self.boundary)
            except Exception:
                self.boundary = None

        initialize_keypoint_indices(self.config)

        # Single meaningful detection floor: the detector's NMS score_thr is tied
        # to ``box_conf_threshold`` (default 0.3, matching the OCSORT tracker's
        # det_thresh / entry_conf_threshold). The detector won't emit or
        # pose-estimate boxes weaker than the tracker would use anyway.
        box_conf_threshold = self.config.get("box_conf_threshold", 0.3)
        pose_tag, pose_weights = self._resolve_pose_selection(self.config)
        self.pose_tag = pose_tag
        # Keypoint layout produced by the pose backend. Everything downstream
        # of the canonical adapter always sees Halpe-26; this only controls
        # whether the adapter has any work to do ("halpe26" -> identity).
        from libs.giftpose.registry import resolve_pose as _resolve_pose_spec
        self.pose_meta = _resolve_pose_spec(pose_tag).meta
        self.inferencer = MMPoseInferencer(
            pose2d=pose_tag,
            pose2d_weights=pose_weights,
            device=self.config.get("device", "cpu"),
            det_model=self.config["det_model"],
            det_weights=self.config["det_weights"],
            det_cat_ids=self.config.get("det_cat_ids", (0,)),
            flip_test=self.config.get("flip_test"),
            compile_for_inference=self.config.get("compile_for_inference"),
            det_score_thr=box_conf_threshold,
            prefer_backend=self.config.get("prefer_backend"),
        )

        self.tracker = OCSORT(
            per_class=False,
            det_thresh=0.3,
            max_age=1000,
            min_hits=1,
            asso_threshold=0.6,
            delta_t=5,
            asso_func="diou",
            inertia=0.2,
            use_byte=True,
            pixel_mapper=self.mapper,
            limit_entry=True,
            entry_polys=self.entry_polys,
            entry_window_time=float("inf"),
            boundary=self.boundary,
            boundary_pad_pct=self.config.get("boundary_pad_pct", 0.05),
            track_enemy=self.config.get("track_enemy", True),
            entry_conf_threshold=0.3,
            # Duplicate-birth guard: a half-occluded person can yield two
            # differently-sized boxes (torso-only + full-body) whose mutual
            # IoU passes detector NMS; the surplus unmatched box must not be
            # born as a rival track that steals the identity. Fixed value,
            # deliberately not config-exposed.
            duplicate_birth_ioa=0.9,
        )

        self.box_conf_threshold = self.config.get("box_conf_threshold", 0.3)
        self.pose_conf_threshold = self.config.get("pose_conf_threshold", 0.5)
        self.device = self.config.get("device", "cpu")
        self.map_img = self.config.get("Map Image", None)
        self.keypoint_indices = self.config.get("keypoint_indices", None)

    def _release_inferencer(self) -> None:
        """Drop the detection/pose backend once the frame loop is done.

        The backend (detector + pose weights, runtime sessions/engines) is
        only used inside the per-frame loop; releasing it before
        transcription / annotation / metrics returns its RAM (and GPU cache)
        to the rest of the run. ``_initialize_components`` recreates it for
        the next vmeta.
        """
        self.inferencer = None
        free_torch_memory(getattr(self, "device", None))

    def _transcribe_audio_prepass(self, config: Dict[str, Any]) -> Optional[str]:
        """Static-video audio prepass (``streaming_transcription: false``).

        Extract the WHOLE audio in one ffmpeg call, optionally denoise it,
        transcribe it once, write the standard ``_Transcription.json`` sidecar
        (plus the ``_denoised.wav`` artifact), and release the ASR model —
        all BEFORE the vision loop starts, so nothing audio-related runs at
        peak load. Returns the sidecar path, or None on any failure (the
        caller falls back to the streaming path).
        """
        import time as _time
        t0 = _time.monotonic()
        try:
            from .utils.asr_session import build_session
            from .utils.audio import extract_audio_to_wav

            tmp_wav = os.path.join(
                self.output_directory, f"{self.video_basename}_prepass_audio.wav"
            )
            ok = extract_audio_to_wav(
                config["video_path"], tmp_wav, sample_rate=16000, channels=1
            )
            if not ok:
                return None
            try:
                import soundfile as sf
                audio, _sr = sf.read(tmp_wav, dtype="float32", always_2d=False)
            finally:
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass
            audio = np.asarray(audio, dtype=np.float32)
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if audio.size == 0:
                return None

            denoise_info = None
            if bool(config.get("enable_denoise", False)):
                try:
                    from .utils.denoise import DenoiseSession
                    dn = DenoiseSession(
                        model_name="dns48",
                        dry=float(config.get("denoise_dry", 0.5)),
                        device=config.get("denoise_device")
                        or config.get("transcription_device", "cpu"),
                    )
                    try:
                        den = dn.feed(audio)
                        tail = dn.flush()
                        parts = [p for p in (den, tail)
                                 if p is not None and getattr(p, "size", 0) > 0]
                        if parts:
                            audio = np.concatenate(parts)
                            wav_name = f"{self.video_basename}_denoised.wav"
                            import soundfile as sf
                            sf.write(
                                os.path.join(self.output_directory, wav_name),
                                audio, 16000, subtype="PCM_16",
                            )
                            denoise_info = {
                                "model": "dns48",
                                "dry": float(config.get("denoise_dry", 0.5)),
                                "audio_artifact": wav_name,
                                "start_sec": 0.0,
                            }
                    finally:
                        try:
                            dn.close()
                        except Exception:
                            pass
                except Exception:
                    logging.warning(
                        "Denoise prepass failed; transcribing raw audio.",
                        exc_info=True,
                    )

            session = build_session(config)
            try:
                segments = session.transcribe_audio(audio, offset_sec=0.0)
            finally:
                session.close()
            free_torch_memory(config.get("transcription_device", "cpu"))

            sidecar = save_transcription_sidecar(
                output_dir=self.output_directory,
                video_basename=self.video_basename,
                segments=segments,
                model=str(config.get("asr_backend", "parakeet")),
                language=config.get("transcription_language", "en"),
                aligned=True,
                audio_window={
                    "start_sec": 0.0,
                    "end_sec": round(audio.size / 16000.0, 3),
                },
                denoise=denoise_info,
            )
            path = sidecar if isinstance(sidecar, str) else os.path.join(
                self.output_directory, f"{self.video_basename}_Transcription.json"
            )
            logging.info(
                "Audio prepass complete: %d segments from %.1fs of audio in "
                "%.1fs — ASR model released before the vision loop.",
                len(segments), audio.size / 16000.0, _time.monotonic() - t0,
            )
            return path
        except Exception:
            logging.exception("Audio prepass failed.")
            return None

    def mt_initialize(self, messages, vmeta_paths, output_path):
        """Process the session's vmetas; return ``"ready"`` once results exist.

        Recorded videos are processed at once. For live streams the session
        first waits for an instructor's start press (``instructor_start``) and
        runs until the last instructor who started presses stop, then the
        results are computed. Returns ``"cancelled"`` when the session ended
        before anyone pressed start, ``"busy"`` while another request runs.
        """
        logging.debug(f"Received initialization message with {len(vmeta_paths)} vmeta files.")
        if not self._run_lock.acquire(blocking=False):
            logging.error("mt_initialize called while another request is running; refused.")
            return "busy"
        cancelled = False
        try:
            self._prearm_streams(vmeta_paths, output_path)
            if self._stream_ingests:
                self.session.arm(list(self._stream_ingests.values()))
                if self.start_streams_now:
                    self.session.start_now()
            for vmeta_path in vmeta_paths:
                if vmeta_path not in self.processed_vmetas:
                    logging.debug(f"Starting processing of {vmeta_path}...")
                    self.processed_vmetas.add(vmeta_path)
                    config = self.__load_config(vmeta_path, output_path)

                    self.config = config
                    self._initialize_components(vmeta_path)
                    if config.get("input_is_stream") and not self.__start_stream(config):
                        cancelled = True
                        break
                    self.metrics += self.__assess()
                else:
                    logging.debug(f"Vmeta file has previously been processed. Skipping: {vmeta_path}")

            if cancelled:
                return "cancelled"
            logging.debug("Finished Processing. Ready for metric queries.")
            return "ready"
        except Exception as e:
            logging.error("Unable to process the received vmeta files. Printing stack trace...")
            logging.error(e, exc_info=True)
            return "error"
        finally:
            # Never leave a recorder listening after the request (errors,
            # streams pre-armed but not reached).
            self._close_streams()
            self._release_preloaded_speech()
            self.session.finish(cancelled=cancelled)
            self._run_lock.release()

    # ------------------------------------------------------------------
    # Instructor control of stream sessions (XML-RPC; see STREAMING.md)
    # ------------------------------------------------------------------
    def instructor_start(self, instructor_id, press_time_ms=""):
        """An instructor pressed start. The first start begins the analysis."""
        return self.session.press("start", instructor_id, press_time_ms)

    def instructor_stop(self, instructor_id, press_time_ms=""):
        """An instructor pressed stop. The analysis ends when every instructor
        who pressed start has pressed stop."""
        return self.session.press("stop", instructor_id, press_time_ms)

    def session_status(self):
        """State of the current session (safe to poll)."""
        return self.session.status()

    def end_session(self):
        """End the session now: before the start it is cancelled; after it,
        the analysis finishes with results."""
        return self.session.end_session()

    def __parse_messages(self, messages):
        all_keys = set()
        fire_messages = []
        entity_state_messages = []

        for msg in messages:
            msg_dict = json.loads(msg)
            all_keys.update(msg_dict.keys())

            if "triggerSqueeze" in msg_dict:
                fire_messages.append(msg_dict)
            elif "appearance" in msg_dict:
                entity_state_messages.append(msg_dict)

        self.msg_keys = all_keys

    def __load_config(self, vmeta_path, output_path):
        config_path, video_path, start_time, role, title = load_vmeta(vmeta_path)
        config = load_config(config_path)
        config["start_time"] = start_time
        config["video_path"] = video_path
        config["output_path"] = output_path
        config["role"] = role
        config["title"] = title
        config["vmeta_path"] = os.path.abspath(vmeta_path)
        # Every artifact is named from the vmeta title, never the location.
        config["output_basename"] = self._output_basename(vmeta_path, title, output_path)
        self.stream = None
        if is_stream_url(video_path):
            return self.__load_stream(config, vmeta_path, video_path, output_path)
        config["input_is_stream"] = False
        if self.force_transcode:
            video_path = transcode(video_path)
        fps = get_video_framerate(video_path)
        if fps is None:
            fps = 30
        config["frame_rate"] = fps
        config["frame_time"] = int((1 / fps) * 1000)
        return config

    def __load_stream(self, config, vmeta_path, url, output_path):
        """Live-stream input: receive it and take fps/size from the stream.

        The recorder is usually already running (pre-armed by
        ``mt_initialize``). ``probe`` blocks until video arrives (up to
        ``stream_connect_timeout_sec``) and measures the real frame rate from
        the stream's metadata and timestamps — the config's ``frame_rate``
        is only a fallback, because the stream's rate can differ from the
        recording the room was set up with.
        """
        config["input_is_stream"] = True
        config["stream_url"] = url
        if self.force_transcode:
            logging.warning("force_transcode does not apply to stream input; ignored.")
        ingest = self._stream_ingests.pop(os.path.abspath(vmeta_path), None)
        if ingest is None:
            ingest = StreamIngest(url, output_path, config["output_basename"], config).start()
        self.stream = ingest
        return config

    def __start_stream(self, config) -> bool:
        """Wait for the instructor's start (the models are loaded meanwhile),
        then for the stream itself. False when the session was cancelled."""
        ingest = self.stream
        title = config["output_basename"]
        if self.session.state == "waiting":
            self._preload_speech(config)
            _say(f"{title}: ready - waiting for an instructor to press start "
                 f"(up to {_elapsed(ingest.settings.max_wait_sec)})...")
            if not self.session.wait_for_start(ingest.settings.max_wait_sec):
                _say(f"  no analysis: {self.session.end_reason or 'session cancelled'}")
                return False
            who = ", ".join(self.session.started_by) or "?"
            _say(f"  started by {who}")
        url = config.get("stream_url")
        _say(f"{title}: waiting for the stream on {redact_url(url)} "
             f"(up to {ingest.settings.connect_timeout_sec:.0f} s)...")
        try:
            info = ingest.probe()
        except StreamError as exc:
            try:
                with open(ingest.report_path, "w", encoding="utf-8") as fh:
                    json.dump({**ingest.report(0), "error": str(exc)}, fh, indent=2)
            except OSError:
                pass
            raise
        fps = float(ingest.fps or config.get("frame_rate") or 30.0)
        cfg_fps = config.get("frame_rate")
        if cfg_fps and abs(float(cfg_fps) - fps) / fps > 0.01:
            logging.warning(
                "Stream frame rate %.3f differs from the config's frame_rate %.3f; "
                "all frame/time conversions use the stream's rate.", fps, float(cfg_fps),
            )
        size = info.get("source_size") or ["?", "?"]
        _say(f"  receiving {size[0]}x{size[1]} at {fps:.2f} fps "
             f"(rate from {str(info.get('fps_source') or 'fallback').replace('_', ' ')})")
        config["stream_info"] = info
        config["frame_rate"] = fps
        config["frame_time"] = int((1 / fps) * 1000)
        return True

    def _preload_speech(self, config) -> None:
        """Load the speech models while the session waits for the start."""
        if self._preloaded_speech is not None:
            return
        if not (bool(config.get("enable_transcription", True))
                and bool(config.get("drill_window_enabled", True))):
            return
        _say("  loading the speech model...")
        try:
            self._preloaded_speech = _build_speech_models(config)
        except Exception:
            logging.warning("Speech model preload failed; loading it later.", exc_info=True)

    def _release_preloaded_speech(self) -> None:
        for model in self._preloaded_speech or ():
            if model is not None:
                try:
                    model.close()
                except Exception:
                    pass
        self._preloaded_speech = None

    def _is_in_entry_region(self, point):
        if not getattr(self, "entry_polys", None):
            return False
        for entry_poly in self.entry_polys:
            if entry_poly.contains(point):
                return True
        return False

    def _save_after_drill_end(self, tracker_tail, points_tail) -> None:
        """Save the frames processed after the drill end (tracker output and
        map positions, in the usual cache formats) next to the run's caches.
        Only the viewer's drill-end adjustment reads them; the caches the
        metrics read end at the drill end."""
        base = os.path.join(self.output_directory, self.video_basename)
        try:
            with open(after_drill_end_path(f"{base}_TrackerOutput.json"), "w") as f:
                json.dump(tracker_tail, f, separators=(",", ":"))
            with open(after_drill_end_path(f"{base}_PositionCache.txt"), "w") as f:
                f.write("frame,id,mapX,mapY\n")
                for frm, tid, mx, my in points_tail:
                    f.write(f"{frm},{tid},{mx},{my}\n")
        except OSError:
            logging.warning("Could not save the frames after the drill end.", exc_info=True)

    def _resolve_inroom_ids(self, tracker_output, config):
        """Resolve confirmed in-room track IDs from tracker metadata."""
        inroom_ids = set()
        inroom_id_start = int(config.get("inroom_id_start", getattr(self.tracker, "INROOM_FINAL_ID_START", 99)))

        for frame_entry in tracker_output:
            for obj in frame_entry["objects"]:
                tid = obj.get("id")
                if tid is None:
                    continue

                role = obj.get("identity_role")
                is_inroom = bool(obj.get("is_inroom", False))
                birth_location = obj.get("birth_location")

                if role == "inroom" or is_inroom or birth_location == "inroom":
                    inroom_ids.add(int(tid))
                elif role is None and birth_location is None and int(tid) >= inroom_id_start:
                    inroom_ids.add(int(tid))

        return sorted(inroom_ids)

    def _resolve_entry_ids(self, tracker_output):
        """Resolve confirmed entry track IDs from tracker metadata."""
        entry_ids = set()
        for frame_entry in tracker_output:
            for obj in frame_entry["objects"]:
                tid = obj.get("id")
                if tid is None:
                    continue

                role = obj.get("identity_role")
                is_entry = bool(obj.get("is_entry", False))
                birth_location = obj.get("birth_location")

                if role == "entry" or is_entry or birth_location == "entry":
                    entry_ids.add(int(tid))
        return sorted(entry_ids)

    def __assess(self):
        config = self.config

        enabled = config.get("enabled_visualizations", None)
        if not isinstance(enabled, list) or not enabled:
            enabled = list(DEFAULT_ENABLED_VISUALIZATIONS)
        enabled = [name for name in enabled if name in VIS_VMETA_SUFFIX]
        self.enabled_visualizations = enabled

        visual_angle_deg = float(config.get("visual_angle_degrees", 20.0))
        half_visual_angle_deg = visual_angle_deg / 2.0

        min_threat_interaction_time_sec = float(config.get("min_threat_interaction_time_sec", 1.0))
        threat_interaction_frames = int(min_threat_interaction_time_sec * config.get("frame_rate", 30.0))

        # (name, class) pairs filtered by ``ENABLED_METRICS`` — disabled
        # entries are skipped here so their ``process(ctx)`` never runs and
        # no metric_flags / scores are emitted for them. Class imports stay
        # intact so flipping the toggle re-enables a metric without code
        # changes anywhere else.
        _candidate_metrics: List[Tuple[str, type]] = [
            ("EntranceVectors_Metric", EntranceVectors_Metric),
            ("EntranceHesitation_Metric", EntranceHesitation_Metric),
            ("TotalEntryTime_Metric", TotalEntryTime_Metric),
            ("MoveAlongWall_Metric", MoveAlongWall_Metric),
            ("PodSectorCoverage_Metric", PodSectorCoverage_Metric),
            ("PodMutualFacing_Metric", PodMutualFacing_Metric),
            ("IdentifyAndCapturePods_Metric", IdentifyAndCapturePods_Metric),
            ("CapturePodTime_Metric", CapturePodTime_Metric),
            ("ThreatClearance_Metric", ThreatClearance_Metric),
            ("TeammateCoverage_Metric", TeammateCoverage_Metric),
            ("ThreatCoverage_Metric", ThreatCoverage_Metric),
            ("RoomCoverage_Metric", RoomCoverage_Metric),
            ("TotalRoomCoverageTime_Metric", TotalRoomCoverageTime_Metric),
        ]
        metrics: List[AbstractMetric] = [
            cls(config)
            for name, cls in _candidate_metrics
            if ENABLED_METRICS.get(name, False)
        ]

        # Resolve which compute families need to run by taking the union of
        # the deps declared by each enabled metric and each enabled
        # visualization. New metrics / visualizations only need to update
        # the *_COMPUTE_DEPS maps above; the gating branches below stay
        # untouched.
        required_compute: set = set()
        for name, enabled in ENABLED_METRICS.items():
            if enabled:
                required_compute |= METRIC_COMPUTE_DEPS.get(name, frozenset())
        for viz_name in self.enabled_visualizations:
            required_compute |= VIS_COMPUTE_DEPS.get(viz_name, frozenset())

        needs_pod_processing = "pod" in required_compute
        needs_threat_clearance = "threat_clearance" in required_compute
        needs_room_coverage = "room_coverage" in required_compute

        # Live stream (``__load_stream``): frames come from the CFR-normalized
        # stream source and there is no known frame count. File: unchanged.
        stream = self.stream if config.get("input_is_stream") else None
        is_stream = stream is not None
        vs = None
        if is_stream:
            frame_total = None
        else:
            vs = cv2.VideoCapture(config["video_path"])
            frame_total = count_video_frames(vs)

        # The provided output_path IS this run's folder — every artifact (and the
        # RunInfo.json manifest below) is written flat into it. Point one run at one
        # folder; Compare scans the parent root for sibling run folders.
        self.output_directory = os.path.abspath(config["output_path"])
        # Artifact names come from the vmeta title (see ``_output_basename``).
        self.video_basename = config.get("output_basename") or safe_basename(
            config.get("title") or os.path.splitext(os.path.basename(config["video_path"]))[0]
        )
        _clear_previous_run(self.output_directory, self.video_basename)
        run_t0 = time.monotonic()
        if not is_stream:
            _say(f"{self.video_basename}: {config['video_path']} "
                 f"({frame_total} frames at {float(config.get('frame_rate') or 0):.2f} fps)")

        role = config.get("role") or "trainee"
        title = config.get("title") or self.video_basename
        # run_id is a logical label stored in RunInfo.json (read back by Compare),
        # no longer the folder name.
        run_id = make_run_id(role, title)
        self.run_id = run_id
        config["run_id"] = run_id
        os.makedirs(self.output_directory, exist_ok=True)

        save_run_info(
            self.output_directory,
            run_id=run_id,
            role=role,
            title=title,
            video_basename=self.video_basename,
            vmeta_path=config.get("vmeta_path") or "",
            analysis_file=f"{self.video_basename}_Analysis.json",
        )

        # PNG is lossless — JPG would smear fine map lines (grid markings,
        # thin annotations) that the live tracking videos preserve because
        # they render straight from the in-memory ``config["Map Image"]``.
        cv2.imwrite(os.path.join(self.output_directory, "EmptyMap.png"), config["Map Image"])
        logging.debug(f"Saved map cache to: {os.path.join(self.output_directory, 'EmptyMap.png')}")

        # Drill-window detection deferes transcription until after the
        # pose+tracker loop has identified the first entry frame, then
        # transcribes only the audio slice from that frame onward (or skips
        # transcription entirely when no entry is detected). When
        # ``drill_window_enabled`` is False we keep the legacy behavior of
        # running transcription in parallel with the pose loop.
        assert config is not None  # narrowed for the closure below
        drill_window_enabled = bool(config.get("drill_window_enabled", True))
        enable_transcription = bool(config.get("enable_transcription", False))
        # streaming_transcription (default True): transcribe in parallel with
        # the frame loop — the live-stream-shaped path and the main objective.
        # False = static-video mode: ALL audio work happens up front (one
        # ffmpeg extraction, optional denoise, one transcription pass) and the
        # ASR model is released before the vision loop starts. On memory-
        # constrained machines this avoids the peak-load contention the
        # parallel path is exposed to; the drill end is then decided instantly
        # from the stored transcript when the first entry is detected.
        streaming_asr = bool(config.get("streaming_transcription", True))
        if is_stream and not streaming_asr:
            logging.warning(
                "streaming_transcription=false (static audio prepass) needs the whole "
                "audio before the frame loop, which a live stream cannot provide — "
                "transcribing in parallel instead."
            )
            streaming_asr = True

        def _audio_chunk_source():
            if is_stream:
                return stream.audio_source()
            from .utils.audio_stream import FileAudioChunkSource
            return FileAudioChunkSource(config["video_path"])

        def _transcribe_full_audio() -> None:
            """One-shot Parakeet transcription of the whole audio.

            Used only when drill-window detection is OFF (there is no drill end
            to locate); runs in parallel with the pose loop and writes the
            standard Transcription.json sidecar. When drill-window detection is
            ON, transcription is instead driven by the streaming drill-end
            locator below.
            """
            try:
                from .utils.asr_session import build_session
                session = build_session(config)
                segments: List[Dict[str, Any]] = []
                try:
                    src = _audio_chunk_source()
                    buf: List[np.ndarray] = []
                    pos = 0.0
                    while True:
                        chunk = src.read(pos, 30.0)
                        if chunk is None:
                            break
                        buf.append(chunk)
                        pos += 30.0
                    src.close()
                    if buf:
                        segments = session.transcribe_audio(np.concatenate(buf), offset_sec=0.0)
                finally:
                    session.close()
                save_transcription_sidecar(
                    output_dir=self.output_directory,
                    video_basename=self.video_basename,
                    segments=segments,
                    model=str(config.get("asr_backend", "parakeet")),
                    language=config.get("transcription_language", "en"),
                    aligned=True,
                )
            except Exception:
                logging.exception("Full-audio transcription failed; pipeline continuing.")

        transcription_thread: Optional[threading.Thread] = None
        if enable_transcription and not drill_window_enabled:
            if streaming_asr:
                transcription_thread = threading.Thread(
                    target=_transcribe_full_audio, name="transcription", daemon=False,
                )
                transcription_thread.start()
                logging.info("Started full-audio transcription thread (drill window off).")
            else:
                logging.info("Static-video mode: full-audio transcription running "
                             "before the frame loop (drill window off).")
                _transcribe_full_audio()

        tracker_output: List[dict] = []
        all_map_points: List[list] = []
        gaze_info: Dict[Tuple[int, int], Tuple[float, float, float, float]] = {}
        all_frames: List[list] = []
        processed_frames = 0
        tracks_by_id: Dict[int, List[Optional[Tuple[float, float]]]] = {}

        # Opt-in early stop: when ``max_frames_after_first_entry`` is set,
        # processing halts that many frames after the tracker's first
        # confirmed entry (same signal find_drill_start_frame uses). Lets
        # batch/validation runs skip long post-drill footage. Absent from
        # production configs -> no behavior change.
        max_after_entry = config.get("max_frames_after_first_entry")
        max_after_entry = int(max_after_entry) if max_after_entry else None
        first_entry_frame_live: Optional[int] = None

        # Drill-end location: once the tracker confirms the first entry, a
        # background thread streams forward-chunked Parakeet transcription to
        # find the drill end ("room ... clear"). Processing does not stop
        # there: a file runs to its end and a stream until it stops, so the
        # instructor can still move the end either way. The metrics use the
        # frames up to the detected end only (see the scoping after the loop).
        run_locator = enable_transcription and drill_window_enabled
        if "stop_at_drill_end" in config:
            logging.info("stop_at_drill_end is no longer used: processing always continues "
                         "past the drill end and the metrics stop at it.")
        fps_cfg = float(config.get("frame_rate", 30.0) or 30.0)
        end_locator_thread: Optional[threading.Thread] = None
        end_locator_result: Dict[str, Any] = {}

        def _end_confirmed(window) -> None:
            # The drill end is known; transcription may still be running.
            end_locator_result["confirmed"] = window

        # Static-video mode: run the whole audio pipeline now, before the
        # vision loop. On failure fall back to the streaming path (the
        # prepass sidecar stays None, so _locate_drill_end streams as usual).
        prepass_sidecar: Optional[str] = None
        if run_locator and not streaming_asr:
            prepass_sidecar = self._transcribe_audio_prepass(config)
            if prepass_sidecar is None:
                logging.error(
                    "Audio prepass failed — falling back to streaming "
                    "transcription during the frame loop."
                )

        # The drill-end locator's speech models load now, before the frame
        # loop. Loaded at the first entry (as before), their ~6 s of CPU and
        # Python work ran in the middle of the drill and stalled the frame loop
        # for up to half a second per frame. A stream session loads them while
        # it waits for the start press.
        speech_models: Dict[str, Any] = {}
        if run_locator and prepass_sidecar is None:
            if self._preloaded_speech is not None:
                speech_models["asr"], speech_models["denoise"] = self._preloaded_speech
                self._preloaded_speech = None
            else:
                _say("  loading the speech model...")
                try:
                    speech_models["asr"], speech_models["denoise"] = _build_speech_models(config)
                except Exception:
                    logging.warning("Speech model preload failed; retrying at the first entry.",
                                    exc_info=True)

        def _locate_drill_end(entry_frame: int) -> None:
            if prepass_sidecar is not None:
                # Static-video mode: the full transcript already exists —
                # just decide the window (batch latest-passing rule).
                try:
                    window = compute_drill_window(
                        transcription_path=prepass_sidecar,
                        drill_start_frame=entry_frame,
                        total_frames=frame_total,
                        frame_rate=fps_cfg,
                        config=config,
                    )
                    end_locator_result["window"] = window
                    if not window.end_uncertain:
                        _end_confirmed(window)
                    logging.info(
                        "Prepass drill-end: end_frame=%s reason=%s.",
                        window.end_frame, window.decision_reason,
                    )
                except Exception:
                    logging.exception(
                        "Drill-end location failed; processing continues to video end."
                    )
                return
            # Transcribes forward from the first entry: reports the drill end
            # as soon as it is confirmed, keeps transcribing to the end of the
            # audio, then writes the standard Transcription.json sidecar.
            # Runs in a background thread from first entry.
            try:
                from .utils.drill_stream import locate_drill_end_streaming
                session, denoise_session = speech_models.pop("asr", None), speech_models.pop("denoise", None)
                if session is None:
                    session, denoise_session = _build_speech_models(config)
                try:
                    res = locate_drill_end_streaming(
                        source_path=config["video_path"],
                        drill_start_frame=entry_frame,
                        fps=fps_cfg,
                        # A stream's length is unknown: the window is
                        # clamped to the processed frames after the loop.
                        frame_total=frame_total if frame_total else STREAM_FRAME_SENTINEL,
                        config=config,
                        session=session,
                        denoise_session=denoise_session,
                        audio_source=stream.audio_source() if is_stream else None,
                        on_confirmed=_end_confirmed,
                    )
                finally:
                    session.close()
                    if denoise_session is not None:
                        try:
                            denoise_session.close()
                        except Exception:
                            pass
                preroll = float(config.get("transcription_preroll_sec", 5.0) or 0.0)
                start_sec = (float(entry_frame) - 1.0) / fps_cfg if fps_cfg > 0 else 0.0
                denoise_info = None
                if denoise_session is not None and res.audio is not None and res.audio.size > 0:
                    # Keep the denoised audio actually consumed by the ASR as a
                    # verification artifact — it covers exactly the streamed span
                    # [audio_start, last_audio_sec], not the whole video.
                    wav_name = f"{self.video_basename}_denoised.wav"
                    try:
                        import soundfile as sf
                        sf.write(
                            os.path.join(self.output_directory, wav_name),
                            res.audio, 16000, subtype="PCM_16",
                        )
                        denoise_info = {
                            "model": "dns48",
                            "dry": float(config.get("denoise_dry", 0.5)),
                            "audio_artifact": wav_name,
                            "start_sec": res.audio_start_sec,
                        }
                    except Exception:
                        logging.warning("Failed to write denoised WAV artifact.", exc_info=True)
                save_transcription_sidecar(
                    output_dir=self.output_directory,
                    video_basename=self.video_basename,
                    segments=res.segments,
                    model=str(config.get("asr_backend", "parakeet")),
                    language=config.get("transcription_language", "en"),
                    aligned=True,
                    audio_window={"start_sec": max(0.0, start_sec - max(0.0, preroll)), "end_sec": None},
                    denoise=denoise_info,
                )
                end_locator_result["window"] = res.window
                if not res.window.end_uncertain:
                    _end_confirmed(res.window)
                logging.info(
                    "Streaming drill-end: end_frame=%s reason=%s (%.1fs audio, %d passes, %.1fs).",
                    res.window.end_frame, res.window.decision_reason,
                    res.last_audio_sec, res.passes, res.elapsed_sec,
                )
            except Exception:
                logging.exception("Drill-end location failed; processing continues to video end.")

        # Frame source. A stream yields frames on a constant-frame-rate grid:
        # frame N is always t = (N-1)/fps however the packets arrived, and a
        # slot the network/encoder left empty is filled by repeating the last
        # frame (``meta.duplicate``). The image is identical, so the stateless
        # detector/pose result is reused instead of recomputed; the tracker
        # still advances one step so its frame-based timing stays correct.
        frame_iter = stream.frames() if is_stream else _file_frames(vs, frame_total)
        last_instances: Optional[list] = None
        loop_stop_reason: Optional[str] = None
        stream_settings = stream.settings if is_stream else None
        def _session_progress(t: float, behind: Optional[float]) -> None:
            self.session.set_progress(title=self.video_basename, processed_sec=round(t, 1),
                                      behind_live_sec=round(behind, 1) if behind is not None else None)

        progress = _FrameProgress(frame_iter, title=self.video_basename, total=frame_total,
                                  fps=fps_cfg, stream=stream,
                                  on_update=_session_progress if is_stream else None)
        end_announced = False
        # When each processed stream frame reached the EAE: places the
        # instructors' presses on the video after the loop.
        frame_arrivals: List[Optional[float]] = []

        for frame_num, frame, frame_meta in progress:
            if is_stream and frame_meta is not None and frame_meta.arrival is not None:
                # The last stop press ends the analysis at the video that had
                # arrived by then; later frames are not analyzed.
                stop_at = self.session.stop_at
                if stop_at is not None and frame_meta.arrival > stop_at:
                    loop_stop_reason = self.session.end_reason or "instructor_stop"
                    break
            processed_frames += 1
            if is_stream:
                frame_arrivals.append(frame_meta.arrival if frame_meta is not None else None)
            progress.update(frame_num)

            if frame_meta is not None and frame_meta.duplicate and last_instances is not None:
                instances = last_instances
            else:
                infer_results = self.inferencer(
                    frame,
                    return_vis=False,
                    bbox_thr=self.box_conf_threshold,
                    kpt_thr=self.pose_conf_threshold,
                    pose_based_nms=True,
                )
                res = next(infer_results)
                instances = res["predictions"][0]
                last_instances = instances

            dets = []
            matched_keypoints = []
            inst_z = []  # per-instance metric-z (pose3d backends), else None

            for inst in instances:
                bbox = inst["bbox"][0]
                x1, y1, x2, y2 = bbox
                frame_h, frame_w = frame.shape[:2]
                if x1 <= 0 and y1 <= 0 and x2 >= frame_w and y2 >= frame_h:
                    continue

                bbox_score = inst.get("bbox_score", 0.0)
                dets.append([x1, y1, x2, y2, bbox_score, 0])

                kps = np.array(inst["keypoints"])
                kp_scores = inst.get("keypoint_scores", None)
                if kp_scores is not None:
                    scores = np.array(kp_scores)
                else:
                    scores = np.ones((kps.shape[0],))
                kps3 = np.concatenate([kps, scores[:, None]], axis=1)
                matched_keypoints.append(kps3)
                inst_z.append(inst.get("keypoint_z"))

            dets = np.array(dets)
            if dets.size == 0:
                dets = np.empty((0, 6))

            # Canonical adapter: non-default backends (wholebody / pose3d)
            # emit K != 26; convert to the Halpe-26 layout before the tracker
            # so every downstream consumer keeps its index semantics. The
            # default backend never enters this branch (identity path).
            extras_by_key: dict = {}
            if matched_keypoints and getattr(self, "pose_meta", "halpe26") != "halpe26":
                raw = np.stack(matched_keypoints, axis=0)  # (N, K, 3)
                kpts26, scores26, extras = to_canonical(
                    raw[:, :, :2].astype(np.float32),
                    raw[:, :, 2].astype(np.float32),
                    self.pose_meta,
                )
                matched_keypoints = [
                    np.concatenate([kpts26[i], scores26[i][:, None]], axis=1)
                    for i in range(raw.shape[0])
                ]
                if any(z is not None for z in inst_z):
                    extras["z_values"] = np.stack([
                        np.asarray(z, dtype=np.float32)
                        if z is not None else np.zeros(raw.shape[1], np.float32)
                        for z in inst_z
                    ])
                if extras:
                    wb_k = extras.get("wb_keypoints")
                    wb_s = extras.get("wb_scores")
                    zs = extras.get("z_values")
                    for i, row in enumerate(matched_keypoints):
                        extras_by_key[_extras_key(row)] = (
                            wb_k[i] if wb_k is not None else None,
                            wb_s[i] if wb_s is not None else None,
                            zs[i] if zs is not None else None,
                        )

            if matched_keypoints:
                matched_keypoints = np.array(matched_keypoints)
            else:
                matched_keypoints = np.empty((0, 26, 3))

            trackers = self.tracker.update(
                dets,
                frame,
                keypoints=matched_keypoints,
                keypoint_confidence_threshold=self.pose_conf_threshold,
                keypoint_indices=self.keypoint_indices,
            )

            frame_objects = []
            for trk in trackers:
                trk_id = trk.get("track_id")
                x1 = int(trk.get("top_left_x", 0))
                y1 = int(trk.get("top_left_y", 0))
                w = int(trk.get("width", 0))
                h = int(trk.get("height", 0))
                bbox = [x1, y1, x1 + w, y1 + h]
                kps = trk.get("keypoints", None)

                bbox_confidence = trk.get("confidence", None)
                track_class = trk.get("class", None)
                ankle_based_point = trk.get("ankle_based_point", None)
                current_map_pos = trk.get("current_map_pos", None)
                map_velocity = trk.get("map_velocity", None)

                if ankle_based_point is not None:
                    ankle_based_point = np.asarray(ankle_based_point, dtype=float).reshape(-1)
                    ankle_based_point = ankle_based_point.tolist() if ankle_based_point.size >= 2 else None

                if current_map_pos is not None:
                    current_map_pos = np.asarray(current_map_pos, dtype=float).reshape(-1)
                    current_map_pos = current_map_pos.tolist() if current_map_pos.size >= 2 else None

                if map_velocity is not None:
                    map_velocity = np.asarray(map_velocity, dtype=float).reshape(-1)
                    map_velocity = map_velocity.tolist() if map_velocity.size >= 2 else None

                if kps is not None:
                    # 0.01 px / 1e-3 score quantization — keeps the serialized
                    # TrackerOutput.json floats short (5-8x smaller file);
                    # downstream consumers only do distance/threshold math.
                    keypoints = np.round(kps[:, :2].astype(float), 2).tolist()
                    keypoint_scores = np.round(kps[:, 2].astype(float), 3).tolist()
                else:
                    keypoints, keypoint_scores = [], []

                if kps is not None and kps.shape[0] == 26:
                    gvec = compute_gaze_vector(kps)
                    if gvec is not None:
                        origin, direction = gvec
                        gaze_info[(frame_num, trk_id)] = (
                            float(origin[0]),
                            float(origin[1]),
                            float(direction[0]),
                            float(direction[1]),
                        )

                obj = {
                    "id": trk_id,
                    "bbox": bbox,
                    "confidence": float(bbox_confidence) if bbox_confidence is not None else None,
                    "class": int(track_class) if track_class is not None else None,
                    "ankle_based_point": ankle_based_point,
                    "current_map_pos": current_map_pos,
                    "map_velocity": map_velocity,
                    "keypoints": keypoints,
                    "keypoint_scores": keypoint_scores,
                    "identity_role": trk.get("identity_role", None),
                    "birth_location": trk.get("birth_location", None),
                    "is_inroom": bool(trk.get("is_inroom", False)),
                    "is_entry": bool(trk.get("is_entry", False)),
                }
                # Optional extended-keypoint metadata (non-default backends
                # only): matched back to the track via the canonical block the
                # tracker passes through. Absent for unmatched (coasting)
                # tracks — extras are strictly optional per frame.
                if extras_by_key and kps is not None and kps.shape[0] == 26:
                    ex = extras_by_key.get(_extras_key(np.asarray(kps)))
                    if ex is not None:
                        wb_k, wb_s, z_vals = ex
                        if wb_k is not None:
                            obj["keypoints_wb"] = np.round(
                                np.asarray(wb_k, dtype=float), 2
                            ).tolist()
                            obj["keypoint_scores_wb"] = np.round(
                                np.asarray(wb_s, dtype=float), 3
                            ).tolist()
                        if z_vals is not None:
                            obj["keypoints_z"] = np.round(
                                np.asarray(z_vals, dtype=float), 4
                            ).tolist()
                frame_objects.append(obj)

            tracker_output.append({"frame": frame_num, "objects": frame_objects})

            map_points = []
            for trk in trackers:
                trk_id = trk.get("track_id")
                current_map_pos = trk.get("current_map_pos")
                if current_map_pos is not None:
                    cur = np.asarray(current_map_pos, dtype=float).reshape(-1)
                    if cur.size < 2 or not np.isfinite(cur[:2]).all():
                        continue

                    mapX, mapY = float(cur[0]), float(cur[1])
                    if self.boundary is not None:
                        point = Point(mapX, mapY)
                        if self.boundary.contains(point) or self._is_in_entry_region(point):
                            map_points.append([trk_id, mapX, mapY])
                        else:
                            nearest_point = nearest_points(self.boundary, point)[0]
                            map_points.append([trk_id, nearest_point.x, nearest_point.y])

            for tid in tracks_by_id.keys():
                tracks_by_id[tid].append(None)

            for tid, mx, my in map_points:
                if tid not in tracks_by_id:
                    tracks_by_id[tid] = [None] * (processed_frames - 1)
                    tracks_by_id[tid].append((float(mx), float(my)))
                else:
                    tracks_by_id[tid][-1] = (float(mx), float(my))

            all_frames.append(map_points)
            for idx, mx, my in map_points:
                all_map_points.append([frame_num, idx, mx, my])

            if ((max_after_entry is not None or run_locator)
                    and first_entry_frame_live is None):
                if any(o.get("is_entry") or o.get("birth_location") == "entry"
                       for o in frame_objects):
                    first_entry_frame_live = frame_num
                    _say(f"  first entry at {(frame_num - 1) / fps_cfg:.2f} s (frame {frame_num})"
                         + (" - listening for the clearance call" if run_locator else ""))
                    if run_locator and end_locator_thread is None:
                        end_locator_thread = threading.Thread(
                            target=_locate_drill_end,
                            args=(frame_num,),
                            name="drill-end-locator",
                            daemon=False,
                        )
                        end_locator_thread.start()
                        logging.info(
                            "First entry at frame %d — transcription started in "
                            "background to locate the drill end.", frame_num,
                        )
            if (max_after_entry is not None
                    and first_entry_frame_live is not None
                    and frame_num >= first_entry_frame_live + max_after_entry):
                logging.info(
                    "Early stop: %d frames processed after first entry at frame %d "
                    "(max_frames_after_first_entry=%d).",
                    frame_num - first_entry_frame_live, first_entry_frame_live,
                    max_after_entry,
                )
                loop_stop_reason = "max_frames_after_first_entry"
                break
            confirmed_w = end_locator_result.get("confirmed")
            if not end_announced and confirmed_w is not None:
                end_announced = True
                _word = (confirmed_w.end_anchor or {}).get("word")
                _say(f"  drill end at {int(confirmed_w.end_frame) / fps_cfg:.2f} s "
                     f"(frame {int(confirmed_w.end_frame)})"
                     + (f', on "{_word}"' if _word else "")
                     + (" - processing continues" if is_stream else ""))
            if stream_settings is not None:
                # A live stream need not end on its own: these caps are the
                # safety nets for a stream nobody stops.
                media_sec = frame_num / fps_cfg
                if media_sec >= stream_settings.max_duration_sec:
                    logging.warning("Stream processing cap reached (%.0fs); stopping.", media_sec)
                    loop_stop_reason = "max_duration"
                    break
                if (confirmed_w is not None
                        and (frame_num - int(confirmed_w.end_frame)) / fps_cfg
                        >= stream_settings.max_after_drill_end_sec):
                    logging.info("%.0fs processed past the drill end; stopping.",
                                 stream_settings.max_after_drill_end_sec)
                    loop_stop_reason = "max_after_drill_end"
                    break
                if (confirmed_w is None and first_entry_frame_live is not None
                        and (frame_num - first_entry_frame_live) / fps_cfg
                        >= stream_settings.max_after_entry_sec):
                    logging.warning(
                        "No drill end within %.0fs of the first entry; stopping.",
                        stream_settings.max_after_entry_sec,
                    )
                    loop_stop_reason = "max_after_entry"
                    break

        if (is_stream and loop_stop_reason is None
                and stream.recorder.stop_reason == "session_ended"):
            # The recording ended at the session's end (the last stop press,
            # GIFT) before a later frame was read: that is why the loop ended.
            loop_stop_reason = self.session.end_reason or "instructor_stop"
        progress.close(processed_frames, finished=loop_stop_reason is None)
        if is_stream:
            last_arrival = next((a for a in reversed(frame_arrivals) if a is not None), None)
            self.session.processing_ended(loop_stop_reason or "stream_ended", last_arrival)
        _say({
            "instructor_stop": "  stopped: the last instructor pressed stop",
            "ended_by_gift": "  stopped: GIFT ended the session",
            "max_frames_after_first_entry": "  stopped: max_frames_after_first_entry reached",
            "max_duration": "  stopped: stream_max_duration_sec reached",
            "max_after_drill_end": "  stopped: stream_max_after_drill_end_sec past the drill end",
            "max_after_entry": "  stopped: no drill end within stream_max_after_entry_sec",
        }.get(loop_stop_reason, "  stream ended" if is_stream else "  end of video"))
        if vs is not None:
            vs.release()
        self._release_inferencer()
        if end_locator_thread is None:
            # No entry, so the preloaded speech models were never used.
            for unused in speech_models.values():
                if unused is not None:
                    try:
                        unused.close()
                    except Exception:
                        pass
            speech_models.clear()

        stream_report: Optional[Dict[str, Any]] = None
        if is_stream:
            # Done with the live input: stop receiving (the drill-end
            # locator, if still reading, then sees the end of the audio),
            # write {base}.mp4 — the processed frames on their CFR clock plus
            # the stream audio on the same clock — and switch every
            # post-processing consumer (overlays, audio mux, viewer) to it.
            try:
                frame_iter.close()
            except Exception:
                pass
            stream.request_stop(loop_stop_reason or "stream_ended")
            if end_locator_thread is not None:
                end_locator_thread.join()
            stream_report = stream.finalize(processed_frames)
            final_video = (stream_report.get("artifacts") or {}).get("video")
            config["video_path"] = final_video or ""
            if not final_video:
                logging.error("The stream recording could not be written; camera-view "
                              "overlays and audio will be skipped.")
            logging.info(
                "Stream processed: %d frames @ %.3f fps (%d repeated for gaps, %d dropped); "
                "stop: %s.", processed_frames, fps_cfg,
                stream_report["video"].get("frames_duplicated", 0),
                stream_report["video"].get("frames_dropped", 0),
                stream_report.get("stop_reason"),
            )

        fall_frames = None

        # ------------------------------------------------------------------
        # Drill-window detection
        # ------------------------------------------------------------------
        # When enabled, derive ``drill_start_frame`` from the tracker output
        # and (synchronously) transcribe only the post-entry audio slice. If
        # no entry was detected, transcription is skipped entirely. The
        # detected window is later threaded into MetricContext, the coverage/
        # POD/clearance helpers, and the annotation calls so all downstream
        # work operates on just the actual drill segment.
        fps = float(config.get("frame_rate", 30.0) or 30.0)

        if run_locator and end_locator_thread is not None:
            # The background locator streamed transcription + window location
            # from first entry. Join it and reuse its result.
            end_locator_thread.join()
            drill_window = end_locator_result.get("window")
            if drill_window is None:
                # Locator failed (exception) — fall back to a compute over
                # whatever transcript exists so the run still produces a window.
                drill_window = compute_drill_window(
                    transcription_path=os.path.join(
                        self.output_directory,
                        f"{self.video_basename}_Transcription.json",
                    ),
                    drill_start_frame=find_drill_start_frame(tracker_output),
                    total_frames=processed_frames,
                    frame_rate=fps,
                    config=config,
                )
        elif drill_window_enabled:
            # Transcription off, or no entry was ever detected → no
            # transcript-derived end; window falls back to whole-video.
            # (In static-video mode a prepass transcript may exist even
            # though no live entry fired — use it.)
            drill_window = compute_drill_window(
                transcription_path=prepass_sidecar,
                drill_start_frame=find_drill_start_frame(tracker_output),
                total_frames=processed_frames,
                frame_rate=fps,
                config=config,
            )
        else:
            # Drill-window detection off: full-audio transcription (if any) ran
            # in parallel; window is the whole processed video.
            if transcription_thread is not None:
                transcription_thread.join()
                logging.info("Full-audio transcription thread joined.")
            drill_window = DrillWindow(
                start_frame=1,
                end_frame=processed_frames,
                end_uncertain=False,
                decision_reason="drill_window_disabled",
                start_time_sec=0.0,
                end_time_sec=processed_frames / fps if fps > 0 else None,
            )

        if drill_window.end_frame > processed_frames:
            # The window cannot extend past the last frame analyzed. A stream's
            # locator runs with an unbounded frame count; a file's container
            # frame count can include frames its edit list discards (GoPro
            # MP4s: 4-48 leading frames), which never decode.
            drill_window.end_frame = max(int(drill_window.start_frame), int(processed_frames))
            drill_window.end_time_sec = drill_window.end_frame / fps if fps > 0 else None
            if not drill_window.end_uncertain:
                drill_window.decision_reason += (
                    "; clamped_to_stream_end" if is_stream else "; clamped_to_last_frame")

        # What the drill end rests on. With no "room clear" heard, a stream's
        # end is the reference instructor's stop press (by default the one who
        # started the session): still marked uncertain, and movable in the
        # viewer like any end.
        session_info: Optional[Dict[str, Any]] = None
        if is_stream:
            snap = self.session.snapshot()
            session_info = {
                "session_id": snap["session_id"],
                "started_by": snap["started_by"],
                "reference_instructor": snap["reference_instructor"],
                "end_reason": loop_stop_reason or snap["end_reason"] or "stream_ended",
                "processed_frames": int(processed_frames),
                "presses": place_presses(snap["presses"], frame_arrivals, fps),
            }
        drill_window.end_source = "last_frame" if drill_window.end_uncertain else "speech"
        if drill_window.decision_reason == "drill_window_disabled":
            drill_window.end_source = "last_frame"
        ref = (session_info or {}).get("reference_instructor")
        drill_window.reference_instructor = ref
        if drill_window.end_uncertain and ref:
            stops = [p for p in session_info["presses"]
                     if p["instructor_id"] == ref and p["action"] == "stop" and p["counted"]]
            ref_frame = stops[-1]["frame"] if stops else None
            if ref_frame and int(drill_window.start_frame) < int(ref_frame) <= processed_frames:
                drill_window.end_frame = int(ref_frame)
                drill_window.end_time_sec = drill_window.end_frame / fps if fps > 0 else None
                drill_window.end_source = "instructor_stop"
                drill_window.decision_reason += f"; ended_at_stop_of_{ref}"

        # Where each "room clear" call heard would end the drill: the viewer
        # offers the other calls as alternative ends.
        grace = float(config.get("drill_window_grace_tail_sec", GRACE_TAIL_SEC))
        for cand in drill_window.candidates or []:
            if isinstance(cand.get("call_end_sec"), (int, float)):
                cand["end_frame"] = call_end_frame(
                    cand["call_end_sec"], fps=fps, grace_tail=grace,
                    drill_start_frame=int(drill_window.start_frame),
                    total_frames=max(int(drill_window.start_frame), int(processed_frames)))

        _dw0, _dw1 = int(drill_window.start_frame), int(drill_window.end_frame)
        _say(f"  drill window: frames {_dw0}-{_dw1} ({(_dw0 - 1) / fps:.1f}-{_dw1 / fps:.1f} s)"
             + (f", end uncertain ({drill_window.decision_reason.split(';')[0]})"
                if drill_window.end_uncertain else "")
             + (f", end at {ref}'s stop" if drill_window.end_source == "instructor_stop" else ""))
        save_drill_window_sidecar(
            drill_window,
            output_directory=self.output_directory,
            video_basename=self.video_basename,
        )

        drill_start_frame = int(drill_window.start_frame)
        drill_end_frame = int(drill_window.end_frame)
        drill_start_sec = drill_window.start_time_sec or 0.0

        # ------------------------------------------------------------------
        # Frames the metrics see: 1..drill_end. Processing went on past the
        # detected end so the instructor can move it later, but every score
        # (and every cache the metrics read) uses exactly what a run that
        # stopped at the drill end would: frames after it would otherwise
        # change who counts as an entrant (longest tracked) and shift the
        # smoothed series near the end. Those frames are kept for the overlay
        # videos (``video_*``) and saved separately for the viewer.
        # ------------------------------------------------------------------
        video_tracker_output = tracker_output
        video_map_points = all_map_points
        video_gaze_info = gaze_info
        if processed_frames > drill_end_frame:
            tail_tracker = [e for e in tracker_output if int(e["frame"]) > drill_end_frame]
            tail_points = [p for p in all_map_points if int(p[0]) > drill_end_frame]
            tracker_output = tracker_output_until(tracker_output, drill_end_frame)
            all_frames = all_frames[:drill_end_frame]
            all_map_points = [p for p in all_map_points if int(p[0]) <= drill_end_frame]
            gaze_info = {k: v for k, v in gaze_info.items() if int(k[0]) <= drill_end_frame}
            tracks_by_id = tracks_until(tracks_by_id, drill_end_frame)
            self._save_after_drill_end(tail_tracker, tail_points)
        scored_frames = min(processed_frames, drill_end_frame)

        inroom_ids = self._resolve_inroom_ids(tracker_output, config)
        entry_ids = self._resolve_entry_ids(tracker_output)
        logging.debug(f"Resolved entry IDs from tracker metadata: {entry_ids}")
        logging.debug(f"Resolved in-room IDs from tracker metadata: {inroom_ids}")

        save_position_cache(all_map_points, self.output_directory, self.video_basename)
        save_gaze_cache(gaze_info, self.output_directory, self.video_basename)

        # ------------------------------------------------------------------
        # POD-orientation family: per-frame body/muzzle bearings for every
        # track, POD-establishment detection, and the two POD metrics. Runs
        # whenever either pod_orientation metric is enabled. Pure numpy over
        # the already-collected tracker output (no extra video pass).
        # ------------------------------------------------------------------
        pod_orientation_data = None
        orientation_by_frame: Dict[Tuple[int, int], Tuple[float, float]] = {}
        needs_pod_orientation = any(
            ENABLED_METRICS.get(name, False)
            for name in ("PodSectorCoverage_Metric", "PodMutualFacing_Metric")
        )
        if needs_pod_orientation and self.mapper is not None and self.boundary is not None:
            try:
                pod_orientation_data = compute_pod_data(
                    tracker_output,
                    self.mapper,
                    fps,
                    config,
                    tracks_by_id,
                    inroom_ids,
                    drill_start_frame,
                    drill_end_frame,
                    self.boundary,
                )
                orient_series = pod_orientation_data["_orient"]
                inroom_id_set = set(inroom_ids or [])
                for entry in tracker_output:
                    t = entry["frame"] - 1
                    for obj in entry["objects"]:
                        rec = orient_series.get(obj["id"])
                        # Every tracked friendly gets a person-orientation
                        # arrow (incl. extras beyond team_size); in-room
                        # role players are excluded.
                        if rec is None or obj["id"] in inroom_id_set:
                            continue
                        d = rec["muzzle_smooth"][t]
                        if np.isfinite(d[0]):
                            orientation_by_frame[(entry["frame"], obj["id"])] = (
                                float(d[0]), float(d[1]),
                            )
                save_orientation_cache(
                    os.path.join(
                        self.output_directory,
                        f"{self.video_basename}_OrientationCache.txt",
                    ),
                    tracker_output,
                    orient_series,
                )
                if pod_orientation_data["status"] == "ok":
                    logging.info(
                        "POD established at frame %s (coverage %.2f, mutual facing %.2f)",
                        pod_orientation_data["pod_frame"],
                        pod_orientation_data["metrics"]["POD_SECTOR_COVERAGE"],
                        pod_orientation_data["metrics"]["POD_MUTUAL_FACING"],
                    )
                else:
                    logging.info(
                        "POD establishment uncertain (%s)",
                        pod_orientation_data.get("reason"),
                    )
            except Exception:
                logging.exception("POD-orientation computation failed; metrics report -1")
                pod_orientation_data = None
                # Keep the map-video arrows consistent with the reported
                # metrics: no pod data -> no orientation overlay.
                orientation_by_frame = {}

        preserve_audio_enabled = (
            bool(config.get("preserve_audio", True))
            and bool(config.get("video_path"))
            and has_audio_stream(config["video_path"])
        )

        def _attach_audio(viz_key: str) -> None:
            # Always muxes from the ORIGINAL source. Even when denoising is
            # enabled, only the transcription consumes the denoised WAV;
            # saved annotated videos retain the un-denoised audio. The
            # annotated videos run from the drill start to the last processed
            # frame; the source audio is sliced to the same range.
            if not preserve_audio_enabled:
                return
            suffix = VIS_VMETA_SUFFIX.get(viz_key)
            if not suffix:
                return
            annotated_path = os.path.join(
                self.output_directory, f"{self.video_basename}{suffix}.mp4"
            )
            attach_audio_in_place(
                annotated_path,
                config["video_path"],
                audio_start_sec=drill_start_sec if drill_start_sec > 0 else None,
                audio_end_sec=video_end_sec,
            )

        # The overlay videos run from the drill start to the last processed
        # frame, past the drill end, so the viewer can show (and the
        # instructor can move the end into) what happened afterwards. They
        # draw the tracking of every processed frame; layers derived from the
        # metrics (clearance, orientation arrows) stop at the drill end.
        video_end_frame = processed_frames
        video_end_sec = video_end_frame / fps if fps > 0 else None

        # ------------------------------------------------------------------
        _say("  writing videos...")
        # Camera-view overlays — all enabled overlays are drawn in ONE decode
        # pass over the source video (decode dominates annotation cost).
        # ``keypoint_details``/``bbox_details`` and the threat-clearance map
        # are computed up front: clearance overlays need the map at draw
        # time, and the metric context reuses all three later.
        # ------------------------------------------------------------------
        bbox_details = {}
        keypoint_details = {}
        for entry in tracker_output:
            frame_idx = entry["frame"]
            for obj in entry["objects"]:
                tid = obj["id"]
                bbox_details[(frame_idx, tid)] = tuple(obj["bbox"])
                keypoint_details[(frame_idx, tid)] = (obj["keypoints"], obj["keypoint_scores"])

        clearance_map = None
        if needs_threat_clearance:
            clearance_map = compute_threat_clearance(
                tracker_output,
                keypoint_details,
                gaze_info,
                inroom_ids=inroom_ids,
                visual_angle_deg=visual_angle_deg,
                intersection_frames=threat_interaction_frames,
                wrist_frames=max(1, int(threat_interaction_frames * 0.1)),
                gaze_frames=max(1, int(threat_interaction_frames * 0.5)),
                start_frame=drill_start_frame,
                end_frame=drill_end_frame,
            )

        camera_overlay_specs = []
        camera_overlay_keys = []
        if "annotate_camera_video" in self.enabled_visualizations:
            camera_overlay_specs.append(
                camera_tracking_overlay_spec(
                    self.output_directory,
                    self.video_basename,
                    inroom_ids,
                    gaze_conf_threshold=self.pose_conf_threshold,
                )
            )
            camera_overlay_keys.append("annotate_camera_video")
        if "annotate_camera_with_gaze_triangle" in self.enabled_visualizations:
            camera_overlay_specs.append(
                gaze_triangle_overlay_spec(
                    video_gaze_info,
                    self.output_directory,
                    self.video_basename,
                    inroom_ids,
                    half_angle_deg=half_visual_angle_deg,
                    alpha=0.2,
                    show_inroom_gaze=False,
                )
            )
            camera_overlay_keys.append("annotate_camera_with_gaze_triangle")
        if clearance_map is not None and "annotate_clearance_video" in self.enabled_visualizations:
            camera_overlay_specs.append(
                clearance_overlay_spec(
                    clearance_map,
                    self.output_directory,
                    self.video_basename,
                    inroom_ids,
                )
            )
            camera_overlay_keys.append("annotate_clearance_video")
        if clearance_map is not None and "annotate_camera_tracking_with_clearance" in self.enabled_visualizations:
            camera_overlay_specs.append(
                tracking_with_clearance_overlay_spec(
                    clearance_map,
                    self.output_directory,
                    self.video_basename,
                    inroom_ids,
                    gaze_conf_threshold=self.pose_conf_threshold,
                    show_clearing_id=True,
                )
            )
            camera_overlay_keys.append("annotate_camera_tracking_with_clearance")

        if camera_overlay_specs and not (config.get("video_path") and os.path.isfile(config["video_path"])):
            logging.error("No readable source video for camera overlays (%s); skipped.",
                          config.get("video_path"))
            camera_overlay_specs = []
        if camera_overlay_specs:
            annotate_camera_videos_combined(
                video_tracker_output,
                config["frame_rate"],
                camera_overlay_specs,
                video_path=config["video_path"],
                start_frame=drill_start_frame,
                end_frame=video_end_frame,
            )
            for viz_key in camera_overlay_keys:
                _attach_audio(viz_key)

        if "annotate_map_video" in self.enabled_visualizations:
            annotate_map_video(
                config["Map Image"],
                video_map_points,
                config["frame_rate"],
                self.output_directory,
                self.video_basename,
                total_frames=processed_frames,
                inroom_ids=inroom_ids,
                start_frame=drill_start_frame,
                end_frame=video_end_frame,
                orientation_by_frame=orientation_by_frame or None,
            )

        coverage_data = None
        if self.boundary is not None:
            if "annotate_map_with_gaze" in self.enabled_visualizations:
                annotate_map_with_gaze(
                    map_image=config["Map Image"],
                    pixel_mapper=self.mapper,
                    gaze_info=video_gaze_info,
                    room_boundary_coords=list(self.boundary.exterior.coords),
                    frame_rate=config["frame_rate"],
                    output_directory=self.output_directory,
                    video_basename=self.video_basename,
                    inroom_ids=inroom_ids,
                    show_inroom_gaze=False,
                    half_angle_deg=half_visual_angle_deg,
                    alpha=0.1,
                    total_frames=processed_frames,
                    accumulated_clear=True,
                    start_frame=drill_start_frame,
                    end_frame=video_end_frame,
                )

            if needs_room_coverage:
                coverage_data = compute_room_coverage(
                    map_image=config["Map Image"],
                    pixel_mapper=self.mapper,
                    gaze_info=gaze_info,
                    room_boundary_coords=list(self.boundary.exterior.coords),
                    frame_rate=config["frame_rate"],
                    total_frames=scored_frames,
                    inroom_ids=inroom_ids,
                    half_angle_deg=half_visual_angle_deg,
                    start_frame=drill_start_frame,
                    end_frame=drill_end_frame,
                )
                save_room_coverage_cache(coverage_data, self.output_directory, self.video_basename)

        # 3D skeleton plot video (pose3d backend only; inspection artifact,
        # color-coded by track id). No-ops when the run carries no z data.
        if bool(config.get("annotate_pose3d_plot", True)):
            try:
                from src.pose3d_viz import render_pose3d_plot_video
                render_pose3d_plot_video(
                    video_tracker_output,
                    frame_rate=config["frame_rate"],
                    output_directory=self.output_directory,
                    video_basename=self.video_basename,
                    video_path=config.get("video_path"),
                    start_frame=drill_start_frame,
                    end_frame=video_end_frame,
                )
            except Exception:
                logging.warning("Pose3D plot rendering failed; continuing.", exc_info=True)

        tracker_json_path = os.path.join(self.output_directory, f"{self.video_basename}_TrackerOutput.json")
        with open(tracker_json_path, "w") as f:
            # Compact separators: this is the largest sidecar (per-frame,
            # per-person keypoints) and machine-read only — indenting it
            # multiplies file size and write time for no reader.
            json.dump(tracker_output, f, separators=(",", ":"))
        logging.debug(f"Saved TrackerOutput to: {tracker_json_path}")
        logging.debug(
            f"Saved PositionCache to: {os.path.join(self.output_directory, f'{self.video_basename}_PositionCache.txt')}"
        )

        # Persist the runtime fps (read from the actual video) so offline
        # comparisons against this session's caches can recover the same
        # value rather than trusting the map JSON, which can drift.
        source_info: Dict[str, Any] = {"type": "file"}
        if is_stream and stream_report is not None:
            sv = stream_report.get("video") or {}
            # Stream gaps inside the drill window: those frames are repeats of
            # the last received frame, so the analysis there rests on held, not
            # observed, video. Surfaced so a reviewer can weigh the scores.
            drill_gaps: List[Dict[str, Any]] = []
            norm = getattr(stream.video, "normalizer", None)
            for g in (norm.gaps if norm is not None else []):
                g_lo = int(g["start_frame"])
                g_hi = g_lo + int(g["frames"]) - 1
                lo, hi = max(g_lo, drill_start_frame), min(g_hi, drill_end_frame)
                if hi >= lo:
                    drill_gaps.append({"start_frame": lo, "frames": hi - lo + 1,
                                       "sec": round((hi - lo + 1) / fps, 3) if fps > 0 else None})
            drill_repeated = sum(g["frames"] for g in drill_gaps)
            if drill_repeated:
                logging.warning(
                    "Stream gaps inside the drill window: %d repeated frames (%.2fs) in %d gap(s); "
                    "scores there rest on held frames.", drill_repeated,
                    drill_repeated / fps if fps > 0 else 0.0, len(drill_gaps),
                )
            source_info = {
                "type": "stream",
                "url": redact_url(config.get("stream_url")),
                "fps_source": sv.get("fps_source"),
                "metadata_fps": sv.get("metadata_fps"),
                "measured_fps": sv.get("measured_fps"),
                "source_size": sv.get("source_size"),
                "frames_duplicated": sv.get("frames_duplicated"),
                "frames_dropped": sv.get("frames_dropped"),
                "gap_count": sv.get("gap_count"),
                "timestamp_outliers": sv.get("timestamp_outliers"),
                "drill_window_repeated_frames": drill_repeated,
                "drill_window_repeated_sec": round(drill_repeated / fps, 3) if fps > 0 else None,
                "drill_window_gaps": drill_gaps[:100],
                "stop_reason": stream_report.get("stop_reason"),
                "audio_present": (stream_report.get("audio") or {}).get("present"),
                "report": stream.report_path,
                "capture": (stream_report.get("artifacts") or {}).get("capture"),
            }
        try:
            save_run_metadata(
                self.output_directory,
                self.video_basename,
                fps=float(config.get("frame_rate") or 0.0),
                video_path=config.get("video_path"),
                extra={"source": source_info},
            )
        except Exception:
            logging.warning("Failed to write run-metadata sidecar.", exc_info=True)

        assignment = {}
        dynamic_work_areas = {}
        pod_capture_data: Dict[int, Dict[str, Optional[float]]] = {}
        if needs_pod_processing:
            pods_cfg = config.get("POD", [])
            pod_groups = config.get("pod_groups", None)
            working_radius = config.get("pod_working_radius", 40.0)
            capture_threshold = config.get("pod_capture_threshold_sec", 0.1)

            # Build door axes (per-door (p̂_A, p̂_B, n_in, type)) so POD-by-entry
            # assignment uses the same direction frame as the entrance-vectors metric.
            door_axes = []
            if self.boundary is not None and getattr(self, "entry_polys", None):
                try:
                    boundary_pts = list(self.boundary.exterior.coords)
                    door_polys = [list(p.exterior.coords) for p in self.entry_polys]
                    door_axes = load_door_axes(boundary_pts, door_polys)
                except Exception:
                    door_axes = []

            assignment, dynamic_work_areas, pod_capture_data = run_pod_analysis(
                tracks_by_id=tracks_by_id,
                tracker_output=tracker_output,
                pods_cfg=pods_cfg,
                pod_groups=pod_groups,
                pixel_mapper=self.mapper,
                boundary=self.boundary,
                inroom_ids=inroom_ids,
                working_radius=working_radius,
                frame_rate=config["frame_rate"],
                capture_threshold_sec=capture_threshold,
                save_cache=True,
                output_directory=self.output_directory,
                video_basename=self.video_basename,
                start_frame=drill_start_frame,
                end_frame=drill_end_frame,
                door_axes=door_axes,
            )

            if "annotate_map_pod_video" in self.enabled_visualizations:
                annotate_map_pod_video(
                    config["Map Image"],
                    all_map_points=video_map_points,
                    assignment=assignment,
                    dynamic_work_areas=dynamic_work_areas,
                    pod_capture_data=pod_capture_data,
                    frame_rate=config["frame_rate"],
                    output_directory=self.output_directory,
                    video_basename=self.video_basename,
                    total_frames=processed_frames,
                    inroom_ids=inroom_ids,
                    start_frame=drill_start_frame,
                    end_frame=video_end_frame,
                )

            if "annotate_map_pod_with_paths_video" in self.enabled_visualizations:
                annotate_map_pod_with_paths_video(
                    config["Map Image"],
                    all_map_points=video_map_points,
                    assignment=assignment,
                    dynamic_work_areas=dynamic_work_areas,
                    pod_capture_data=pod_capture_data,
                    frame_rate=config["frame_rate"],
                    output_directory=self.output_directory,
                    video_basename=self.video_basename,
                    total_frames=processed_frames,
                    inroom_ids=inroom_ids,
                    start_frame=drill_start_frame,
                    end_frame=video_end_frame,
                )

        context = MetricContext(
            tracker_output=tracker_output,
            all_frames=all_frames,
            tracks_by_id=tracks_by_id,
            gaze_info=gaze_info,
            bbox_details=bbox_details,
            keypoint_details=keypoint_details,
            fall_frames=fall_frames,
            map_points=all_map_points,
            entry_ids=entry_ids,
            inroom_ids=inroom_ids,
            room_coverage=coverage_data,
            pod_capture=pod_capture_data,
            drill_start_frame=drill_start_frame,
            drill_end_frame=drill_end_frame,
            drill_window_meta=drill_window.to_dict(),
            pixel_mapper=self.mapper,
            pod_orientation=pod_orientation_data,
        )

        # Clearance map + overlays were produced in the combined camera pass
        # above; here we only persist the cache and expose it to metrics.
        if clearance_map is not None:
            save_threat_clearance_cache(clearance_map, self.output_directory, self.video_basename)
            context.threat_clearance = clearance_map

        _say("  computing metrics...")
        metric_scores = []
        # Stash select metric instances so build_analysis_session can pull
        # per-metric extras (excursion summaries, etc.) without us having to
        # plumb every metric class through the function signature.
        move_along_wall_metric = None
        for m in metrics:
            # Wall-adherence is measured across the full pre-drill + drill
            # span (frame 1 → drill_end_frame), not just the in-drill window.
            # Mutate the context's drill_start_frame only for this metric and
            # restore it after so other metrics still see the detected start.
            if getattr(m, "metricName", "") == "STAY_ALONG_WALL":
                saved_drill_start = context.drill_start_frame
                context.drill_start_frame = 1
                try:
                    m.process(context)
                finally:
                    context.drill_start_frame = saved_drill_start
            else:
                m.process(context)
            score = m.getFinalScore()

            metric_entry = {
                "metric_name": m.metricName,
                "score": score,
                "timestamp": config["start_time"],
            }
            metric_scores.append(metric_entry)

            if getattr(m, "metricName", "") == "STAY_ALONG_WALL":
                move_along_wall_metric = m

        save_metrics_cache(metric_scores, self.output_directory, self.video_basename)

        # POD-orientation artifacts: the one-glance sectors snapshot, the
        # POD-frame camera still (from the tracking overlay so IDs are
        # visible), and the diagnostic JSON sidecar.
        pod_sectors_path = None
        pod_camera_path = None
        if pod_orientation_data is not None:
            try:
                with open(
                    os.path.join(
                        self.output_directory,
                        f"{self.video_basename}_PodOrientation.json",
                    ),
                    "w",
                ) as f:
                    from src.orientation import POD_JSON_SCHEMA_VERSION

                    json.dump(
                        {"schema_version": POD_JSON_SCHEMA_VERSION,
                         **pod_data_public(pod_orientation_data)},
                        f, indent=2,
                    )
                if pod_orientation_data["status"] == "ok":
                    from .helper_functions import _build_track_color_cache, _get_track_color

                    predefined_colors, color_cache = _build_track_color_cache()
                    pod_colors = {
                        tid: _get_track_color(tid, set(inroom_ids or []), color_cache, predefined_colors)
                        for tid in pod_orientation_data["team_ids"]
                    }
                    pod_metrics_bundle = {
                        "sectors": pod_orientation_data["_sectors"],
                        "POD_SECTOR_COVERAGE": pod_orientation_data["metrics"]["POD_SECTOR_COVERAGE"],
                        "POD_MUTUAL_FACING": pod_orientation_data["metrics"]["POD_MUTUAL_FACING"],
                        "violators": pod_orientation_data["violators"],
                        "flagged_pairs": pod_orientation_data["flagged_pairs"],
                    }
                    pod_sectors_path = os.path.join(
                        self.output_directory, f"{self.video_basename}_POD_Sectors.png"
                    )
                    render_pod_sectors_png(
                        pod_sectors_path,
                        config["Map Image"],
                        pod_orientation_data["_members"],
                        pod_metrics_bundle,
                        pod_colors,
                        {"frame": pod_orientation_data["pod_frame"],
                         "sec": pod_orientation_data["pod_sec"]},
                        fps,
                        pod_orientation_data["sector_angle_degrees"],
                    )
                    overlay_video = os.path.join(
                        self.output_directory,
                        f"{self.video_basename}_Tracking_Overlays.mp4",
                    )
                    if os.path.exists(overlay_video):
                        pod_camera_path = save_pod_camera_frame(
                            overlay_video,
                            os.path.join(
                                self.output_directory,
                                f"{self.video_basename}_POD_CameraFrame.png",
                            ),
                            pod_orientation_data["pod_frame"],
                            drill_start_frame,
                            pod_orientation_data["pod_sec"],
                        )
            except Exception:
                logging.exception("Failed to write POD-orientation artifacts")

        # When drill-window detection is enabled the transcription has
        # already run synchronously after the pose loop, so there is no
        # background thread to join here. The legacy parallel-thread path
        # (drill_window_enabled=False) joins earlier — right after the pose
        # loop, before drill-window decisions are made — so the sidecar is on
        # disk before downstream consumers run.

        position_cache_path = os.path.join(
            self.output_directory,
            f"{self.video_basename}_PositionCache.txt",
        )
        gaze_cache_path = os.path.join(
            self.output_directory,
            f"{self.video_basename}_GazeCache.txt",
        )
        empty_map_path = os.path.join(self.output_directory, "EmptyMap.png")
        # The file save_metrics_cache actually writes.
        metrics_cache_path = os.path.join(
            self.output_directory,
            f"{self.video_basename}_Metrics.csv",
        )
        analysis_json_path = os.path.join(
            self.output_directory,
            f"{self.video_basename}_Analysis.json",
        )

        try:
            move_summary = None
            if move_along_wall_metric is not None:
                move_summary = {
                    "score": float(move_along_wall_metric.getFinalScore()),
                    "per_entrant": list(
                        getattr(move_along_wall_metric, "_per_entrant_summary", []) or []
                    ),
                }
            analysis_session = build_analysis_session(
                tracks_by_id=tracks_by_id,
                inroom_ids=inroom_ids,
                frame_rate=config["frame_rate"],
                config=config,
                video_basename=self.video_basename,
                video_path=config.get("video_path"),
                total_frames=processed_frames,
                duration_sec=(processed_frames / config["frame_rate"]) if config.get("frame_rate") else None,
                start_time=config.get("start_time"),
                map_img=config.get("Map Image"),
                output_directory=self.output_directory,
                tracker_output_json_path=tracker_json_path,
                position_cache_path=position_cache_path,
                gaze_cache_path=gaze_cache_path,
                empty_map_path=empty_map_path,
                drill_window=drill_window,
                metric_flags=list(getattr(context, "metric_flags", []) or []),
                move_along_wall=move_summary,
                pod_orientation=(
                    pod_data_public(pod_orientation_data)
                    if pod_orientation_data is not None else None
                ),
                pod_sectors_path=pod_sectors_path,
                pod_camera_path=pod_camera_path,
                source_info=source_info,
            )
            # v2 artifacts shape: flat path under the data section (matches
            # the viewer's ArtifactsBlock mirror).
            data_artifacts = analysis_session.setdefault("artifacts", {}).setdefault("data", {})
            data_artifacts["metrics_cache"] = metrics_cache_path
            if is_stream:
                data_artifacts["stream_report"] = stream.report_path
                if source_info.get("capture"):
                    data_artifacts["stream_capture"] = source_info["capture"]
            if session_info is not None:
                # Every instructor press, placed on the video (viewer markers,
                # instructor filter and reference choice).
                analysis_session["session_control"] = session_info

            with open(analysis_json_path, "w") as f:
                json.dump(analysis_session, f, indent=4)
            logging.debug(f"Saved analysis session JSON to: {analysis_json_path}")
        except Exception:
            logging.error("Failed to build or save analysis session JSON.", exc_info=True)

        if is_stream:
            self.stream = None  # finalized; nothing left running
        _say(f"  done in {_elapsed(time.monotonic() - run_t0)} -> {self.output_directory}")
        return metric_scores

    def get_assessment(self, timestamp, metric_name):
        timestamp = int(timestamp)
        if self.writeXML:
            for viz_name in getattr(self, "enabled_visualizations", []) or []:
                suffix = VIS_VMETA_SUFFIX.get(viz_name)
                if not suffix:
                    continue
                generate_vmeta(self.output_directory, self.video_basename, suffix)
            self.writeXML = False

        desired_metrics = []
        for metric in self.metrics:
            if metric["metric_name"] == metric_name:
                desired_metrics.append(metric)

        self.playback_time = max(timestamp, self.playback_time)
        if len(desired_metrics) > 0:
            logging.debug(f"Returning {len(desired_metrics)} results for query {metric_name} at time {timestamp}")
        else:
            logging.debug(f"Metric query for time {timestamp} received but no metrics match.")
        return json.dumps(desired_metrics, indent=4)

    def compare_expert(self, metric_name, current_run, other_run, *, output_dir):
        """Compare two runs on a single metric. Returns a JSON-encoded simplified payload.

        ``current_run`` and ``other_run`` must both be per-run directories that
        contain a ``RunInfo.json`` manifest (see ``src.utils.run_info``).
        Comparison artifacts (side-by-side images) are written to
        ``output_dir`` — never into the run folders themselves. Callers own
        the temp directory and its lifecycle.

        Return shape::

            {
              "metric_id": "ENTRANCE_VECTORS",
              "label": "Entrance Vectors",
              "current": {"score": ..., "role": ..., "run_id": ...},
              "other":   {"score": ..., "role": ..., "run_id": ...},
              "visualizations": [
                {"image_path": ..., "label": ..., "caption": ...},
                ...
              ],
              "explanation": "...one-sentence summary..."
            }

        The relative grading (above / at / near / below) is computed in the
        viewer from the two scores. We don't persist or transmit a
        context-independent assessment because the meaningful thresholds vary
        room-to-room.
        """
        logging.debug(f"Starting comparison for metric {metric_name}.")

        def _err(message: str, *, label: Optional[str] = None) -> str:
            return json.dumps(
                {
                    "metric_id": metric_name,
                    "label": label or _COMPARE_METRIC_LABELS.get(metric_name, metric_name),
                    "current": {"score": None, "role": None, "run_id": None},
                    "other": {"score": None, "role": None, "run_id": None},
                    "visualizations": [],
                    "explanation": message,
                },
                indent=4,
            )

        current_info = load_run_info(current_run) if current_run else None
        if current_info is None:
            return _err("Current run folder is missing or has no RunInfo.json manifest.")
        other_info = load_run_info(other_run) if other_run else None
        if other_info is None:
            return _err("Comparison run folder is missing or has no RunInfo.json manifest.")

        if not output_dir:
            return _err("No output_dir supplied for comparison artifacts.")
        os.makedirs(output_dir, exist_ok=True)

        config = None
        vmeta_path = current_info.get("vmeta_path")
        if vmeta_path and os.path.isfile(vmeta_path):
            try:
                config_path, _, _, _, _ = load_vmeta(vmeta_path)
                config = load_config(config_path)
            except Exception:
                logging.error("Unable to load config from vmeta_path: %s", vmeta_path, exc_info=True)
                config = None

        if config is not None:
            md = load_run_metadata(current_run) or load_run_metadata(other_run)
            md_fps = (md or {}).get("fps")
            try:
                md_fps_f = float(md_fps) if md_fps is not None else None
            except (TypeError, ValueError):
                md_fps_f = None
            if md_fps_f and md_fps_f > 0:
                config["frame_rate"] = md_fps_f

        # Prefer the lossless PNG, but accept the legacy JPG name as a
        # fallback so older run folders still work without re-processing.
        map_path = None
        for candidate in (
            os.path.join(current_run, "EmptyMap.png"),
            os.path.join(other_run, "EmptyMap.png"),
            os.path.join(current_run, "EmptyMap.jpg"),
            os.path.join(other_run, "EmptyMap.jpg"),
        ):
            if os.path.exists(candidate):
                map_path = candidate
                break
        map_image = cv2.imread(map_path) if map_path else None

        current_scores = _read_metrics_csv(current_run)
        other_scores = _read_metrics_csv(other_run)
        current_score = current_scores.get(metric_name)
        other_score = other_scores.get(metric_name)

        metric_label = _COMPARE_METRIC_LABELS.get(metric_name, metric_name)

        metric_map = {
            "ENTRANCE_HESITATION": EntranceHesitation_Metric,
            "ENTRANCE_VECTORS": EntranceVectors_Metric,
            "STAY_ALONG_WALL": MoveAlongWall_Metric,
            "IDENTIFY_AND_HOLD_DESIGNATED_AREA": POD_Metric,
            "TOTAL_TIME_OF_ENTRY": TotalEntryTime_Metric,
            "IDENTIFY_AND_CAPTURE_POD": IdentifyAndCapturePods_Metric,
            "POD_CAPTURE_TIME": CapturePodTime_Metric,
            "THREAT_CLEARANCE": ThreatClearance_Metric,
            "TEAMMATE_COVERAGE": TeammateCoverage_Metric,
            "THREAT_COVERAGE": ThreatCoverage_Metric,
            "FLOOR_COVERAGE": RoomCoverage_Metric,
            "TOTAL_FLOOR_COVERAGE_TIME": TotalRoomCoverageTime_Metric,
        }
        metric_cls = metric_map.get(metric_name)
        if metric_cls is None:
            return _err(f"Metric {metric_name} is not implemented for reference comparison.", label=metric_label)

        try:
            metric_obj = metric_cls(config or {})
        except TypeError:
            metric_obj = None
        target = metric_obj if metric_obj is not None else metric_cls

        try:
            legacy = target.expertCompare(
                session_folder=current_run,
                expert_folder=other_run,
                map_image=map_image,
            )
        except TypeError:
            try:
                legacy = target.expertCompare(current_run, other_run, map_image, config)
            except TypeError:
                try:
                    legacy = target.expertCompare(current_run, other_run, map_image)
                except Exception:
                    logging.error("Error while running reference comparison for %s", metric_name, exc_info=True)
                    return _err("Comparison failed unexpectedly. Check the engine logs.", label=metric_label)
        except Exception:
            logging.error("Error while running reference comparison for %s", metric_name, exc_info=True)
            return _err("Comparison failed unexpectedly. Check the engine logs.", label=metric_label)

        visualizations = _harvest_visualizations(legacy, metric_name, current_run, output_dir)

        explanation = ""
        if metric_obj is not None:
            try:
                explanation = metric_obj.explainComparison(current_score, other_score)
            except Exception:
                explanation = ""
        if not explanation:
            explanation = AbstractMetric.explainComparison(  # type: ignore[call-arg]
                metric_obj if metric_obj is not None else AbstractMetric({}),
                current_score,
                other_score,
            )

        payload = {
            "metric_id": metric_name,
            "label": metric_label,
            "current": {
                "score": current_score,
                "role": current_info.get("role"),
                "run_id": current_info.get("run_id"),
            },
            "other": {
                "score": other_score,
                "role": other_info.get("role"),
                "run_id": other_info.get("run_id"),
            },
            "visualizations": visualizations,
            "explanation": explanation,
        }
        return json.dumps(payload, indent=4)

    def make_path(self, raw_path):
        paths = []
        max_len = int(np.max(raw_path[:, 0]))
        for trk_idx in np.unique(raw_path[:, 1]):
            idx_path = raw_path[raw_path[:, 1] == trk_idx]
            idx_path_corrected = []
            for frame_num in range(1, max_len + 1):
                raw_frame = np.squeeze(idx_path[idx_path[:, 0] == frame_num])
                if raw_frame is not None and len(raw_frame) > 0:
                    idx_path_corrected.append((raw_frame[2], raw_frame[3]))
                else:
                    idx_path_corrected.append(None)
            paths.append(idx_path_corrected)
        return paths