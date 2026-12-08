"""Streaming drill-end locator: forward-chunked transcription that finds the
drill end as soon as it is spoken and keeps transcribing to the end of the
audio.

Ties together an :class:`AudioChunkSource` (forward, never-to-EOF), a load-once
:class:`TranscriptionSession`, an optional streaming :class:`DenoiseSession`,
and the incremental :class:`DrillEndDetector`. The engine calls
:func:`locate_drill_end_streaming` from its background worker; the same
function is exercised directly in tests.

Approach: keep a denoised buffer; each step read the next forward chunk,
(optionally) denoise it, append, re-transcribe the buffer, and feed the
detector. The first LocalAgreement-confirmed "room clear" fixes the drill end
(``on_confirmed`` reports it at once); transcription then continues to the end
of the audio, so the transcript covers everything processed and later calls
are available as alternative ends.

A pass never transcribes more than ``asr_stream_max_buffer_sec`` of audio:
once the buffer is longer, the segments that end at least one chunk before the
buffer end are committed (final) and their audio is dropped. Long sessions
therefore cost the same per pass as short ones.

If the source ends before a confirmed call, the detector falls back to the
batch rule over everything heard (or ``end_uncertain``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .audio_stream import AudioChunkSource, FileAudioChunkSource, SAMPLE_RATE
from .drill_window import DrillEndDetector, DrillWindow, clearance_calls

logger = logging.getLogger(__name__)

DEFAULT_MAX_BUFFER_SEC = 60.0


@dataclass
class StreamingResult:
    window: DrillWindow
    segments: List[Dict[str, Any]] = field(default_factory=list)
    last_audio_sec: float = 0.0        # how far into the audio we transcribed
    passes: int = 0                    # number of transcription passes
    elapsed_sec: float = 0.0
    audio_start_sec: float = 0.0       # timeline offset of ``audio`` / segments
    audio: Optional[np.ndarray] = None  # denoised audio (only when denoising)
    confirmed_after_sec: Optional[float] = None  # audio read when the end was confirmed


def _commit_point(segments: List[Dict[str, Any]], limit_sec: float) -> int:
    """How many leading segments end at or before ``limit_sec``."""
    n = 0
    for seg in segments:
        end = seg.get("end")
        if not isinstance(end, (int, float)) or float(end) > limit_sec:
            break
        n += 1
    return n


def locate_drill_end_streaming(
    *,
    source_path: str,
    drill_start_frame: int,
    fps: float,
    frame_total: int,
    config: Optional[Dict[str, Any]],
    session,                       # TranscriptionSession (already constructed)
    denoise_session=None,          # optional DenoiseSession
    audio_source: Optional[AudioChunkSource] = None,
    on_confirmed: Optional[Callable[[DrillWindow], None]] = None,
    clock=time.monotonic,
) -> StreamingResult:
    config = config or {}
    fps = float(fps or config.get("frame_rate") or 30.0)
    preroll = float(config.get("transcription_preroll_sec", 5.0) or 0.0)
    chunk_sec = float(config.get("asr_stream_chunk_sec", 8.0) or 8.0)
    confirm_sec = float(config.get("asr_stream_confirm_sec", 3.0) or 3.0)
    max_buffer_sec = max(2.0 * chunk_sec, float(
        config.get("asr_stream_max_buffer_sec", DEFAULT_MAX_BUFFER_SEC) or DEFAULT_MAX_BUFFER_SEC))

    drill_start_sec = (max(1, int(drill_start_frame)) - 1) / fps if fps > 0 else 0.0
    audio_start = max(0.0, drill_start_sec - max(0.0, preroll))

    src = audio_source or FileAudioChunkSource(source_path, sample_rate=SAMPLE_RATE)
    detector = DrillEndDetector(
        drill_start_frame=drill_start_frame, fps=fps,
        total_frames=frame_total, config=config,
    )

    t0 = clock()
    buffer: Optional[np.ndarray] = None   # audio not yet committed, from buf_start
    buf_start = audio_start
    committed: List[Dict[str, Any]] = []  # final segments (their audio is dropped)
    latest: List[Dict[str, Any]] = []     # committed + the last pass
    kept: List[np.ndarray] = []           # every denoised chunk, for the artifact
    pos = audio_start
    window: Optional[DrillWindow] = None
    confirmed_after: Optional[float] = None
    passes = 0
    try:
        while True:
            dur = confirm_sec if (window is None and detector.has_pending) else chunk_sec
            chunk = src.read(pos, dur)
            if chunk is None:                     # source exhausted -> EOF
                break
            if denoise_session is not None:
                try:
                    chunk = denoise_session.feed(chunk)
                except Exception:
                    logger.warning("denoise chunk failed; using raw audio.", exc_info=True)
            pos += dur
            if chunk is None or chunk.size == 0:
                continue
            if denoise_session is not None:
                kept.append(chunk)
            buffer = chunk if buffer is None else np.concatenate([buffer, chunk])
            segments = session.transcribe_audio(buffer, offset_sec=buf_start)
            passes += 1
            latest = committed + list(segments)
            if window is None:
                window = detector.update(latest)
                if window is not None:
                    confirmed_after = pos
                    if on_confirmed is not None:
                        try:
                            on_confirmed(window)
                        except Exception:
                            logger.warning("on_confirmed callback failed.", exc_info=True)
            if buffer.size / SAMPLE_RATE > max_buffer_sec:
                buffer, buf_start = _commit(buffer, buf_start, segments, committed,
                                            buf_start + buffer.size / SAMPLE_RATE - chunk_sec,
                                            max_buffer_sec)
    finally:
        if audio_source is None:
            src.close()
        if denoise_session is not None:
            # Drain the streamer's retained tail so the denoised audio (kept
            # as the ``_denoised.wav`` artifact) covers the full span read.
            try:
                tail = denoise_session.flush()
                if tail is not None and getattr(tail, "size", 0) > 0:
                    kept.append(tail)
            except Exception:
                pass

    if window is None:
        detector._segments = latest
        window = detector.finalize()
        # A mid-stream extraction failure (not a real EOF) truncated the
        # transcript — say so in the sidecar so a wrong/missing drill end is
        # diagnosable from the artifacts alone.
        fail_at = getattr(src, "failed_at_sec", None)
        if fail_at is not None:
            total = getattr(src, "audio_duration_sec", None)
            window.decision_reason += (
                f"; audio_read_failed_at_{fail_at:.1f}s"
                + (f"_of_{total:.1f}s_audio" if total else "")
            )

    segments_out = [dict(seg, id=i) for i, seg in enumerate(latest)]
    # Every call heard in the final transcript, including later ones: the
    # viewer offers them as alternative drill ends.
    window.candidates = clearance_calls(segments_out, detector.drill_start_sec, config)

    return StreamingResult(
        window=window,
        segments=segments_out,
        last_audio_sec=pos,
        passes=passes,
        elapsed_sec=clock() - t0,
        audio_start_sec=audio_start,
        audio=np.concatenate(kept) if kept else None,
        confirmed_after_sec=confirmed_after,
    )


def _commit(buffer: np.ndarray, buf_start: float, segments: List[Dict[str, Any]],
            committed: List[Dict[str, Any]], limit_sec: float, max_buffer_sec: float):
    """Commit the segments that end by ``limit_sec`` and drop their audio.

    Cutting at a segment end keeps every word whole. With no segment boundary
    in reach (continuous speech) the buffer may grow to twice the cap before
    it is cut at ``limit_sec``; silence (no segments) is simply dropped.
    """
    n = _commit_point(segments, limit_sec)
    if n:
        cut_sec = float(segments[n - 1]["end"])
        committed.extend(segments[:n])
    elif not segments or buffer.size / SAMPLE_RATE > 2.0 * max_buffer_sec:
        if segments:
            logger.warning("No pause to cut the transcription buffer at; cutting mid-speech "
                           "at %.1f s.", limit_sec)
        cut_sec = limit_sec
    else:
        return buffer, buf_start
    drop = int(round((cut_sec - buf_start) * SAMPLE_RATE))
    drop = max(0, min(buffer.size, drop))
    return buffer[drop:], buf_start + drop / SAMPLE_RATE
