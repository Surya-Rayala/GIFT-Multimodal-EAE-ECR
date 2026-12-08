# Speech Transcription & Drill-End Detection

The pipeline detects the **drill end** from the audio ("first room is clear")
and computes every metric over `[drill_start, drill_end]`. Drill *start* comes
from the tracker (first entry crossing); drill *end* comes from speech
transcription. Processing and the artifact videos go on past the drill end (a
recorded video to its end, a live stream until the last instructor stop), so
the instructor can move the end either way in the Analysis Viewer.

## ASR engine — NeMo Parakeet-TDT

Speech-to-text is **NVIDIA NeMo Parakeet** (`nvidia/parakeet-tdt-0.6b-v2`, an
`EncDecRNNTBPEModel`). It is fast, accurate on English command speech, emits
word- and segment-level timestamps directly (no separate alignment model), and
— being RNN-T — does not hallucinate text on silence, so **no external VAD is
required**. The checkpoint (~2.4 GB) downloads to the HuggingFace cache on
first run.

`nemo_toolkit[asr]` keeps `torch>=2.6` (the repo's conda-forge torch 2.8 is
fine) and `numpy>=2`; it pins `transformers~=4.57`. The env caps
`setuptools<81` so `pkg_resources` (used by `libs/Track`) stays available.

## Streaming, forward-only, to the end of processing

Transcription is **stream-compatible**: it never seeks to end-of-file and never
loads the whole clip. The speech models (Parakeet, and the denoiser if enabled)
load before the frame loop starts (for a live stream, while it waits for the
start press), so loading never stalls the drill. As soon as the tracker confirms
the first entry, a background worker (`src/utils/drill_stream.py`) reads the
audio in forward chunks from an `AudioChunkSource` (`src/utils/audio_stream.py`),
grows a buffer, and re-transcribes it each step.

- The moment the call is confirmed, the drill end is reported to the frame loop.
- The worker keeps transcribing to the end of the audio, so the transcript covers
  everything processed and later calls are available as alternative ends.
- A pass never re-transcribes more than `asr_stream_max_buffer_sec` (60 s) of
  audio. Finished segments that end at least one chunk before the buffer end are
  kept as final and their audio is dropped. Long sessions therefore cost the same
  per pass as short ones.

**Drill-end rule** (`DrillEndDetector` in `src/utils/drill_window.py`):
- The call is the **first** transcript segment in which every word of one of the
  `drill_end_calls` (default `["room clear"]`) is spoken after the drill start, in
  any order ("first room is clear" counts; "room's" counts as "room").
- Teams word the call differently, so the config can list several calls
  (`["room clear", "all clear"]`). Any of them counts and the earliest one heard
  ends the drill. The call that was heard is stored as `end_anchor.call`.
- Two consecutive passes must hear the call at the same time (±0.5 s), so a one-off
  mis-hearing of "clear" cannot end the drill early.
- The drill ends at the **word that completes the call**, plus the grace tail. Word
  timestamps are used because they stay put, while segment boundaries follow the ASR's
  punctuation, which can merge the call with seconds of later speech.
- The drill end therefore sits 0.5 s after "clear", which can be mid-sentence.
- Segments without word timing fall back to the segment end.
- The same rule serves the offline `compute_drill_window` and the prepass
  (`streaming_transcription: false`).
- Every later call is stored in `DrillWindow.candidates` with the drill end it
  would give (`end_frame`). The Analysis Viewer offers them as alternative ends.

**No call heard:** if the audio ends (or a live conversation is cut) before a
confirmed "room clear", the detector reports `end_uncertain`. A recorded video
then ends at its last frame. A live stream ends at the reference instructor's
stop press (the instructor who pressed start first; changeable in the viewer).
Neither case crashes.

**Live stream input** (the vmeta location is a `udp://…` / `rtsp://…` URL; see
[STREAMING.md](STREAMING.md)): the audio comes from the stream instead of an
ffmpeg file reader. It is split from the same MPEG-TS as the video and placed on
the video clock (t = 0 is frame 1; gaps become silence). Reads wait until the
audio has arrived and report the end once the stream has ended; everything after
that is unchanged. `streaming_transcription: false` is ignored for streams,
because the whole audio isn't available up front.

## Optional denoise

`enable_denoise` runs Facebook Denoiser (`dns48`) before ASR via
`DemucsStreamer` (`DenoiseSession` in `src/utils/denoise.py`) — a purpose-built
real-time streamer that carries internal state across chunks, so streamed
denoising is smooth (no chunk-boundary artifacts). Only the transcription
consumes denoised audio; saved videos keep the original track. Off by default.

Install note: the `denoiser` package is a **post-step**, not in
`environment.yml` — `pip install --no-deps denoiser==0.1.5`. Its metadata
over-pins `hydra-core<1.1` (used only by its training CLI), which conflicts
with NeMo's hydra 1.3.x; the inference path used here (`pretrained` +
`DemucsStreamer`) needs only torch and runs fine alongside NeMo (verified).
If the package is absent, `DenoiseSession` logs a warning and passes raw
audio through — the pipeline never breaks.

## Config keys

| Key | Default | Meaning |
|---|---|---|
| `enable_transcription` | true | Run ASR + drill-end detection |
| `streaming_transcription` | true | `true` = stream ASR in parallel with the frame loop (the live-stream path). `false` = static-video prepass: extract + denoise + transcribe the whole audio BEFORE the vision loop and release the ASR model first — for testing on memory-constrained machines; the drill end is then decided from the stored transcript (same first-call rule) at first entry. Ignored for live streams |
| `drill_window_enabled` | true | Auto-detect the drill start/end and compute the metrics over it |
| `asr_backend` | `parakeet` | ASR engine |
| `transcription_device` | `cpu` | NeMo device: `cpu`, `cuda`, or `mps` (`mps` verified ~15× faster per pass on Apple Silicon; default stays `cpu`) |
| `transcription_preroll_sec` | 5.0 | Audio context before the drill start |
| `asr_stream_chunk_sec` | 8.0 | Forward chunk size per pass |
| `asr_stream_confirm_sec` | 3.0 | Shorter chunk to confirm a tentative end |
| `asr_stream_max_buffer_sec` | 60.0 | Most audio re-transcribed per pass (older finished speech is kept as final) |
| `drill_end_calls` | `["room clear"]` | The calls that end the drill; any listed call counts, the earliest heard wins. Older configs' `drill_window_required_words` (`"room,clear"`) still reads as one call |
| `drill_window_min_align_score` | 0.4 | Lenient word-confidence gate |
| `drill_window_grace_tail_sec` | 0.5 | Padding after the word that completes the call |
| `enable_denoise` | false | FB Denoiser pre-pass |

## Artifacts

`{basename}_Transcription.json` — schema in `src/utils/transcription.py`:
`{schema_version, source_video_basename, language, model, aligned,
audio_window, denoise, segments:[{id, start, end, text, words:[{word, start,
end, score}]}]}`. `{basename}_DrillWindow.json` — the resolved window, the
matched segment, `end_anchor` (the word that ended the drill, with its
times), `candidates` (every call heard, with the `end_frame` each would give),
`end_source` (`speech`, `instructor_stop` or `last_frame`) and, for live
streams, `reference_instructor`. `{basename}_denoised.wav` when denoise is on.
