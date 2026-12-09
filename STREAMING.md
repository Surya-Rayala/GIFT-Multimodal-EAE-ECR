# Live streams

The EAE analyzes a live stream the same way as a recorded video. GIFT streams H.264 + AAC
as **MPEG-TS over UDP** (`udp://127.0.0.1:1234?pkt_size=1316` by default; GoPro feeds use
other addresses). GIFT copies the session vmeta to `stream-<name>.vmeta.xml`, replaces its
`location` with the stream URL, and passes it to `mt_initialize`. Instructors start and
stop the analysis from their tablets through GIFT; the calls are in
[GIFT_API.md](GIFT_API.md).

- [How a stream is recognized](#how-a-stream-is-recognized)
- [Start and stop](#start-and-stop)
- [When it ends](#when-it-ends)
- [What happens to a stream](#what-happens-to-a-stream)
- [Output files](#output-files)
- [Settings](#settings)
- [Limits](#limits)
- [Try it with a recorded video](#try-it-with-a-recorded-video)
- [Testing tools](#testing-tools)
- [Validation](#validation)

## How a stream is recognized

- A vmeta `location` is a stream when it is a URL (`scheme:...`) other than `file:`:
  `udp://`, `rtp://`, `rtsp://`, `srt://`, `tcp://`, `http(s)://`, or anything else ffmpeg
  can open. Paths, including Windows paths (`C:\...`), are files.
- The URL is used as written and is never joined onto the course folder.
- Any address or port works, so several cameras need no extra configuration.
- Output files are named from the vmeta **title**, the same as for a file run.

## Start and stop

1. **Armed.** `mt_initialize` starts listening to every stream of the session and loads
   the models, but analyzes nothing. The recorder keeps only the last
   `stream_preroll_sec` (10 s) of each stream in memory, so waiting uses no disk and
   almost no compute, for up to `stream_max_wait_sec` (4 h).
2. **First start press.** Every stream of the session is recorded from 10 s before the
   press, then analyzed in real time.
3. **More instructors.** Anyone may press start to observe the same drill; it stays one
   session. A stop counts only from someone who pressed start; a repeated press is
   recorded but changes nothing.
4. **Last stop.** The analysis ends when every instructor who pressed start has pressed
   stop, at the video that had reached the EAE when that press arrived.
5. **Results.** The scores are computed and `mt_initialize` returns `"ready"`.

**The drill end** is where the metrics are computed, not where processing stops:

- **"Room clear" heard:** the first confirmed call is the drill end. Processing goes on
  until the last stop, so the instructor can move the end either way in the Analysis
  Viewer, and later calls are offered as alternative ends. The scores equal those of a
  run that stopped exactly at the drill end.
- **No call heard:** the drill ends at the **reference instructor's** stop press and is
  marked uncertain. The reference is the instructor who pressed start first or, if they
  never pressed stop, the next one in start order who did. With no stop press at all,
  the drill ends at the last received frame. The Analysis Viewer can pick another
  reference or move the end.

## When it ends

| `stop_reason` | When | Result |
|---|---|---|
| `instructor_stop` | the last instructor who pressed start pressed stop | results |
| `ended_by_gift` | GIFT called `end_session()` while running | results |
| `max_after_drill_end` | not every instructor who started pressed stop within `stream_max_after_drill_end_sec` (120 s) of the confirmed "room clear" | results |
| `max_after_entry` | no "room clear", and not every instructor pressed stop, within `stream_max_after_entry_sec` (600 s) of the first entry | results |
| `max_duration` | `stream_max_duration_sec` (1 h) of stream processed | results |
| `stream_ended` | no data for `stream_idle_timeout_sec` (15 s): the sender finished or the link died | results |
| `connect_timeout` | nothing arrived within `stream_connect_timeout_sec` (120 s) of the start press | `"error"` |

The session is **cancelled** (no results; `mt_initialize` returns `"cancelled"`) when
nobody presses start within `stream_max_wait_sec`, or GIFT calls `end_session()` before
the start.

A stop that is never pressed doesn't hold the session open past these limits. Until
then, `session_status` lists who still has to press stop (`active_instructors`), so
GIFT can prompt them or call `end_session()`.

- A stream that ends before "room clear" still writes every output. The drill window
  ends at the reference instructor's stop (or the last received frame) and is marked
  `end_uncertain`.
- Results don't depend on machine speed or on when processing stopped: the metrics and
  every cache they read end at the drill end. Frames processed after it are kept apart
  (`*_AfterDrillEnd` files) for moving the end in the viewer.

## What happens to a stream

- **One recorder, both tracks.** An ffmpeg recorder receives the stream in real time and,
  from the start press on, saves it losslessly to `{title}_StreamCapture.ts`. Video and
  audio are both read from that file, so the recorder never drops packets, even when
  processing runs slower than real time. Each write is logged with its arrival time;
  that is how presses are placed on the video.
- **Timestamps, not arrival times.** Frame N is always at t = (N-1)/fps:
  - a missing frame (packet loss, a variable frame rate, an outage) is filled by
    repeating the previous frame and its pose result;
  - an extra frame is dropped;
  - a frame whose timestamp jumps more than 0.5 s must be confirmed by the next frames,
    so one stale or corrupt frame cannot shift the timeline;
  - a jump longer than the idle timeout cannot be an outage, so it is treated as a
    sender restart and joined up.
- **Frame rate from the stream.** Taken from the stream's metadata when it agrees with
  the measured timestamps, otherwise measured. A 30 fps feed of a room set up at 60 fps
  works.
- **Audio on the same clock.** Audio is placed by its timestamps relative to frame 1, and
  lost audio becomes silence of the right length. The speech recognizer hears exactly
  what was received.
- **A normal video afterwards.** `{title}.mp4` (the processed frames plus the stream
  audio) becomes the run's video for the overlays and the Analysis Viewer.
- **Several streams.** `mt_initialize` starts a recorder for every stream vmeta in the
  request before it processes the first one. The first start press starts recording on
  all of them and the last stop ends them together, so every camera covers the same
  span.

## Output files

Everything a recorded video produces ([README](README.md#output-files)), plus:

| File | Content |
|---|---|
| `{title}.mp4` | the analyzed stream as a normal video with audio |
| `{title}_StreamCapture.ts` | lossless capture of everything received (`stream_keep_capture`) |
| `{title}_StreamReport.json` | what arrived and how it was repaired: frame rate and its source, repeated and dropped frames, gaps, audio gaps, recorder issues, stop reason |
| `{title}_StreamRecorder.log` | the recorder's ffmpeg log |
| `{title}_TrackerOutput_AfterDrillEnd.json`, `{title}_PositionCache_AfterDrillEnd.txt` | frames processed after the drill end (read only when the end is moved later in the viewer) |

In `{title}_Analysis.json`:

- `session_control` lists every instructor press with the frame it marks, its effect and
  whether it counted, plus who started and why the session ended.
- `video.source` summarizes the stream; its `drill_window_repeated_frames` says how much
  of the drill window rests on repeated rather than received video.

## Settings

Top-level keys of the room config (the Config Builder's *Processing* step, *Live
streams*). All optional; used only when the vmeta points at a stream.

| Key | Default | Meaning |
|---|---|---|
| `stream_max_wait_sec` | 14400 | how long to wait, armed, for the first start press |
| `stream_preroll_sec` | 10 | video kept from before the first start press |
| `stream_connect_timeout_sec` | 120 | after the start press, how long to wait for the stream's video |
| `stream_idle_timeout_sec` | 15 | silence that ends the stream |
| `stream_max_after_drill_end_sec` | 120 | with no stop press: processing past the confirmed "room clear" |
| `stream_max_after_entry_sec` | 600 | with no stop press and no "room clear": processing past the first entry |
| `stream_max_duration_sec` | 3600 | cap on processed stream time |
| `stream_keep_capture` | true | keep `{title}_StreamCapture.ts` |
| `calibration_frame_size` | none | `[W, H]` of the video the room was mapped on; other sizes are scaled to it |
| `stream_frame_rate` | none | force the frame rate instead of detecting it |
| `stream_fps_probe_sec` | 2.0 | video used to measure the frame rate |
| `stream_max_gap_fill_sec` | idle timeout + 1 s | longest gap filled with repeated frames |
| `stream_discontinuity_sec` | idle timeout + 1 s | forward timestamp jump treated as a sender restart |
| `stream_udp_fifo_size` / `stream_udp_buffer_size` | 50000 x 188 B / 4 MiB | receive buffering |
| `stream_input_options` | `[]` | extra ffmpeg input options, e.g. `["-rtsp_transport", "tcp"]` |

UDP URLs get `fifo_size`, `overrun_nonfatal`, `buffer_size` and `timeout` added unless
they already set them. `streaming_transcription: false` cannot apply to a live stream and
is ignored, with a log line.

## Limits

- UDP sent before the EAE listens is lost, so start the stream after `mt_initialize`.
- A press marks the video that had reached the EAE when the press did. A press delayed
  in GIFT or on the network lands correspondingly later.
- A late join starts at the next keyframe (x264 places them up to ~4 s apart). If the
  team is already in view by then, their tracking history is missing.
- An outage longer than `stream_idle_timeout_sec` ends the session.
- Set `calibration_frame_size` when the stream's resolution differs from the video the
  room was mapped on (GoPro live previews usually do).
- Frames damaged by packet loss are analyzed as the decoder conceals them; only missing
  frames are repeated.
- Speech recognition reacts to tiny audio differences, so a stream's transcript can
  differ from a file's in unclear words. The drill end and the timing of the words both
  hear match.

## Try it with a recorded video

Copy a session vmeta (e.g. `input/run1.vmeta.xml` to `input/stream-run1.vmeta.xml`) and
change only its location:

```xml
<location>udp://127.0.0.1:1234?pkt_size=1316</location>
```

Then, in three terminals:

```bash
# 1. the EAE, armed and waiting for presses on port 8765
python run_engine_local.py input/stream-run1.vmeta.xml -o output/run1_live --control-port 8765

# 2. send a video the way GIFT does
ffmpeg -re -i input/Videos/Iguana/3-TrimmedV2.mp4 -map 0:v:0 -map 0:a:0 \
  -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 128k \
  -f mpegts "udp://127.0.0.1:1234?pkt_size=1316"

# 3. the instructor buttons
python tools/stream_sim/instructor.py start alice --port 8765
python tools/stream_sim/instructor.py status --port 8765
python tools/stream_sim/instructor.py stop alice --port 8765
```

Without `--control-port`, the analysis starts as soon as the stream arrives.

Or script it in one command (the analysis starts at once), and compare against a file
run of the same video:

```bash
python tools/stream_sim/run_scenario.py --name try1 --out output/stream_sim \
  --source input/Videos/Iguana/3-TrimmedV2.mp4 --vmeta input/run1.vmeta.xml \
  --encode "-map 0:v:0 -map 0:a:0 -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 128k"
python run_engine_local.py input/run1.vmeta.xml -o output/run1_file
python tools/stream_sim/compare_runs.py output/run1_file output/stream_sim/try1/run
```

## Testing tools

In `tools/stream_sim/`:

- `run_scenario.py` streams a video to the full EAE the way GIFT does, optionally
  through the proxy below. `--press "12:start:alice,36:stop:alice"` scripts the presses
  (seconds after the sender started; `"34:end"` = GIFT ends the session); without it the
  analysis starts at once.
- `udp_impair_proxy.py` adds packet loss, loss bursts, outages, jitter, reordering,
  duplication and bandwidth limits.
- `compare_runs.py` compares two runs: scores, drill window, every timeline event and
  flag, transcript, tracker and videos (`--offset-sec` for a late join).
- `instructor.py` presses start or stop, polls the status, or ends the session, against
  `run_engine.py` or `run_engine_local.py --control-port`.

Example, a 1 s outage during the entries:

```bash
python tools/stream_sim/run_scenario.py --name outage --out output/stream_sim \
  --source input/Videos/Iguana/3-TrimmedV2.mp4 --vmeta input/run1.vmeta.xml \
  --encode "-map 0:v:0 -map 0:a:0 -c:v libx264 -preset veryfast -crf 20 -c:a aac -b:a 128k" \
  --proxy "--outage 23.8:1"
```

## Validation

Three test clips (`run1` to `run3`), about 16 stream conditions each, were compared with
static runs of the same clips:

| Condition | Result vs the static run |
|---|---|
| Lossless stream of the same file | identical: scores, drill window, every timeline event and flag, tracker on every frame |
| GIFT-style re-encode; EAE waiting for the sender; sender restart; 29.97 fps; variable frame rate; half resolution; 40 Mbps link; outages before the drill (up to 12 s) | same drill window and events; scores within 0.05 (re-encoding noise) |
| Late join or freeze right before the first entry | same timeline; tracking can differ because the team's history is cut off |
| Outage during the entries; heavy packet loss | scores change where video was missing; the run reports how much |

Instructor start/stop, on the same clips with lossless streams:

| Condition | Result |
|---|---|
| Analysis started at once | same as a static run: scores, every timeline event and flag, tracker on every frame; the drill end within one speech-recognition step (80 ms) |
| Two instructors, first start 12 s into the stream, repeated and uncounted presses | recording began 10 s before the start press; same scores and events, shifted by 2 s; every press lands on the frame that had arrived with it |
| Nobody presses stop | ends `stream_max_after_drill_end_sec` after "room clear"; same scores |
| No "room clear" | the drill ends at the reference instructor's stop; choosing the other instructor in the viewer moves it to theirs |
| GIFT ends the session / nobody starts | results up to that moment / cancelled, no output |

Recorded videos give byte-identical metrics and caches with and without start/stop
support, and the same stream gives identical results whether or not processing runs
past the drill end.
