# Speech and the drill end

The metrics are computed over the **drill window**. Its start comes from the tracker (the
first entry through a door); its end comes from speech: the team's "room clear" call.
Processing and the overlay videos go on past the drill end (a recorded video to its end,
a live stream until the last instructor stop), so the instructor can move the end either
way in the Analysis Viewer.

- [The drill-end rule](#the-drill-end-rule)
- [Speech recognition](#speech-recognition)
- [Machines with little memory](#machines-with-little-memory)
- [Noise cleanup](#noise-cleanup)
- [Settings](#settings)
- [Files](#files)

## The drill-end rule

- The call is the **first** transcript segment, after the drill start, in which every
  word of one of the `drill_end_calls` (default `["room clear"]`) is spoken, in any
  order. "First room is clear" counts; "room's" counts as "room".
- Teams word the call differently, so the config can list several calls
  (`["room clear", "all clear"]`). Any of them counts and the earliest one heard ends
  the drill.
- Two consecutive passes must hear the call at the same time (within 0.5 s), so a
  one-off mis-hearing cannot end the drill early.
- The drill ends at the **word that completes the call**, plus a 0.5 s grace tail.
  Word times are used because they stay put, while segment boundaries follow the
  recognizer's punctuation. The end can therefore fall mid-sentence. Segments without
  word times fall back to the segment end.
- Every later call is kept with the drill end it would give; the Analysis Viewer offers
  them as alternative ends.

**No call heard.** If the audio ends (or a live stream is cut) before a confirmed call,
the end is marked uncertain. A recorded video then ends at its last frame; a live stream
ends at the stop press of the instructor who pressed start first (or of the next who
pressed stop, if they never did), and the viewer can move it.

## Speech recognition

Speech-to-text is **NVIDIA NeMo Parakeet** (`nvidia/parakeet-tdt-0.6b-v2`). It is fast,
accurate on English command speech, and gives word and segment times directly. Being
RNN-T, it does not invent text during silence, so no voice-activity detector is needed.
The checkpoint (~2.4 GB) downloads to the Hugging Face cache on the first run (needs the
token from the [README](README.md#installation)).

It runs **forward only**, so it works on live streams: it never seeks to the end of the
file or loads the whole clip.

- The speech models load before the video loop starts (for a live stream, while it waits
  for the start press), so loading never stalls the drill.
- From the first entry, a background worker reads the audio in forward chunks, grows a
  buffer, and re-transcribes it each step. Once the call is confirmed, the drill end is
  reported to the video loop.
- The worker keeps transcribing to the end of the audio, so later calls are available
  as alternative ends.
- A pass never re-transcribes more than `asr_stream_max_buffer_sec` (60 s) of audio:
  finished segments are kept and their audio dropped, so long sessions cost the same per
  pass as short ones.

For a live stream, the audio comes from the same MPEG-TS as the video and is placed on
the video's clock (t = 0 is frame 1; lost audio becomes silence). See
[STREAMING.md](STREAMING.md).

## Machines with little memory

On a laptop such as a MacBook Air, streaming transcription runs at the moment of peak
load: the pose models, the 2.4 GB speech model and the optional denoiser are all in
memory at once, and the audio extraction can fail. The sign: the transcript stops after
the first ~8 s, the drill end is not found, and scores that depend on the window (e.g.
`STAY_ALONG_WALL`) change because the window falls back to the video's end. The video
metrics themselves are the same on every machine; only this audio path depends on load.

The engine retries a failed extraction once, logs an error (shown without `--verbose`),
and records it in `{title}_DrillWindow.json`'s `decision_reason` (e.g.
`audio_read_failed_at_25.1s_of_45.0s_audio`). When that happens, re-run with nothing else
open, or set the drill end in the Analysis Viewer.

For recorded videos on such machines, set `"streaming_transcription": false`. The whole
audio is then extracted, cleaned and transcribed **before** the video loop, and the
speech model is freed first. The drill end follows the same rule. Live streams ignore
this setting.

## Noise cleanup

`enable_denoise` runs Facebook's Denoiser (`dns48`) on the audio before speech
recognition. It is a real-time streamer that keeps its state across chunks, so there are
no seams between chunks. Only the transcription uses the cleaned audio; the videos keep
the original sound. Off by default.

It is an install post-step, not part of the environment:
`pip install --no-deps denoiser==0.1.5` (`--no-deps` because its metadata pins an old
`hydra-core` that conflicts with NeMo; the parts used here need only torch). Without the
package, the engine logs a warning and transcribes the raw audio.

## Settings

Top-level keys of the room config; all optional.

| Key | Default | Meaning |
|---|---|---|
| `enable_transcription` | true | Run speech recognition and drill-end detection. |
| `drill_window_enabled` | true | Find the drill start and end and compute the metrics over them. |
| `drill_end_calls` | `["room clear"]` | The calls that end the drill; the earliest heard wins. Older configs' `drill_window_required_words` (`"room,clear"`) reads as one call. |
| `streaming_transcription` | true | `false` transcribes the whole recording before the video loop ([above](#machines-with-little-memory)). Ignored for live streams. |
| `transcription_device` | `cpu` | `cpu`, `cuda` or `mps` (`mps` is about 15x faster per pass on Apple Silicon). |
| `asr_backend` | `parakeet` | The speech engine. |
| `transcription_preroll_sec` | 5.0 | Audio kept from before the drill start. |
| `asr_stream_chunk_sec` | 8.0 | Forward chunk per pass. |
| `asr_stream_confirm_sec` | 3.0 | Shorter chunk used to confirm a call. |
| `asr_stream_max_buffer_sec` | 60.0 | Most audio re-transcribed per pass. |
| `drill_window_min_align_score` | 0.4 | Lenient word-confidence gate. |
| `drill_window_grace_tail_sec` | 0.5 | Time kept after the word that completes the call. |
| `enable_denoise` | false | Clean the audio first ([Noise cleanup](#noise-cleanup)). |

## Files

- `{title}_Transcription.json`: the segments, each with its words and their times and
  scores (`segments: [{id, start, end, text, words: [{word, start, end, score}]}]`),
  plus the model, language and audio window.
- `{title}_DrillWindow.json`: the drill start and end, the matched segment, the word
  that ended the drill (`end_anchor`), every call heard with the end it would give
  (`candidates`), where the end came from (`end_source`: `speech`, `instructor_stop` or
  `last_frame`), `decision_reason` and, for live streams, whose stop press ended the drill
  (`reference_instructor`).
- `{title}_denoised.wav`, when noise cleanup is on.
