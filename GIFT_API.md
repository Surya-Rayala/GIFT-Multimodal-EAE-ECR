# GIFT API reference

The XML-RPC calls GIFT can make to the EAE. Start the EAE with `python run_engine.py`
(port 8000 by default). It answers on `http://localhost:8000/`, each call on its own
thread, so presses and status polls work while `mt_initialize` runs.

## The calls

| Call | Returns | Blocks |
|---|---|---|
| `mt_initialize(messages, vmeta_paths, output_path)` | `"ready"`, `"cancelled"`, `"busy"` or `"error"` | until the results exist |
| `get_assessment(timestamp, metric_name)` | JSON text: an array of results | no |
| `instructor_start(instructor_id, press_time_ms)` | [status](#status) struct | no |
| `instructor_stop(instructor_id, press_time_ms)` | status struct | no |
| `session_status()` | status struct | no |
| `end_session()` | status struct | no |
| `_string(text)` | `"_"` + text | no |

Epoch milliseconds are sent as strings (`"1765200000000"`): XML-RPC integers are 32-bit.

### mt_initialize

`mt_initialize(messages, vmeta_paths, output_path)` analyzes one session.

| Parameter | Type | Meaning |
|---|---|---|
| `messages` | array of strings | Not used: pass `[]`. |
| `vmeta_paths` | array of strings | The session's `.vmeta.xml` files, one per camera. Each names a recorded video or a live stream URL ([vmeta format](README.md#the-vmeta-file)). |
| `output_path` | string | The folder the session's results are written to. Created if missing. |

| Returns | Meaning |
|---|---|
| `"ready"` | The results exist: call `get_assessment`. |
| `"cancelled"` | A live session ended before anyone pressed start. No results. |
| `"busy"` | Another `mt_initialize` is running. Nothing was done. |
| `"error"` | A vmeta, config, video or stream could not be processed; the EAE's log says why. |

- Recorded videos are analyzed at once. Live streams wait for the first
  `instructor_start` and run until every instructor who pressed start has pressed stop.
- It blocks for the whole analysis: call it from a worker thread with no reply timeout.
- One session at a time: start the next after the previous call returned.
- Each vmeta path is analyzed once per EAE process. A path already analyzed is skipped
  and its earlier results stand; pass a new vmeta file to analyze it again.

### get_assessment

`get_assessment(timestamp, metric_name)` returns the scores of one metric.

| Parameter | Type | Meaning |
|---|---|---|
| `timestamp` | string or integer | GIFT's playback time (epoch ms). Must be a whole number. It does not filter the results. |
| `metric_name` | string | `ENTRANCE_VECTORS`, `ENTRANCE_HESITATION`, `TOTAL_TIME_OF_ENTRY`, `STAY_ALONG_WALL`, `POD_SECTOR_COVERAGE` or `POD_MUTUAL_FACING`. Any other name returns `[]`. |

It returns JSON text, one object per vmeta analyzed:

```json
[
    {
        "metric_name": "ENTRANCE_VECTORS",
        "score": 1.0,
        "assessment": "above",
        "timestamp": 1631202028000
    }
]
```

| Field | Meaning |
|---|---|
| `metric_name` | the metric asked for |
| `score` | 0 to 1, higher is better; `-1` when it could not be scored |
| `assessment` | **Temporary.** The score as a word, because GIFT currently reads only this: `above` (score > 0.9), `at` (> 0.5), `below` (0 to 0.5), `unknown` (could not be scored; GIFT leaves the node unchanged). It will be removed once GIFT reads `score`. |
| `timestamp` | the `start_time` of the vmeta the score came from (epoch ms) |

- Call it after `mt_initialize` returned `"ready"`. Every call returns the same results.
- Results accumulate for the life of the EAE process, oldest first. To pick one
  session's scores, match `timestamp` to the `start_time` in that session's vmeta.
- The first call also writes a `.vmeta.xml` beside each overlay video of the last
  session (`{title}_Tracking_Overlays.vmeta.xml`, ...), once per EAE process.

### instructor_start / instructor_stop

`instructor_start(instructor_id, press_time_ms)` and
`instructor_stop(instructor_id, press_time_ms)`: an instructor pressed **start** or
**stop**. They act on live-stream sessions only.

| Parameter | Type | Meaning |
|---|---|---|
| `instructor_id` | string | Who pressed: any non-empty text that identifies the instructor. |
| `press_time_ms` | string | GIFT's time of the press (epoch ms), or `""`. Kept for the record only. |

Each returns the [status](#status) with `accepted` and `effect`:

| `effect` | Meaning | Counted |
|---|---|---|
| `started` | first start: the analysis began | yes |
| `joined` | another instructor started observing the same drill | yes |
| `stopped` | this instructor stopped; others are still observing | yes |
| `ended` | the last observing instructor stopped: the analysis ends | yes |
| `already_started` / `already_stopped` | repeated press | no |
| `not_started` | stop from someone who never pressed start | no |
| `after_end` | press after the analysis ended | no |
| `missing_instructor_id` | empty `instructor_id`; refused (`accepted: false`) | no |
| `no_session_waiting` | no live session is armed or running; refused (`accepted: false`) | no |

- A press is placed on the video when the EAE receives it, so forward presses right
  away.
- An instructor who stopped can press start again to rejoin while others still observe.

### session_status

`session_status()` returns the [status](#status) of the current or last live session.
Safe to call at any time.

### end_session

`end_session()` ends the live session from GIFT. Before the first start, the session is
cancelled and `mt_initialize` returns `"cancelled"`. While running, the analysis ends
now, with results. Otherwise nothing changes.

It returns the status with `accepted: true` and `effect` set to the state after the
call.

### _string

`_string(text)` returns `"_"` followed by `text`. Use it to check that the EAE is up.

## Status

| Field | Type | Meaning |
|---|---|---|
| `state` | string | `idle`, `waiting`, `running`, `finishing`, `done` or `cancelled` (below) |
| `session_id` | string | id of the current live session (`""` before the first) |
| `active_instructors` | array of strings | who pressed start and has not pressed stop |
| `started_by` | array of strings | everyone who pressed start, in order |
| `presses` | int | presses recorded in this session |
| `end_reason` | string | why the analysis ended (below); `""` until then |
| `waiting_sec` | double | time armed, while `waiting` |
| `running_sec` | double | time since the first start |
| `streams` | array of structs | per stream: `title`, `receiving`, `recording`, `recorded_mb`, `seconds_since_data` |
| `progress` | struct | `title`, `processed_sec`, `behind_live_sec` (when known) |
| `accepted` | boolean | press and `end_session` replies only |
| `effect` | string | press and `end_session` replies only |

| `state` | Meaning |
|---|---|
| `idle` | no session since the EAE started |
| `waiting` | armed: receiving the streams, waiting for the first start |
| `running` | analyzing |
| `finishing` | the analysis ended; computing the results |
| `done` | the last `mt_initialize` returned |
| `cancelled` | the last live session ended with no start |

| `end_reason` | When |
|---|---|
| `instructor_stop` | the last instructor pressed stop |
| `ended_by_gift` | `end_session()` was called |
| `no_start_within_stream_max_wait_sec` | nobody pressed start in time (4 h) |
| `max_after_drill_end` | nobody pressed stop within 120 s of "room clear" |
| `max_after_entry` | no "room clear" and no stop within 600 s of the first entry |
| `max_frames_after_first_entry` | the room config's frame cap after the first entry |
| `max_duration` | 1 h of stream analyzed |
| `stream_ended` | the stream stopped arriving |
