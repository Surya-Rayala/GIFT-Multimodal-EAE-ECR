# GIFT API (XML-RPC)

How GIFT talks to the EAE: one session per `mt_initialize`, and the instructor tablet's
**start** / **stop** buttons for live streams.

The EAE is an XML-RPC server (`python run_engine.py`, port 8000 by default). Every call
is answered on its own thread, so presses and status polls work while `mt_initialize`
is running.

## The calls

| Call | Returns | Use |
|---|---|---|
| `mt_initialize(messages, vmeta_paths, output_path)` | `"ready"`, `"cancelled"`, `"busy"`, `"error"` | Process one session. Blocks until the results are ready. |
| `instructor_start(instructor_id, press_time_ms)` | status (below) | An instructor pressed **start**. |
| `instructor_stop(instructor_id, press_time_ms)` | status | An instructor pressed **stop**. |
| `session_status()` | status | Poll the session (safe at any time). |
| `end_session()` | status | End the session from GIFT (cancel, or finish early). |
| `get_assessment(timestamp, metric_name)` | unchanged | Results, after `mt_initialize` returned `"ready"`. |

- `instructor_id`: any non-empty string that identifies the instructor (user name, tablet id).
- `press_time_ms`: GIFT's time of the press in epoch milliseconds, **as a string** (XML-RPC
  integers are 32-bit). It is stored for the record only. Pass `""` if unknown.

## One session, step by step

**Recorded videos** are processed as soon as `mt_initialize` is called, with no presses
needed.

**Live streams** (vmeta `location` is a stream URL, see [STREAMING.md](STREAMING.md)):

1. **GIFT calls `mt_initialize`** with the session's vmetas. The EAE arms: it listens to
   every stream and loads its models, but analyzes nothing. Waiting costs almost no
   compute, so it can last minutes or hours.
2. **The first `instructor_start`** begins the analysis on every stream of the session. The
   video starts `stream_preroll_sec` (10 s) before the press, so an entry right at the
   press is not missed.
3. **Other instructors** may press start too. They join the same drill, which still
   counts as one session.
4. **The analysis ends when every instructor who pressed start has pressed stop.** It
   covers the video that had reached the EAE when the last stop arrived.
5. The EAE computes the results and **`mt_initialize` returns `"ready"`**.

`mt_initialize` can block for a long time with streams (the whole drill, plus any wait
for the start). Call it from a worker thread with no reply timeout.

```
mt_initialize ──► waiting ──start──► running ──last stop──► finishing ──► "ready"
                     │                                                      ▲
                     └── end_session / no start in time ──► "cancelled"     │
                                    end_session while running ──────────────┘
```

## Press rules

Every press is answered and recorded, including presses that change nothing, and the
Analysis Viewer shows them all. The `effect` field says what a press did:

| `effect` | Meaning | Counted |
|---|---|---|
| `started` | first start: the analysis began | yes |
| `joined` | another instructor started observing the same drill | yes |
| `stopped` | this instructor stopped; others are still observing | yes |
| `ended` | the last observing instructor stopped: the analysis ends | yes |
| `already_started` / `already_stopped` | repeated press | no |
| `not_started` | stop from someone who never pressed start | no |
| `after_end` | press after the analysis ended | no |
| `missing_instructor_id`, `no_session_waiting`, `unknown_action` | refused (`accepted: false` for the first two) | no |

- A press is placed on the video **when the EAE receives it**. It marks the video that had
  arrived by then, so the tablet, GIFT and the EAE need no shared clock. Forward presses
  right away: a press held back in GIFT lands later in the video.
- An instructor who stopped can press start again to rejoin while others still observe.

## The drill end

The drill end is where the metrics are computed. It is not where processing stops:
the analysis runs until the last stop, so the end can be moved later in the viewer.

- **"Room clear" heard:** the first call ends the drill. Later calls are offered as
  alternative ends in the Analysis Viewer.
- **No call heard:** the drill ends at the **reference instructor's** stop press and is
  marked uncertain. By default the reference is the instructor who pressed start first.
  The Analysis Viewer can pick another instructor or move the end anywhere.

## Status

Every control call returns the session status, a struct with no nil values:

| Field | Meaning |
|---|---|
| `state` | `idle`, `waiting` (armed, before the first start), `running`, `finishing` (computing results), `done`, `cancelled` |
| `session_id` | id of the current session |
| `active_instructors` | who pressed start and has not stopped yet |
| `started_by` | everyone who pressed start, in order |
| `presses` | number of presses recorded |
| `end_reason` | why the analysis ended (table below) |
| `waiting_sec` / `running_sec` | time armed / time since the first start |
| `streams` | per stream: `title`, `receiving`, `recording`, `recorded_mb`, `seconds_since_data` |
| `progress` | `title`, `processed_sec`, `behind_live_sec` of the analysis |
| `accepted`, `effect` | (press and `end_session` replies only) the result of this call |

## When nobody presses the buttons

| `end_reason` | When | Result |
|---|---|---|
| `instructor_stop` | the last instructor pressed stop | results |
| `ended_by_gift` | `end_session()` while running | results |
| `ended_by_gift` | `end_session()` before any start | `"cancelled"`, no results |
| `no_start_within_stream_max_wait_sec` | no start within `stream_max_wait_sec` (4 h) | `"cancelled"` |
| `max_after_drill_end` | nobody stopped within `stream_max_after_drill_end_sec` (120 s) of "room clear" | results |
| `max_after_entry` | no "room clear" and no stop within `stream_max_after_entry_sec` (600 s) of the first entry | results |
| `max_duration` | `stream_max_duration_sec` (1 h) of stream analyzed | results |
| `stream_ended` | the stream stopped arriving | results |

These limits are room-config keys; see [STREAMING.md](STREAMING.md#config-keys-room-json-all-optional).

## One session at a time

`mt_initialize` while another is running returns `"busy"`. Start the next session after
the previous `mt_initialize` returned.

## Example (Python)

```python
import threading, time, xmlrpc.client

def eae():
    return xmlrpc.client.ServerProxy("http://localhost:8000")

def now_ms():
    return str(int(time.time() * 1000))

result = {}
worker = threading.Thread(target=lambda: result.update(
    status=eae().mt_initialize([], ["course/stream-room1.vmeta.xml"], "output/session42")))
worker.start()

eae().instructor_start("alice", now_ms())   # {'state': 'running', 'effect': 'started', ...}
eae().instructor_start("bob", now_ms())     # effect 'joined'
eae().instructor_stop("alice", now_ms())    # effect 'stopped' (bob still observing)
eae().instructor_stop("bob", now_ms())      # effect 'ended'
worker.join()                               # result['status'] == 'ready'
```

## Testing without GIFT

```bash
# terminal 1: the engine, waiting for presses on port 8765
python run_engine_local.py input/stream-run1.vmeta.xml -o output/run1_live --control-port 8765

# terminal 2: press the buttons
python tools/stream_sim/instructor.py start alice --port 8765
python tools/stream_sim/instructor.py status --port 8765
python tools/stream_sim/instructor.py stop alice --port 8765
```

`tools/stream_sim/instructor.py` works the same against `run_engine.py` (port 8000 by
default). `run_scenario.py --press "12:start:alice,40:stop:alice"` scripts the presses
along with a streamed video; see [STREAMING.md](STREAMING.md#testing-tools-toolsstream_sim).
