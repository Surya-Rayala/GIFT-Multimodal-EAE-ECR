"""Press an instructor's start/stop button without a tablet.

Sends the calls GIFT makes for the instructor tablet (see GIFT_API.md) to a
running EAE: ``run_engine.py`` (port 8000 by default) or
``run_engine_local.py --control-port PORT``.

Examples::

    python tools/stream_sim/instructor.py start alice
    python tools/stream_sim/instructor.py stop alice --port 8765
    python tools/stream_sim/instructor.py status
    python tools/stream_sim/instructor.py end
"""

from __future__ import annotations

import argparse
import json
import time
import xmlrpc.client


def connect(port: int, host: str = "localhost") -> xmlrpc.client.ServerProxy:
    return xmlrpc.client.ServerProxy(f"http://{host}:{port}", allow_none=False)


def press(proxy: xmlrpc.client.ServerProxy, action: str, instructor_id: str = "") -> dict:
    """One call; GIFT's press time travels as a string (XML-RPC ints are 32-bit)."""
    now_ms = str(int(time.time() * 1000))
    if action == "start":
        return proxy.instructor_start(instructor_id, now_ms)
    if action == "stop":
        return proxy.instructor_stop(instructor_id, now_ms)
    if action == "end":
        return proxy.end_session()
    if action == "status":
        return proxy.session_status()
    raise ValueError(f"unknown action {action!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["start", "stop", "status", "end"])
    ap.add_argument("instructor_id", nargs="?", default="",
                    help="who pressed (required for start and stop)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="localhost")
    args = ap.parse_args()
    if args.action in ("start", "stop") and not args.instructor_id:
        ap.error("start and stop need an instructor id")
    print(json.dumps(press(connect(args.port, args.host), args.action, args.instructor_id), indent=2))


if __name__ == "__main__":
    main()
