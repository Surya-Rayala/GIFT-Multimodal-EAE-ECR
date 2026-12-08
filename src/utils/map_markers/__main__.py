"""Map Markers launcher.

    conda activate gift-meae
    python -m src.utils.map_markers

Places the room's floor markers on the clean map from tape measurements. You
draw the walls (they snap to the map's lines) and type the real length of a
few; for each marker you click near it and type its distance to two walls. It
saves ``<name>_markers.png`` (the map with the markers numbered: the map to
pick points on in the Config Builder), ``<name>_markers.txt`` and
``<name>_markers.json`` (reopen and edit).

Same architecture as the Config Builder and Analysis Viewer (Tauri + Vue +
FastAPI sidecar). Node.js is auto-provisioned on first launch via
``node_runtime``.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from ..node_runtime import ensure_workspace_packages, prepare_runtime

HERE = Path(__file__).resolve().parent
FRONTEND_DIR = HERE / "frontend"
LABEL = "map-markers"


def fail(msg: str, code: int = 1) -> "None":
    sys.stderr.write(f"[{LABEL}] {msg}\n")
    sys.exit(code)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m src.utils.map_markers",
        description=(
            "Launch Map Markers (Tauri + Vue + FastAPI sidecar): place the floor "
            "markers on a room map from tape measurements. Saves <name>_markers.png "
            "(pick points on it in the Config Builder), <name>_markers.txt and "
            "<name>_markers.json."
        ),
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build a distributable bundle instead of launching dev mode.",
    )
    parser.add_argument(
        "--project-dir",
        help="Optional save folder to start with (can be changed in the app).",
    )
    args = parser.parse_args()

    if not FRONTEND_DIR.is_dir():
        fail(f"Frontend directory missing: {FRONTEND_DIR}")

    runtime = prepare_runtime(LABEL)
    env = dict(runtime["env"])
    npm = str(runtime["npm"])
    ensure_workspace_packages(LABEL, env, npm)

    if args.project_dir:
        abs_dir = str(Path(args.project_dir).expanduser().resolve())
        env["VITE_INITIAL_PROJECT_DIR"] = abs_dir
        print(f"[{LABEL}] save folder: {abs_dir}")

    cmd = [npm, "run", "tauri:build" if args.build else "tauri:dev"]
    try:
        subprocess.run(cmd, cwd=FRONTEND_DIR, env=env, check=True)
    except KeyboardInterrupt:
        pass
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)


if __name__ == "__main__":
    main()
