import argparse
import logging
import threading

from run_engine import ThreadedXMLRPCServer
from src.processing_engine import ProcessingEngine

# The calls an instructor tablet makes through GIFT (see GIFT_API.md).
CONTROL_CALLS = ("instructor_start", "instructor_stop", "session_status", "end_session")


def getargs():
    parser = argparse.ArgumentParser(
        description="GIFT Multimodal External Assessment Engine - Developed by Vanderbilt University")
    parser.add_argument('vmeta', type=str,
                        help="Path to the vmeta file")
    parser.add_argument('-f', '--force_transcode', action='store_true',
                        help="force re-encoding of videos before processing. Can help to resolve issues of video format or corruption.")
    parser.add_argument('-v', "--verbose", action="store_true",
                        help="Displayed detailing logging messages.")
    parser.add_argument('-o', '--output_path', type=str, default="output/",
                        help="Path to store the output (Default: output/)")
    parser.add_argument('--control-port', type=int, default=None,
                        help="Live streams: wait for instructor start/stop presses sent to this port "
                             "(tools/stream_sim/instructor.py) instead of starting right away.")

    return parser.parse_args()


def main():
    args = getargs()
    log_level = logging.DEBUG if args.verbose else logging.ERROR
    logging.basicConfig(format='[%(levelname)s] %(asctime)s : %(message)s', level=log_level)

    print("Loading models...", flush=True)
    engine = ProcessingEngine(args.force_transcode)
    if args.control_port:
        server = ThreadedXMLRPCServer(("localhost", args.control_port), logRequests=False)
        for name in CONTROL_CALLS:
            server.register_function(getattr(engine, name), name)
        threading.Thread(target=server.serve_forever, name="control", daemon=True).start()
        print(f"Instructor control on port {args.control_port}", flush=True)
    else:
        # No tablet: a live stream starts as soon as it is ready.
        engine.start_streams_now = True
    # engine.mt_initialize expects a list of vmeta paths.
    status = engine.mt_initialize(None, [args.vmeta], args.output_path)

    print(f"\nResult: {status}")
    for metric in engine.metrics:
        print(f"  {metric['metric_name']:<22} {metric['score']}")

if __name__ == "__main__":
    main()
