"""Stream the existing research crawler's public events to the local WebSocket adapter."""
import json
from pathlib import Path
import runpy
import sys


def main():
    options = json.load(sys.stdin)
    crawler = runpy.run_path(str(Path(__file__).resolve().parents[1] / "Web Crawler.py"))

    def emit(event):
        print(json.dumps(event), flush=True)

    try:
        for _ in crawler["crawl"](options["url"], options["limit"], [options["term"]], emit):
            pass
        emit({"kind": "done"})
    except (OSError, ValueError, LookupError) as error:
        emit({"kind": "error", "message": str(error)})


if __name__ == "__main__":
    main()
