"""Loopback HTTP interface for the interactive crawler."""
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urldefrag
import webbrowser

ASSETS = Path(__file__).parent
SAMPLE = {
    "": ("Aeronautics lab", "Explore research and careers at this sample lab.", ["research", "careers"]),
    "research": ("Research programs", "Browse our flight sciences work.", ["propulsion", "structures"]),
    "careers": ("Open positions", "Explore engineering openings.", ["engineer"]),
    "propulsion": ("Electric propulsion", "Our electric propulsion project measures thrust in a vacuum chamber.", []),
    "structures": ("Flight structures", "The team tests lightweight airframes.", []),
    "engineer": ("Propulsion test engineer", "The propulsion test engineer designs experiments for electric thrusters.", []),
}


def instagram_profile(crawl, raw_handle):
    handle = raw_handle.strip().removeprefix("@").lower()
    if not re.fullmatch(r"[a-z0-9._]{1,30}", handle, re.ASCII):
        raise ValueError("Enter an Instagram username of 1–30 letters, digits, periods or underscores.")
    url = f"https://www.instagram.com/{handle}/"
    result = {"url": url, "handle": handle, "status": "Instagram did not provide public profile details."}

    def observe(event):
        if event["kind"] == "status" and event["status"] != "Fetching":
            result["status"] = f'Profile unavailable to Orbit ({event["status"]}).'
        if event["kind"] == "page":
            meta = event["metadata"]
            title = meta.get("og:title") or event["title"]
            mentions_handle = re.search(rf"@{re.escape(handle)}(?![a-z0-9._])", title, re.I)
            if mentions_handle or meta.get("og:url", "").lower().rstrip("/") == url.rstrip("/"):
                result.update(status="Public profile metadata", title=title,
                              description=meta.get("og:description") or meta.get("description", ""))

    try:
        for _ in crawl(url, 1, [], observe):
            pass
    except (OSError, ValueError, LookupError) as error:
        result["status"] = f"Profile lookup unavailable. {error}"
    return result


def serve(crawl, seed, limit, keywords):
    active = Lock()

    class Handler(BaseHTTPRequestHandler):
        def send_data(self, mime, data):
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            assets = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript"),
                      "/style.css": ("style.css", "text/css")}
            if self.path in assets:
                name, mime = assets[self.path]
                self.send_data(mime, (ASSETS / name).read_bytes())
            elif self.path == "/config":
                self.send_data("application/json", json.dumps(dict(seed=seed or address + "/sample/",
                    keywords=keywords or ([] if seed else ["propulsion"]), limit=min(limit, 100))).encode())
            elif self.path.startswith("/sample/") and self.path[8:] in SAMPLE:
                title, body, links = SAMPLE[self.path[8:]]
                anchors = " ".join(f'<a href="/sample/{k}">{SAMPLE[k][0]}</a>' for k in links)
                self.send_data("text/html", f"<title>{title}</title><p>{body}</p>{anchors}".encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in {"/crawl", "/profile"} or self.headers.get("Origin") != address or self.headers.get("Host") != address[7:]:
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError()
                data = json.loads(self.rfile.read(length))
                if self.path == "/profile":
                    result = instagram_profile(crawl, data["username"])
                    self.send_data("application/json", json.dumps(result).encode())
                    return
                url = urldefrag(data["url"].strip()).url
                maximum = int(data["limit"])
                words = [w.strip() for w in data["keywords"].split(",") if w.strip()]
                if not 1 <= maximum <= 100:
                    raise ValueError()
            except (ValueError, AttributeError, KeyError, TypeError):
                self.send_error(400)
                return
            if not active.acquire(blocking=False):
                self.send_error(409, "A crawl is running")
                return
            def emit(event):
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for _ in crawl(url, maximum, words, emit):
                    pass
                emit({"kind": "done"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                emit({"kind": "error", "message": str(error)})
            finally:
                active.release()

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        address = f"http://127.0.0.1:{server.server_port}"
        print(f"Crawl dashboard at {address}", flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
