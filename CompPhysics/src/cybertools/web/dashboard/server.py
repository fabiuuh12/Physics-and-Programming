"""Loopback HTTP interface for the interactive crawler."""
import importlib.util
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urldefrag
import webbrowser

from .entities import extract

ASSETS = Path(__file__).parent
SCOUT_PATH = Path(__file__).resolve().parents[3] / "trading" / "market_scout.py"
TICKER = re.compile(r"[A-Z0-9.^=-]{1,12}")
_scout = None


def market_scout():
    global _scout
    if _scout is None:
        spec = importlib.util.spec_from_file_location("compphysics_market_scout", SCOUT_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _scout = module
    return _scout


def market(symbols):
    cleaned = list(dict.fromkeys(s.strip().upper().lstrip("$") for s in symbols if s.strip()))
    if not 1 <= len(cleaned) <= 8 or not all(TICKER.fullmatch(s) for s in cleaned):
        raise ValueError("Enter one to eight ticker symbols.")
    scout = market_scout()
    return [scout.snapshot(symbol) for symbol in cleaned]


def with_entities(emit):
    """Pass crawler events through, adding an "entity" event for everything found on each page."""
    def forward(event):
        if event["kind"] == "page":
            links = event.pop("links", [])
            emit(event)
            for entity in extract({**event, "links": links}):
                emit({"kind": "entity", "source": event["url"], **entity})
        else:
            emit(event)
    return forward
SAMPLE = {
    "": ("Aeronautics lab", "Explore research and careers at this sample lab. Investors can follow $ARLB.",
         ["research", "careers", "investors"],
         '<a href="https://x.com/aerolab_sample">X</a> <a href="https://github.com/aerolab-sample">GitHub</a>'),
    "research": ("Research programs", "Browse our flight sciences work. Data portal mirror at 203.0.113.42.",
                 ["propulsion", "structures"], '<a href="https://data.example.org/">Open data portal</a>'),
    "careers": ("Open positions", "Explore engineering openings. Questions: jobs@aerolab.example",
                ["engineer"], '<a href="mailto:recruiting@aerolab.example">Email recruiting</a>'),
    "investors": ("Investor relations", "Aerolab Holdings (NASDAQ: ARLB) partners with Boeing (NYSE: BA).",
                  [], '<a href="/sample/annual-report-2026.pdf">Annual report 2026</a> '
                      '<a href="tel:+1-555-010-2026">Investor line</a> <a href="https://www.sec.gov/">SEC filings</a>'),
    "propulsion": ("Electric propulsion", "Our electric propulsion project measures thrust in a vacuum chamber.", [],
                   '<a href="https://www.linkedin.com/company/aerolab-sample">LinkedIn</a>'),
    "structures": ("Flight structures", "The team tests lightweight airframes. Contact structures@aerolab.example", [], ""),
    "engineer": ("Propulsion test engineer", "The propulsion test engineer designs experiments for electric thrusters.", [],
                 '<a href="https://www.youtube.com/@aerolab_sample">Lab videos</a>'),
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
                      "/graph.js": ("graph.js", "text/javascript"), "/spider.js": ("spider.js", "text/javascript"),
                      "/reader.js": ("reader.js", "text/javascript"), "/style.css": ("style.css", "text/css")}
            if self.path == "/inter.ttf":
                self.send_data("font/ttf", (Path(__file__).resolve().parents[4] / "resources/fonts/Inter-Regular.ttf").read_bytes())
            elif self.path in assets:
                name, mime = assets[self.path]
                self.send_data(mime, (ASSETS / name).read_bytes())
            elif self.path == "/config":
                self.send_data("application/json", json.dumps(dict(seed=seed or address + "/sample/",
                    keywords=keywords or ([] if seed else ["propulsion"]), limit=min(limit, 100))).encode())
            elif self.path.startswith("/sample/") and self.path[8:] in SAMPLE:
                title, body, links, extra = SAMPLE[self.path[8:]]
                anchors = " ".join(f'<a href="/sample/{k}">{SAMPLE[k][0]}</a>' for k in links) + " " + extra
                self.send_data("text/html", f"<title>{title}</title><p>{body}</p>{anchors}".encode())
            else:
                self.send_error(404)

        def do_POST(self):
            if self.path not in {"/crawl", "/profile", "/market"} or self.headers.get("Origin") != address or self.headers.get("Host") != address[7:]:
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
                if self.path == "/market":
                    result = market(data["symbols"])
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
                for _ in crawl(url, maximum, words, with_entities(emit)):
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
