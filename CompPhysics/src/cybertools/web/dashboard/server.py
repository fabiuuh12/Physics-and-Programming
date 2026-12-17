"""Loopback HTTP interface for the interactive crawler."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import ipaddress
import json
import re
import socket
import ssl
from urllib.request import Request, urlopen
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urldefrag
import webbrowser

from . import footprint, security
from .entities import extract

ASSETS = Path(__file__).parent
# Browsers send any *.localhost name to this machine, so the console gets a readable, stable address.
NAME, PORT = "orbit.localhost", 7777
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


HOSTNAME = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)*[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I)
GEO_URL = "https://ipwho.is/{ip}?fields=success,ip,city,region,country,country_code,latitude,longitude,connection"
_geo_cache = {}


def locate_ip(ip):
    """Approximate location of a public IP from ipwho.is (cached). Returns None when unknown."""
    if ip in _geo_cache:
        return _geo_cache[ip]
    context = ssl.create_default_context()
    if not ssl.get_default_verify_paths().cafile and Path("/etc/ssl/cert.pem").is_file():
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    try:
        with urlopen(Request(GEO_URL.format(ip=ip), headers={"User-Agent": "CompPhysicsOrbit"}), timeout=8, context=context) as response:
            data = json.loads(response.read(100_000))
    except (OSError, ValueError):
        return None
    result = None
    if data.get("success"):
        connection = data.get("connection") or {}
        result = {"lat": data["latitude"], "lon": data["longitude"], "city": data.get("city"), "region": data.get("region"),
                  "country": data.get("country"), "country_code": data.get("country_code"),
                  "org": connection.get("org") or connection.get("isp"), "asn": connection.get("asn")}
    _geo_cache[ip] = result
    return result


def locate_host(host):
    record = {"host": host}
    try:
        infos = socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        record["error"] = "does not resolve"
        return record
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    ip = next((a for a in addresses if ":" not in a), addresses[0])
    record["ip"] = ip
    if not ipaddress.ip_address(ip).is_global:
        record["error"] = "private or local address"
        return record
    geo = locate_ip(ip)
    if geo:
        record.update(geo)
    else:
        record["error"] = "location unavailable"
    return record


def geolocate(hosts):
    """Resolve hosts with the local resolver and place their servers on the map (at most 40)."""
    cleaned = list(dict.fromkeys(h.strip().lower().rstrip(".") for h in hosts if isinstance(h, str) and h.strip()))
    if not 1 <= len(cleaned) <= 40 or not all(HOSTNAME.fullmatch(h) for h in cleaned):
        raise ValueError("Send one to forty host names.")
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(locate_host, cleaned))


def ticker(symbols):
    cleaned = list(dict.fromkeys(s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()))
    if not 1 <= len(cleaned) <= 40 or not all(TICKER.fullmatch(s) for s in cleaned):
        raise ValueError("Send one to forty ticker symbols.")
    return market_scout().tape(cleaned)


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
                      "/globe.js": ("globe.js", "text/javascript"), "/mission.js": ("mission.js", "text/javascript"),
                      "/graph.js": ("graph.js", "text/javascript"), "/spider.js": ("spider.js", "text/javascript"),
                      "/reader.js": ("reader.js", "text/javascript"), "/style.css": ("style.css", "text/css"),
                      "/security.js": ("security.js", "text/javascript"), "/board.js": ("board.js", "text/javascript"),
                      "/fx.js": ("fx.js", "text/javascript"),
                      "/packets.js": ("packets.js", "text/javascript"), "/favicon.svg": ("favicon.svg", "image/svg+xml"), "/footprint.js": ("footprint.js", "text/javascript"),
                      "/motion.js": ("motion.js", "text/javascript"),
                      "/favicon.ico": ("favicon.svg", "image/svg+xml")}
            if self.path == "/earth.jpg":
                self.send_data("image/jpeg", (Path(__file__).resolve().parents[4] / "resources/textures/earth_land_ocean_ice_2048.jpg").read_bytes())
            elif self.path == "/inter.ttf":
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

        def send_json(self, status, payload):
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def footprint(self, data):
            """Stream one JSON line per site; refuses unless the username is confirmed as the caller's own."""
            try:
                if data.get("own") is not True:
                    raise PermissionError("Confirm that this is your own username or a brand you manage.")
                username = footprint.validate(data.get("username"))
                only = data.get("sites")
                if only is not None and (not isinstance(only, list) or len(only) > 20):
                    raise ValueError("Send at most twenty site names.")
                depth = data.get("depth", "deep")
                footprint.load_sites("quick" if data.get("lookalikes") else depth)
            except (ValueError, PermissionError, LookupError) as error:
                self.send_json(400 if not isinstance(error, LookupError) else 502, {"error": str(error)})
                return
            if not footprint.scan_lock.acquire(blocking=False):
                self.send_json(409, {"error": "Another footprint scan is running."})
                return
            def emit(event):
                self.wfile.write(json.dumps(event).encode() + b"\n")
                self.wfile.flush()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                counts = (footprint.scan_lookalikes(username, emit) if data.get("lookalikes")
                          else footprint.scan(username, emit, only, depth))
                emit({"kind": "done", **counts})
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                footprint.scan_lock.release()

        def do_POST(self):
            host = self.headers.get("Host")
            if (self.path not in {"/crawl", "/footprint", "/market", "/geo", "/ticker", "/security", "/sentiment"}
                    or host not in hosts or self.headers.get("Origin") != "http://" + host):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 8192:
                    raise ValueError()
                data = json.loads(self.rfile.read(length))
                if self.path == "/footprint":
                    self.footprint(data)
                    return
                if self.path == "/security":
                    try:
                        self.send_json(200, security.run(data))
                    except (ValueError, KeyError, TypeError, PermissionError) as error:
                        self.send_json(400, {"error": str(error) if not isinstance(error, KeyError) else "Missing field " + str(error)})
                    except (LookupError, OSError) as error:
                        self.send_json(502, {"error": str(error)})
                    return
                if self.path == "/sentiment":
                    try:
                        self.send_json(200, market_scout().fear_greed())
                    except (OSError, ValueError, KeyError) as error:
                        self.send_json(502, {"error": f"Fear & Greed index unavailable ({error})."})
                    return
                if self.path == "/ticker":
                    self.send_data("application/json", json.dumps(ticker(data["symbols"])).encode())
                    return
                if self.path == "/geo":
                    self.send_data("application/json", json.dumps(geolocate(data["hosts"])).encode())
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

    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:  # the usual port is taken: use any free one
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    with server:
        port = server.server_port
        address = f"http://127.0.0.1:{port}"   # used by the crawler for the built-in sample
        friendly = f"http://{NAME}:{port}"
        hosts = {f"{NAME}:{port}", f"localhost:{port}", f"127.0.0.1:{port}"}
        print(f"Crawl dashboard at {friendly}  (or {address})", flush=True)
        webbrowser.open(friendly)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
