"""Collect searchable text from public HTML pages on a single site."""
import argparse
from collections import deque
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, HTTPSHandler, Request
from urllib.robotparser import RobotFileParser

AGENT = "CompPhysicsCrawler"
BYTE_LIMIT = 5_000_000


class ManualRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.words = []
        self.title = []
        self.hidden = None
        self.in_title = False
        self.svg_depth = 0
        self.base = None
        self.metadata = {}

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            return
        attributes = dict(attrs)
        href = attributes.get("href")
        if tag == "meta":
            key = attributes.get("property") or attributes.get("name")
            if key in {"og:title", "og:description", "description", "og:url"}:
                self.metadata[key] = attributes.get("content") or ""
        if tag in {"script", "style", "noscript", "template"}:
            self.hidden = tag
        elif tag == "svg":
            self.svg_depth += 1
        elif tag == "title" and not self.svg_depth:
            self.in_title = True
        elif tag == "base" and self.base is None:
            self.base = href
        elif tag == "a" and href:
            self.links.append(href)

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag == "svg" and self.svg_depth:
            self.svg_depth -= 1
        if tag == "title":
            self.in_title = False

    def handle_data(self, data):
        if not self.hidden:
            (self.title if self.in_title else self.words).append(data)


def origin(url):
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None:
        raise ValueError("expected an HTTP(S) URL without credentials")
    return parts.scheme, parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)


def read_text(response):
    data = response.read(BYTE_LIMIT + 1)
    if len(data) > BYTE_LIMIT:
        raise ValueError("response exceeds size limit")
    return data.decode(response.headers.get_content_charset() or "utf-8", errors="replace")


def crawl(seed, limit, keywords, emit=None):
    def report(kind, **data):
        if emit:
            emit({"kind": kind, **data})

    site = origin(seed)
    context = ssl.create_default_context()
    # Framework Python on macOS can ship without a configured CA bundle.
    paths = ssl.get_default_verify_paths()
    if (sys.platform == "darwin" and not paths.cafile and not paths.capath
            and "SSL_CERT_FILE" not in os.environ and "SSL_CERT_DIR" not in os.environ
            and Path("/etc/ssl/cert.pem").is_file()):
        # certifi's bundle when available: macOS's /etc/ssl/cert.pem can lack newer roots.
        try:
            import certifi
            context.load_verify_locations(cafile=certifi.where())
        except ImportError:
            context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    opener = build_opener(ManualRedirect(), HTTPSHandler(context=context))

    def fetch(url):
        return opener.open(Request(url, headers={"User-Agent": AGENT}), timeout=10)

    rules = RobotFileParser()
    try:
        with fetch(urljoin(seed, "/robots.txt")) as response:
            rules.parse(read_text(response).splitlines())
    except HTTPError as error:
        with error:
            if error.code not in {404, 410}:
                raise OSError(f"The site returned HTTP {error.code} for robots.txt. Crawl stopped before fetching pages.") from error
        rules.parse([])
    delay = max(1, rules.crawl_delay(AGENT) or 0)
    rate = rules.request_rate(AGENT)
    if rate and rate.requests:
        delay = max(delay, rate.seconds / rate.requests)

    report("found", url=seed, parent=None)
    queue = deque([seed])
    seen = {seed}
    attempts = 0
    while queue and attempts < limit:
        url = queue.popleft()
        if not rules.can_fetch(AGENT, url):
            report("status", url=url, status="Excluded by robots.txt")
            continue
        attempts += 1
        report("status", url=url, status="Fetching")
        time.sleep(delay)
        try:
            started = time.monotonic()
            with fetch(url) as response:
                if response.headers.get_content_type() != "text/html":
                    report("status", url=url, status="Skipped non-HTML page")
                    continue
                html = read_text(response)
                elapsed = round((time.monotonic() - started) * 1000)
                page = Page()
                page.feed(html)
                page.close()
            title = " ".join(" ".join(page.title).split())
            body = " ".join(" ".join(page.words).split())
            searchable = (title + " " + body).casefold()
            matches = [word for word in keywords if word.casefold() in searchable]
            links = page.links
            base = urljoin(url, page.base or "")
            if emit:
                absolute = []
                for link in links:
                    try:
                        absolute.append(urldefrag(urljoin(base, link.strip())).url)
                    except ValueError:
                        continue
                report("page", url=url, title=title, text=body, matches=matches, metadata=page.metadata,
                       links=list(dict.fromkeys(absolute))[:500], ms=elapsed, bytes=len(html))
            if not keywords or matches:
                yield {"url": url, "title": title, "text": body}
        except HTTPError as error:
            with error:
                if error.code in {301, 302, 303, 307, 308} and error.headers.get("Location"):
                    report("status", url=url, status="Redirected")
                    links = [error.headers["Location"]]
                    base = url
                else:
                    report("status", url=url, status=str(error))
                    print(f"{url}: {error}", file=sys.stderr)
                    if error.code in {429, 503}:
                        break
                    continue
        except (OSError, ValueError, LookupError) as error:
            report("status", url=url, status=str(error))
            print(f"{url}: {error}", file=sys.stderr)
            continue
        if attempts >= limit:
            break
        for link in links:
            try:
                target = urldefrag(urljoin(base, link)).url
                if origin(target) != site or target in seen or not rules.can_fetch(AGENT, target):
                    continue
            except ValueError:
                continue
            seen.add(target)
            queue.append(target)
            report("found", url=target, parent=url)
            if len(queue) >= limit - attempts:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    views = parser.add_mutually_exclusive_group()
    views.add_argument("--argus", action="store_true", help="open the procedural spider playground and document reader")
    views.add_argument("--dashboard", action="store_true", help="open the local crawl dashboard")
    parser.add_argument("url", nargs="?", help="starting page")
    parser.add_argument("--limit", type=int, default=20, help="maximum page requests (default 20)")
    parser.add_argument("--keyword", action="append", default=[], help="save matches for any supplied keyword")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.argus:
        app = Path(__file__).resolve().parent / "argus"
        if not (app / "node_modules" / ".bin" / "vite").exists():
            parser.error(f'install the playground dependencies with npm ci --prefix "{app}"')
        os.execlp("npm", "npm", "--prefix", str(app), "run", "dev", "--", "--open")
    if args.dashboard:
        sys.dont_write_bytecode = True
        from dashboard.server import serve
        serve(crawl, args.url, args.limit, args.keyword)
        return
    if not args.url:
        parser.error("provide a starting URL or use --dashboard")
    try:
        for record in crawl(urldefrag(args.url).url, args.limit, args.keyword):
            print(json.dumps(record, ensure_ascii=False), flush=True)
    except (URLError, OSError, ValueError, LookupError) as error:
        parser.exit(1, f"Crawl failed: {error}\n")


if __name__ == "__main__":
    main()
