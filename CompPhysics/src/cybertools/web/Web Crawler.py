"""Collect searchable text from public HTML pages on a single site."""
import argparse
from collections import deque
from html.parser import HTMLParser
import json
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from urllib.robotparser import RobotFileParser

AGENT = "CompPhysicsCrawler"
BYTE_LIMIT = 2_000_000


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
        self.base = None

    def handle_starttag(self, tag, attrs):
        if self.hidden:
            return
        href = dict(attrs).get("href")
        if tag in {"script", "style", "noscript", "template"}:
            self.hidden = tag
        elif tag == "title":
            self.in_title = True
        elif tag == "base" and self.base is None:
            self.base = href
        elif tag == "a" and href:
            self.links.append(href)

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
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


def crawl(seed, limit, keywords):
    site = origin(seed)
    opener = build_opener(ManualRedirect())

    def fetch(url):
        return opener.open(Request(url, headers={"User-Agent": AGENT}), timeout=10)

    rules = RobotFileParser()
    try:
        with fetch(urljoin(seed, "/robots.txt")) as response:
            rules.parse(read_text(response).splitlines())
    except HTTPError as error:
        with error:
            if error.code not in {404, 410}:
                raise
        rules.parse([])
    delay = max(1, rules.crawl_delay(AGENT) or 0)
    rate = rules.request_rate(AGENT)
    if rate and rate.requests:
        delay = max(delay, rate.seconds / rate.requests)

    queue = deque([seed])
    seen = {seed}
    attempts = 0
    while queue and attempts < limit:
        url = queue.popleft()
        if not rules.can_fetch(AGENT, url):
            continue
        attempts += 1
        time.sleep(delay)
        try:
            with fetch(url) as response:
                if response.headers.get_content_type() != "text/html":
                    continue
                page = Page()
                page.feed(read_text(response))
                page.close()
            title = " ".join(" ".join(page.title).split())
            body = " ".join(" ".join(page.words).split())
            searchable = (title + " " + body).casefold()
            if not keywords or any(word.casefold() in searchable for word in keywords):
                yield {"url": url, "title": title, "text": body}
            links = page.links
            base = urljoin(url, page.base or "")
        except HTTPError as error:
            with error:
                if error.code in {301, 302, 303, 307, 308} and error.headers.get("Location"):
                    links = [error.headers["Location"]]
                    base = url
                else:
                    print(f"{url}: {error}", file=sys.stderr)
                    if error.code in {429, 503}:
                        break
                    continue
        except (OSError, ValueError, LookupError) as error:
            print(f"{url}: {error}", file=sys.stderr)
            continue
        for link in links:
            try:
                target = urldefrag(urljoin(base, link)).url
                if origin(target) != site or target in seen or not rules.can_fetch(AGENT, target):
                    continue
            except ValueError:
                continue
            seen.add(target)
            queue.append(target)
            if len(queue) >= limit - attempts:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="starting page")
    parser.add_argument("--limit", type=int, default=20, help="maximum page requests (default 20)")
    parser.add_argument("--keyword", action="append", default=[], help="save matches for any supplied keyword")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    try:
        for record in crawl(urldefrag(args.url).url, args.limit, args.keyword):
            print(json.dumps(record, ensure_ascii=False), flush=True)
    except (URLError, OSError, ValueError, LookupError) as error:
        parser.exit(1, f"Crawl failed: {error}\n")


if __name__ == "__main__":
    main()
