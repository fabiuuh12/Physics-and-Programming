"""Scout stocks: intraday quotes, news headlines and mentions on crawled sites, as JSON Lines.

Each record is a snapshot for one symbol that a trading bot (or a person) can read later.
Quotes and headlines come from Yahoo Finance's public chart and RSS feeds; site mentions
come from the repository's Web Crawler, so robots.txt and its request delays still apply.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import re
import ssl
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote as urlquote
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

AGENT = "Mozilla/5.0 (compatible; CompPhysicsMarketScout)"
CRAWLER_PATH = Path(__file__).resolve().parents[1] / "cybertools" / "web" / "Web Crawler.py"
CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval={interval}&range={span}"
SPARK_URL = "https://query1.finance.yahoo.com/v7/finance/spark?symbols={symbols}&range=1d&interval=15m"
FEAR_GREED_URL = "https://api.alternative.me/fng/?limit=30"
NEWS_URL = "https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
REQUEST_GAP = 1.0  # seconds between requests to the same feed host
BYTE_LIMIT = 2_000_000
SYMBOL = re.compile(r"^[A-Z0-9.^=-]{1,12}$")

POSITIVE = {
    "beat", "beats", "surge", "surges", "soar", "soars", "rally", "rallies", "jump", "jumps", "gain",
    "gains", "upgrade", "upgraded", "outperform", "record", "growth", "profit", "bullish", "buy",
    "strong", "raises", "raised", "approval", "approved", "partnership", "expands", "rebound", "tops",
}
NEGATIVE = {
    "miss", "misses", "plunge", "plunges", "drop", "drops", "fall", "falls", "slump", "sink", "sinks",
    "downgrade", "downgraded", "underperform", "loss", "losses", "bearish", "sell", "weak", "cuts",
    "cut", "lawsuit", "probe", "investigation", "recall", "layoffs", "fraud", "warning", "bankruptcy",
}


def _context():
    context = ssl.create_default_context()
    # Framework Python on macOS can ship without a configured CA bundle (same fix as the crawler).
    paths = ssl.get_default_verify_paths()
    if (sys.platform == "darwin" and not paths.cafile and not paths.capath
            and "SSL_CERT_FILE" not in os.environ and "SSL_CERT_DIR" not in os.environ
            and Path("/etc/ssl/cert.pem").is_file()):
        context.load_verify_locations(cafile="/etc/ssl/cert.pem")
    return context


_last_request = 0.0


def fetch(url):
    """GET a URL politely and return its text."""
    global _last_request
    wait = REQUEST_GAP - (time.monotonic() - _last_request)
    if wait > 0:
        time.sleep(wait)
    _last_request = time.monotonic()
    with urlopen(Request(url, headers={"User-Agent": AGENT}), timeout=10, context=_context()) as response:
        data = response.read(BYTE_LIMIT + 1)
    if len(data) > BYTE_LIMIT:
        raise ValueError("response exceeds size limit")
    return data.decode("utf-8", errors="replace")


# ---------- quotes ----------

def ema(values, span):
    if not values:
        return None
    k = 2 / (span + 1)
    average = values[0]
    for value in values[1:]:
        average = value * k + average * (1 - k)
    return average


def rsi(closes, period=14):
    if len(closes) <= period:
        return None
    changes = [b - a for a, b in zip(closes, closes[1:])][-period:]
    gains = sum(c for c in changes if c > 0) / period
    losses = -sum(c for c in changes if c < 0) / period
    if losses == 0:
        return 100.0
    return 100 - 100 / (1 + gains / losses)


def parse_chart(payload):
    """Summarize a Yahoo chart response into price, volume and intraday indicators."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(chart["error"].get("description") or "chart error")
    result = (chart.get("result") or [None])[0]
    if not result:
        raise ValueError("no chart data")
    meta = result.get("meta", {})
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    rows = [
        (t, c, h, l, v)
        for t, c, h, l, v in zip(result.get("timestamp") or [], quote.get("close") or [],
                                 quote.get("high") or [], quote.get("low") or [], quote.get("volume") or [])
        if c is not None
    ]
    closes = [r[1] for r in rows]
    volume = sum(r[4] or 0 for r in rows)
    typical = sum(((r[1] + (r[2] or r[1]) + (r[3] or r[1])) / 3) * (r[4] or 0) for r in rows)
    price = meta.get("regularMarketPrice") or (closes[-1] if closes else None)
    previous = meta.get("chartPreviousClose") or meta.get("previousClose")
    fast, slow = ema(closes, 9), ema(closes, 21)
    strength = rsi(closes)
    return {
        "price": price,
        "previous_close": previous,
        "change_pct": round((price / previous - 1) * 100, 3) if price and previous else None,
        "day_high": max((r[2] for r in rows if r[2] is not None), default=None),
        "day_low": min((r[3] for r in rows if r[3] is not None), default=None),
        "volume": volume,
        "vwap": round(typical / volume, 4) if volume else None,
        "ema_fast": round(fast, 4) if fast is not None else None,
        "ema_slow": round(slow, 4) if slow is not None else None,
        "trend": None if fast is None or slow is None or len(closes) < 21 else ("up" if fast > slow else "down"),
        "rsi": round(strength, 2) if strength is not None else None,
        "bars": len(rows),
        "closes": [round(c, 4) for c in closes[-160:]],
        "last_bar": datetime.fromtimestamp(rows[-1][0], timezone.utc).isoformat() if rows else None,
        "exchange": meta.get("fullExchangeName") or meta.get("exchangeName"),
        "currency": meta.get("currency"),
        "name": meta.get("longName") or meta.get("shortName"),
    }


def quote(symbol, interval="5m", span="1d"):
    url = CHART_URL.format(symbol=urlquote(symbol), interval=interval, span=span)
    return parse_chart(json.loads(fetch(url)))


def parse_spark(payload):
    """Quote summaries for many symbols from one Yahoo spark response."""
    out = []
    for result in (payload.get("spark") or {}).get("result") or []:
        response = (result.get("response") or [None])[0]
        if not response:
            continue
        meta = response.get("meta") or {}
        quote = ((response.get("indicators") or {}).get("quote") or [{}])[0]
        closes = [c for c in quote.get("close") or [] if c is not None]
        price = meta.get("regularMarketPrice") or (closes[-1] if closes else None)
        previous = meta.get("chartPreviousClose") or meta.get("previousClose")
        out.append({"symbol": result.get("symbol"), "name": meta.get("shortName") or meta.get("longName"),
                    "price": price, "currency": meta.get("currency"),
                    "change_pct": round((price / previous - 1) * 100, 3) if price and previous else None,
                    "closes": [round(c, 4) for c in closes[-60:]]})
    return out


def tape(symbols):
    """Lightweight quotes for a ticker tape: up to 20 symbols per request, returned in the order asked."""
    out = []
    for start in range(0, len(symbols), 20):
        batch = ",".join(urlquote(s, safe="") for s in symbols[start:start + 20])
        out.extend(parse_spark(json.loads(fetch(SPARK_URL.format(symbols=batch)))))
    order = {s: i for i, s in enumerate(symbols)}
    return sorted(out, key=lambda r: order.get(r["symbol"], len(order)))


def parse_fear_greed(payload):
    """Crypto Fear & Greed index (0 = extreme fear, 100 = extreme greed), newest first."""
    days = [{"value": int(d["value"]), "label": d.get("value_classification", ""), "time": int(d["timestamp"])}
            for d in payload.get("data", []) if str(d.get("value", "")).isdigit()]
    return {"now": days[0] if days else None, "history": days}


def fear_greed():
    return parse_fear_greed(json.loads(fetch(FEAR_GREED_URL)))


# ---------- news ----------

def sentiment(text):
    """Crude headline score in [-1, 1] from a word list; a hint, not a forecast."""
    words = re.findall(r"[a-z]+", text.lower())
    pos = sum(w in POSITIVE for w in words)
    neg = sum(w in NEGATIVE for w in words)
    return 0.0 if pos == neg else round((pos - neg) / (pos + neg), 3)


def parse_news(xml_text, limit=10):
    root = ET.fromstring(xml_text)
    items = []
    for item in root.iter("item"):
        title = (item.findtext("title") or "").strip()
        if not title:
            continue
        items.append({
            "title": title,
            "link": (item.findtext("link") or "").strip(),
            "published": (item.findtext("pubDate") or "").strip(),
            "score": sentiment(title + " " + (item.findtext("description") or "")),
        })
        if len(items) >= limit:
            break
    return items


def news(symbol, limit=10):
    return parse_news(fetch(NEWS_URL.format(symbol=urlquote(symbol))), limit)


# ---------- site mentions via the Web Crawler ----------

def load_crawler():
    spec = importlib.util.spec_from_file_location("compphysics_web_crawler", CRAWLER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.crawl


LEGAL_SUFFIX = re.compile(
    r"[,\s]+(inc|incorporated|corp|corporation|co|company|ltd|limited|plc|ag|sa|nv|se|holdings?|group|"
    r"class [a-c]|common stock|ordinary shares)\.?$", re.IGNORECASE)


def company_alias(name):
    """Turn 'NVIDIA Corporation' or 'Tesla, Inc.' into the name articles use ('NVIDIA', 'Tesla')."""
    if not name:
        return None
    previous = None
    name = name.strip()
    while name != previous:
        previous, name = name, LEGAL_SUFFIX.sub("", name).strip(" ,.&")
    return name if len(name) >= 3 else None


def find_mentions(pages, symbols, aliases=None, window=160):
    """Count $cashtag/ticker mentions (exact case) and company-name mentions (any case), with snippets."""
    aliases = aliases or {}
    found = {s: {"count": 0, "pages": [], "score": 0.0, "terms": [s] + list(aliases.get(s, []))} for s in symbols}
    for page in pages:
        text = page["title"] + " " + page["text"]
        for symbol in symbols:
            ticker = rf"\$?{re.escape(symbol)}"
            names = "".join(f"|(?i:{re.escape(a)})" for a in aliases.get(symbol, []))
            pattern = re.compile(rf"(?<![A-Za-z0-9])(?:{ticker}{names})(?![A-Za-z0-9])")
            hits = list(pattern.finditer(text))
            if not hits:
                continue
            snippets = [text[max(0, m.start() - window // 2): m.end() + window // 2].strip() for m in hits[:3]]
            entry = found[symbol]
            entry["count"] += len(hits)
            entry["pages"].append({"url": page["url"], "title": page["title"], "hits": len(hits),
                                   "snippets": snippets, "score": sentiment(" ".join(snippets))})
    for entry in found.values():
        if entry["pages"]:
            entry["score"] = round(sum(p["score"] for p in entry["pages"]) / len(entry["pages"]), 3)
    return found


def crawl_mentions(sites, symbols, limit, aliases=None, crawl=None):
    crawl = crawl or load_crawler()
    keywords = list(symbols) + [a for names in (aliases or {}).values() for a in names]
    pages = []
    for site in sites:
        try:
            pages.extend(crawl(site, limit, keywords))
        except (URLError, OSError, ValueError, LookupError) as error:
            print(f"{site}: crawl failed: {error}", file=sys.stderr)
    return find_mentions(pages, symbols, aliases)


# ---------- snapshot ----------

def snapshot(symbol, with_news=True, interval="5m"):
    record = {"symbol": symbol, "time": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        record["quote"] = quote(symbol, interval)
    except (URLError, HTTPError, OSError, ValueError, KeyError) as error:
        record["quote"] = None
        record["errors"] = [f"quote: {error}"]
    if with_news:
        try:
            record["news"] = news(symbol)
            scores = [item["score"] for item in record["news"]]
            record["news_score"] = round(sum(scores) / len(scores), 3) if scores else 0.0
        except (URLError, HTTPError, OSError, ValueError, ET.ParseError) as error:
            record["news"] = []
            record.setdefault("errors", []).append(f"news: {error}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("symbols", nargs="+", help="ticker symbols, e.g. AAPL MSFT NVDA")
    parser.add_argument("--site", action="append", default=[], help="also crawl this site for mentions (repeatable)")
    parser.add_argument("--limit", type=int, default=10, help="page requests per crawled site (default 10)")
    parser.add_argument("--interval", default="5m", choices=["1m", "2m", "5m", "15m", "30m", "60m"], help="bar size (default 5m)")
    parser.add_argument("--no-news", action="store_true", help="skip news headlines")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="repeat every SECONDS (minimum 30) until Ctrl+C")
    parser.add_argument("--out", type=Path, help="append records to this JSON Lines file as well as printing them")
    args = parser.parse_args()
    symbols = [s.upper().lstrip("$") for s in args.symbols]
    bad = [s for s in symbols if not SYMBOL.match(s)]
    if bad:
        parser.error(f"not a ticker symbol: {', '.join(bad)}")
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.watch is not None and args.watch < 30:
        parser.error("--watch must be at least 30 seconds")

    try:
        while True:
            records = [snapshot(symbol, not args.no_news, args.interval) for symbol in symbols]
            if args.site:
                aliases = {r["symbol"]: [a] for r in records
                           if (a := company_alias((r["quote"] or {}).get("name")))}
                mentions = crawl_mentions(args.site, symbols, args.limit, aliases)
                for record in records:
                    record["mentions"] = mentions[record["symbol"]]
            for record in records:
                line = json.dumps(record, ensure_ascii=False)
                print(line, flush=True)
                if args.out:
                    args.out.parent.mkdir(parents=True, exist_ok=True)
                    with args.out.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
            if args.watch is None:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
