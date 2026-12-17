"""Digital-footprint checks for the ORBIT console's Footprint view.

Checks where one username of yours (or a brand you manage) is registered,
using the WhatsMyName project's open site list (CC BY-SA 4.0,
https://github.com/WebBreacher/WhatsMyName). Each site entry says which URL
to request and which status code and text mark an existing or a missing
account. Adult and dating sites are left out.

The scan only reads public profile URLs, one request per site, and refuses
to run unless the caller confirms the username is theirs or their brand's.
"""
from __future__ import annotations

import json
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, Request, build_opener

from .security import tls_context

WMN_URL = "https://raw.githubusercontent.com/WebBreacher/WhatsMyName/main/wmn-data.json"
CACHE = Path(tempfile.gettempdir()) / "orbit-wmn-data.json"
CACHE_AGE = 24 * 3600
SKIP_CATEGORIES = {"xx NSFW xx", "dating"}
USERNAME = re.compile(r"[A-Za-z0-9._-]{1,40}")
BROWSER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"

# Where to review privacy or delete the account on major platforms (matched by site-name prefix).
PRIVACY = {
    "GitHub": "https://github.com/settings/admin",
    "Reddit": "https://www.reddit.com/settings/privacy",
    "X": "https://x.com/settings/privacy_and_safety",
    "Instagram": "https://accountscenter.instagram.com/",
    "Facebook": "https://www.facebook.com/settings",
    "Threads": "https://accountscenter.instagram.com/",
    "TikTok": "https://www.tiktok.com/setting",
    "YouTube": "https://myaccount.google.com/privacycheckup",
    "Twitch": "https://www.twitch.tv/settings/security",
    "Pinterest": "https://www.pinterest.com/settings/privacy",
    "Spotify": "https://www.spotify.com/account/privacy/",
    "Steam": "https://steamcommunity.com/my/edit/settings",
    "Medium": "https://medium.com/me/settings",
    "GitLab": "https://gitlab.com/-/profile/account",
    "Patreon": "https://www.patreon.com/settings/basics",
    "Snapchat": "https://accounts.snapchat.com/",
    "Telegram": "https://telegram.org/faq#q-how-do-i-delete-my-account",
}
# Platforms checked for lookalike handles (WhatsMyName site names).
MAJOR = ["GitHub (User)", "Reddit", "Instagram", "TikTok", "X", "Pinterest", "Twitch", "Steam", "Spotify", "Medium"]

_calibration: dict[str, tuple[bool, float]] = {}   # site name -> (rule still works, checked at)
_calibration_lock = threading.Lock()
_sites_lock = threading.Lock()
_sites: list | None = None
scan_lock = threading.Lock()


def load_sites(refresh: bool = False) -> list:
    """The WhatsMyName site list, cached for a day."""
    global _sites
    with _sites_lock:
        if _sites is not None and not refresh:
            return _sites
        data = None
        if CACHE.is_file() and time.time() - CACHE.stat().st_mtime < CACHE_AGE and not refresh:
            try:
                data = json.loads(CACHE.read_text())
            except (OSError, ValueError):
                data = None
        if data is None:
            try:
                raw = build_opener(HTTPSHandler(context=tls_context())).open(
                    Request(WMN_URL, headers={"User-Agent": "CompPhysicsOrbit/1.0"}), timeout=30).read(20_000_000)
                data = json.loads(raw)
                CACHE.write_bytes(raw)
            except (URLError, OSError, ValueError) as error:
                if CACHE.is_file():
                    data = json.loads(CACHE.read_text())
                else:
                    raise LookupError(f"The WhatsMyName site list is unavailable ({getattr(error, 'reason', error)}).") from error
        _sites = usable_sites(data)
        return _sites


def usable_sites(data: dict) -> list:
    return [s for s in data.get("sites", []) if s.get("cat") not in SKIP_CATEGORIES and s.get("valid", True) is not False
            and "{account}" in s.get("uri_check", "")]


def validate(username) -> str:
    name = str(username or "").strip().removeprefix("@")
    if not USERNAME.fullmatch(name):
        raise ValueError("Enter one username: 1–40 letters, digits, periods, underscores or hyphens.")
    return name


def classify(site: dict, status: int, body: str) -> str:
    """found, free or unknown, following the WhatsMyName detection rules."""
    if status == site.get("e_code") and site.get("e_string", "") in body:
        return "found"
    if status == site.get("m_code") and (not site.get("m_string") or site["m_string"] in body):
        return "free"
    return "unknown"


def privacy_link(name: str) -> str | None:
    for prefix, url in PRIVACY.items():
        if name == prefix or name.startswith(prefix + " ") or name.startswith(prefix + "("):
            return url
    return None


def check_site(site: dict, username: str, timeout: float = 10) -> dict:
    account = username
    for ch in site.get("strip_bad_char", ""):
        account = account.replace(ch, "")
    url = site["uri_check"].replace("{account}", account)
    body = site["post_body"].replace("{account}", account).encode() if site.get("post_body") else None
    headers = {"User-Agent": BROWSER_AGENT, "Accept": "text/html,application/json,*/*", **(site.get("headers") or {})}
    started = time.perf_counter()
    result = {"site": site["name"], "category": site.get("cat", "misc"),
              "url": (site.get("uri_pretty") or site["uri_check"]).replace("{account}", account),
              "privacy": privacy_link(site["name"])}
    try:
        opener = build_opener(HTTPSHandler(context=tls_context()))
        try:
            response = opener.open(Request(url, data=body, headers=headers), timeout=timeout)
        except HTTPError as error:
            response = error
        with response:
            status = response.getcode()
            text = response.read(1_000_000).decode("utf-8", "replace")
        result.update(state=classify(site, status, text), status=status)
    except (URLError, OSError, ValueError) as error:
        result.update(state="error", error=str(getattr(error, "reason", error))[:120])
    result["ms"] = round((time.perf_counter() - started) * 1000)
    return result


def rule_works(site: dict) -> bool:
    """Whether the site still recognises one of its known accounts; cached for an hour.

    A "free" answer is only trusted from sites that pass this check: sites that now show a login
    wall to everyone would otherwise report every username as unregistered.
    """
    with _calibration_lock:
        cached = _calibration.get(site["name"])
    if cached and time.time() - cached[1] < 3600:
        return cached[0]
    known = [k for k in site.get("known", []) if USERNAME.fullmatch(str(k))][:1]
    works = bool(known) and check_site(site, known[0])["state"] == "found"
    with _calibration_lock:
        _calibration[site["name"]] = (works, time.time())
    return works


def checked(site: dict, username: str) -> dict:
    result = check_site(site, username)
    if result["state"] == "free" and not rule_works(site):
        result.update(state="unknown", error="site no longer confirms known accounts")
    return result


def scan(username, emit, only: list | None = None, workers: int = 24) -> dict:
    """Check every site (or the named ones) and emit one result per site as it arrives."""
    name = validate(username)
    sites = load_sites()
    if only:
        wanted = set(only)
        sites = [s for s in sites if s["name"] in wanted]
    emit({"kind": "start", "username": name, "total": len(sites),
          "categories": sorted({s.get("cat", "misc") for s in sites})})
    counts = {"found": 0, "free": 0, "unknown": 0, "error": 0}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(checked, site, name) for site in sites]
        for future in as_completed(futures):
            result = future.result()
            counts[result["state"]] += 1
            emit({"kind": "result", "username": name, **result})
    return counts


SWAPS = {"o": "0", "0": "o", "l": "1", "1": "l", "i": "1", "e": "3", "a": "4", "s": "5"}


def lookalikes(username, limit: int = 12) -> list[str]:
    """Handles an impersonator might register: separators, character swaps and common suffixes."""
    name = validate(username).lower()
    core = re.sub(r"[._-]", "", name)
    out: list[str] = []

    def add(candidate):
        if candidate != name and USERNAME.fullmatch(candidate) and candidate not in out:
            out.append(candidate)

    add(core)
    add(name + "_")
    add("_" + name)
    if len(core) > 3:
        add(core[: len(core) // 2] + "_" + core[len(core) // 2:])
        add(core[: len(core) // 2] + "." + core[len(core) // 2:])
    for i, ch in enumerate(name):
        if ch in SWAPS:
            add(name[:i] + SWAPS[ch] + name[i + 1:])
    for suffix in ("official", "real", "hq", "1", "x"):
        add(name + suffix)
    add("the" + name)
    if len(name) > 3:
        add(name + name[-1])          # doubled last letter
    return out[:limit]


def scan_lookalikes(username, emit) -> dict:
    """Check each lookalike handle on the major platforms."""
    variants = lookalikes(username)
    emit({"kind": "variants", "username": validate(username), "variants": variants, "sites": MAJOR})
    totals = {"found": 0, "free": 0, "unknown": 0, "error": 0}
    for variant in variants:
        for key, n in scan(variant, emit, MAJOR, workers=10).items():
            totals[key] += n
    return totals
