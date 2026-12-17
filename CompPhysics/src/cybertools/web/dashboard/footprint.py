"""Digital-footprint checks for the ORBIT console's Footprint view.

Checks where one username of yours (or a brand you manage) is registered.
Site lists come from three open projects, merged so that each site is checked
once:

* WhatsMyName (CC BY-SA 4.0) https://github.com/WebBreacher/WhatsMyName
* Sherlock (MIT) https://github.com/sherlock-project/sherlock
* Maigret (MIT) https://github.com/soxoj/maigret (its ranked sites with their own rules)

Each entry says which URL to request and how an existing or a missing account
looks (status code, page text, or a redirect). Adult, dating and gambling
sites are left out. The scan is a yes/no existence check: it requests each
site's public profile URL once and does not read or store profile contents.
It refuses to run unless the caller confirms the username is theirs or their
brand's.

Before trusting an answer the scan checks the site's rule both ways, once per
hour: a "found" only counts if the site does not also claim a random,
unused name exists, and a "free" only counts if the site still recognises an
account known to exist.
"""
from __future__ import annotations

import json
import re
import secrets
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from http.client import HTTPException
from urllib.parse import quote, urlsplit
from urllib.request import HTTPSHandler, Request, build_opener

from .security import tls_context

SOURCES = {
    "wmn": ("WhatsMyName", "https://raw.githubusercontent.com/WebBreacher/WhatsMyName/main/wmn-data.json"),
    "sherlock": ("Sherlock", "https://raw.githubusercontent.com/sherlock-project/sherlock/master/sherlock_project/resources/data.json"),
    "maigret": ("Maigret", "https://raw.githubusercontent.com/soxoj/maigret/main/maigret/resources/data.json"),
}
DEPTHS = {"quick": ["wmn"], "standard": ["wmn", "sherlock"], "deep": ["wmn", "sherlock", "maigret"]}
CACHE_DIR = Path(tempfile.gettempdir())
CACHE_AGE = 24 * 3600
SKIP_TAGS = {"xx nsfw xx", "nsfw", "dating", "porn", "adult", "erotic", "sex", "gambling", "escort"}
USERNAME = re.compile(r"[A-Za-z0-9._-]{1,40}")
BROWSER_AGENT = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
BLOCKED = {401, 403, 407, 429, 451, 503}
API_URL = re.compile(r"/api/|/api\.|json|graphql", re.I)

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

_lock = threading.Lock()
_raw: dict[str, dict] = {}
_sites: dict[str, list] = {}
_calibration: dict[tuple, tuple[bool, float]] = {}
scan_lock = threading.Lock()


# ---------------------------------------------------------------- site lists
def _source(key: str) -> dict:
    """One project's raw site list, cached on disk for a day."""
    with _lock:
        if key in _raw:
            return _raw[key]
    path = CACHE_DIR / f"orbit-footprint-{key}.json"
    data = None
    if path.is_file() and time.time() - path.stat().st_mtime < CACHE_AGE:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = None
    if data is None:
        try:
            raw = build_opener(HTTPSHandler(context=tls_context())).open(
                Request(SOURCES[key][1], headers={"User-Agent": "CompPhysicsOrbit/1.0"}), timeout=60).read(40_000_000)
            data = json.loads(raw)
            path.write_bytes(raw)
        except (URLError, OSError, ValueError) as error:
            if not path.is_file():
                raise LookupError(f"The {SOURCES[key][0]} site list is unavailable ({getattr(error, 'reason', error)}).") from error
            data = json.loads(path.read_text())
    with _lock:
        _raw[key] = data
    return data


def _as_list(value) -> list:
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def from_wmn(data: dict) -> list:
    sites = []
    for s in data.get("sites", []):
        if str(s.get("cat", "")).lower() in SKIP_TAGS or s.get("valid", True) is False or "{account}" not in s.get("uri_check", ""):
            continue
        sites.append({
            "name": s["name"], "source": "WhatsMyName", "cat": s.get("cat", "misc"),
            "url": s["uri_check"].replace("{account}", "{u}"),
            "pretty": (s.get("uri_pretty") or s["uri_check"]).replace("{account}", "{u}"),
            "method": "POST" if s.get("post_body") else "GET",
            "body": s["post_body"].replace("{account}", "{u}") if s.get("post_body") else None,
            "headers": s.get("headers") or {}, "strip": s.get("strip_bad_char", ""),
            "rule": {"type": "wmn", "e_code": s.get("e_code"), "e_string": s.get("e_string", ""),
                     "m_code": s.get("m_code"), "m_string": s.get("m_string", "")},
            "known": [k for k in _as_list(s.get("known")) if USERNAME.fullmatch(str(k))][:1], "unclaimed": None, "regex": None,
        })
    return sites


def from_sherlock(data: dict) -> list:
    sites = []
    for name, s in data.items():
        if name.startswith("$") or not isinstance(s, dict) or s.get("isNSFW") or "{}" not in s.get("url", ""):
            continue
        kind = _as_list(s.get("errorType"))[0] if s.get("errorType") else "status_code"
        if kind == "message":
            rule = {"type": "message", "absent": _as_list(s.get("errorMsg")), "present": []}
        elif kind == "response_url":
            rule = {"type": "redirect", "error_url": (s.get("errorUrl") or "").replace("{}", "{u}") or None}
        else:
            rule = {"type": "status", "absent_codes": [int(c) for c in _as_list(s.get("errorCode"))]}
        payload = s.get("request_payload")
        sites.append({
            "name": name, "source": "Sherlock", "cat": "other",
            "url": (s.get("urlProbe") or s["url"]).replace("{}", "{u}"), "pretty": s["url"].replace("{}", "{u}"),
            "method": (s.get("request_method") or "GET").upper(),
            "body": json.dumps(payload).replace("{}", "{u}") if payload else None,
            "headers": s.get("headers") or {}, "strip": "", "rule": rule,
            "known": [s["username_claimed"]] if s.get("username_claimed") else [], "unclaimed": None,
            "regex": s.get("regexCheck"),
        })
    return sites


def from_maigret(data: dict) -> list:
    sites = []
    for name, s in data.get("sites", {}).items():
        tags = [str(t).lower() for t in s.get("tags", [])]
        if (s.get("disabled") or not s.get("url") or not s.get("checkType") or not s.get("alexaRank")
                or SKIP_TAGS & set(tags) or s.get("type") or s.get("protocol")):
            continue
        fill = lambda u: u.replace("{urlMain}", s.get("urlMain", "")).replace("{urlSubpath}", s.get("urlSubpath", "")).replace("{username}", "{u}")
        url = fill(s["url"])
        if "{u}" not in url or not url.startswith("http"):
            continue
        kind = s["checkType"]
        if kind == "message":
            rule = {"type": "message", "absent": _as_list(s.get("absenceStrs")), "present": _as_list(s.get("presenseStrs"))}
        elif kind == "response_url":
            rule = {"type": "redirect", "error_url": None}
        else:
            rule = {"type": "status", "absent_codes": []}
        payload = s.get("requestPayload")
        sites.append({
            "name": name, "source": "Maigret", "cat": next((t for t in tags if len(t) > 2), "other"),
            # Some entries check a JSON API; link people to the site itself rather than raw JSON.
            "url": fill(s.get("urlProbe") or s["url"]),
            "pretty": s["urlMain"] if API_URL.search(url) and s.get("urlMain", "").startswith("http") else url,
            "method": (s.get("requestMethod") or ("HEAD" if s.get("requestHeadOnly") else "GET")).upper(),
            "body": json.dumps(payload).replace("{username}", "{u}") if payload else None,
            "headers": s.get("headers") or {}, "strip": "", "rule": rule,
            "known": [s["usernameClaimed"]] if s.get("usernameClaimed") else [],
            "unclaimed": s.get("usernameUnclaimed"), "regex": s.get("regexCheck"), "rank": s.get("alexaRank"),
        })
    sites.sort(key=lambda s: s.get("rank") or 10**9)
    return sites


def host_of(site: dict) -> str:
    return (urlsplit(site["pretty"].replace("{u}", "x")).hostname or "").removeprefix("www.")


def merge(*lists: list) -> list:
    """Concatenate site lists; a later list only adds sites whose host no earlier list covers."""
    merged, hosts, names = [], set(), set()
    for sites in lists:
        new_hosts = set()
        for site in sites:
            host = host_of(site)
            if host in hosts:
                continue
            name = site["name"]
            while name in names:
                name += f" ({site['source']})" if not name.endswith(")") else "·"
            merged.append({**site, "name": name})
            names.add(name)
            new_hosts.add(host)
        hosts |= new_hosts
    return merged


CONVERT = {"wmn": from_wmn, "sherlock": from_sherlock, "maigret": from_maigret}


def load_sites(depth: str = "deep") -> list:
    if depth not in DEPTHS:
        raise ValueError("Depth must be quick, standard or deep.")
    with _lock:
        if depth in _sites:
            return _sites[depth]
    lists = []
    for key in DEPTHS[depth]:
        try:
            lists.append(CONVERT[key](_source(key)))
        except LookupError:
            if key == "wmn":
                raise
    sites = merge(*lists)
    with _lock:
        _sites[depth] = sites
    return sites


# ---------------------------------------------------------------- checking
def validate(username) -> str:
    name = str(username or "").strip().removeprefix("@")
    if not USERNAME.fullmatch(name):
        raise ValueError("Enter one username: 1–40 letters, digits, periods, underscores or hyphens.")
    return name


def _norm(url: str) -> str:
    return re.sub(r"^https?://(www\.)?", "", url.lower()).rstrip("/")


def classify(site: dict, status: int, body: str, final_url: str = "", requested_url: str = "") -> str:
    """found, free or unknown, following the site's rule."""
    rule = site["rule"]
    kind = rule["type"]
    if kind == "wmn":
        if status == rule.get("e_code") and rule.get("e_string", "") in body:
            return "found"
        if status == rule.get("m_code") and (not rule.get("m_string") or rule["m_string"] in body):
            return "free"
        return "unknown"
    if kind == "status":
        if 200 <= status < 300:
            return "found"
        if rule.get("absent_codes"):
            return "free" if status in rule["absent_codes"] else "unknown"
        return "free" if 400 <= status < 500 and status not in BLOCKED else "unknown"
    if kind == "message":
        if any(a and a in body for a in rule["absent"]):
            return "free"
        if status in BLOCKED or status >= 500:
            return "unknown"
        if rule["present"]:
            return "found" if any(p and p in body for p in rule["present"]) else "free"
        return "found" if 200 <= status < 300 else "unknown"
    if kind == "redirect":
        error = rule.get("error_url")
        if error and _norm(final_url).startswith(_norm(error)):
            return "free"
        if final_url and requested_url and _norm(final_url) != _norm(requested_url):
            return "free"
        return "found" if 200 <= status < 300 else "unknown"
    return "unknown"


def privacy_link(name: str) -> str | None:
    for prefix, url in PRIVACY.items():
        if name == prefix or name.startswith(prefix + " ") or name.startswith(prefix + "("):
            return url
    return None


def check_site(site: dict, username: str, timeout: float = 8) -> dict:
    account = username
    for ch in site.get("strip", ""):
        account = account.replace(ch, "")
    url = site["url"].replace("{u}", quote(account, safe="@._-+"))
    pretty = site["pretty"].replace("{u}", quote(account, safe="@._-+"))
    body = site["body"].replace("{u}", account).encode() if site.get("body") else None
    headers = {"User-Agent": BROWSER_AGENT, "Accept": "text/html,application/json,*/*", **site.get("headers", {})}
    if body and site["source"] != "WhatsMyName":
        headers.setdefault("Content-Type", "application/json")
    result = {"site": site["name"], "category": site["cat"], "source": site["source"], "url": pretty,
              "privacy": privacy_link(site["name"])}
    started = time.perf_counter()
    try:
        opener = build_opener(HTTPSHandler(context=tls_context()))
        try:
            response = opener.open(Request(url, data=body, headers=headers, method=site.get("method") or None), timeout=timeout)
        except HTTPError as error:
            response = error
        with response:
            status = response.getcode()
            final = response.geturl() or url
            text = "" if site.get("method") == "HEAD" else response.read(1_000_000).decode("utf-8", "replace")
        result.update(state=classify(site, status, text, final, url), status=status)
    except (URLError, OSError, ValueError, HTTPException) as error:   # one broken site must not stop the scan
        result.update(state="error", error=str(getattr(error, "reason", error))[:120] or type(error).__name__)
    result["ms"] = round((time.perf_counter() - started) * 1000)
    return result


def _calibrated(site: dict, which: str) -> bool:
    """Whether the site's rule holds, cached for an hour.

    which="known": a username known to exist is reported as found.
    which="unclaimed": a random unused username is not reported as found.
    """
    key = (site["source"], site["name"], which)
    with _lock:
        cached = _calibration.get(key)
    if cached and time.time() - cached[1] < 3600:
        return cached[0]
    if which == "known":
        ok = bool(site["known"]) and check_site(site, site["known"][0])["state"] == "found"
    else:
        probe = site.get("unclaimed") or ("zq" + secrets.token_hex(6))
        ok = check_site(site, probe)["state"] != "found"
    with _lock:
        _calibration[key] = (ok, time.time())
    return ok


def checked(site: dict, username: str, timeout: float = 8) -> dict:
    result = check_site(site, username, timeout)
    if result["state"] == "found" and not _calibrated(site, "unclaimed"):
        result.update(state="unknown", error="the site reports every name as taken")
    elif result["state"] == "free" and not _calibrated(site, "known"):
        result.update(state="unknown", error="the site no longer confirms known accounts")
    return result


def _applies(site: dict, name: str) -> bool:
    if not site.get("regex"):
        return True
    try:
        return re.search(site["regex"], name) is not None
    except re.error:
        return True


def scan(username, emit, only: list | None = None, depth: str = "deep", workers: int = 48) -> dict:
    """Check every site (or the named ones) and emit one result per site as it arrives.

    Sites that time out or refuse the connection get one slower retry at the end.
    """
    name = validate(username)
    sites = [s for s in load_sites("quick" if only else depth) if _applies(s, name)]
    if only:
        wanted = set(only)
        sites = [s for s in sites if s["name"] in wanted]
    sources = {}
    for s in sites:
        sources[s["source"]] = sources.get(s["source"], 0) + 1
    emit({"kind": "start", "username": name, "total": len(sites), "depth": depth, "sources": sources})
    states: dict[str, str] = {}
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(checked, site, name): site for site in sites}
        for future in as_completed(futures):
            result = future.result()
            states[result["site"]] = result["state"]
            if result["state"] == "error":
                failed.append(futures[future])
            emit({"kind": "result", "username": name, **result})
    if failed:
        emit({"kind": "retry", "username": name, "count": len(failed)})
        with ThreadPoolExecutor(max_workers=24) as pool:
            for result in pool.map(lambda s: checked(s, name, timeout=15), failed):
                states[result["site"]] = result["state"]
                emit({"kind": "result", "username": name, "retry": True, **result})
    counts = {"found": 0, "free": 0, "unknown": 0, "error": 0}
    for state in states.values():
        counts[state] += 1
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
