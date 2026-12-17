"""Security checks behind the ORBIT console's Security view.

Most checks are passive: they read what a site already publishes (response
headers, its TLS certificate, DNS, registration data, certificate-transparency
logs) or query public vulnerability feeds. The port check is the only active
probe. It opens one TCP connection to each port in a fixed list of common
services and refuses to run unless the caller confirms authorisation to test
the host.

The host lookup, technology fingerprint and Wayback history are passive too:
public DNS and IP registries, one ordinary page request, and the Internet
Archive's public index.

Every result carries ``findings``: dictionaries with ``severity`` (critical,
high, medium, low or info), ``title`` and ``detail``.
"""
from __future__ import annotations

import html as htmllib
import ipaddress
import json
import re
import socket
import ssl
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, HTTPSHandler, Request, build_opener

AGENT = "CompPhysicsOrbit/1.0"
DOMAIN = re.compile(r"(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,62}")
SINGLE_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")
CVE_ID = re.compile(r"CVE-\d{4}-\d{4,7}", re.I)
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


# ---------------------------------------------------------------- helpers
def _ca_file() -> str | None:
    """A CA bundle for Pythons that ship without one (python.org builds on macOS).

    certifi's bundle is preferred: macOS's /etc/ssl/cert.pem can lack newer roots, which made some
    sites fail with "unable to get local issuer certificate".
    """
    if ssl.get_default_verify_paths().cafile:
        return None
    try:
        import certifi
        return certifi.where()
    except ImportError:
        return "/etc/ssl/cert.pem" if Path("/etc/ssl/cert.pem").is_file() else None


def tls_context(verify: bool = True) -> ssl.SSLContext:
    context = ssl.create_default_context()
    cafile = _ca_file()
    if cafile:
        context.load_verify_locations(cafile=cafile)
    if not verify:
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def fetch(url: str, timeout: float = 20, headers: dict | None = None, limit: int = 8_000_000) -> bytes:
    request = Request(url, headers={"User-Agent": AGENT, "Accept": "application/json", **(headers or {})})
    with build_opener(HTTPSHandler(context=tls_context())).open(request, timeout=timeout) as response:
        return response.read(limit)


def fetch_json(url: str, **options):
    return json.loads(fetch(url, **options))


def parse_target(value, allow_ip: bool = False) -> str:
    """Return the bare host name (or IP address, when allowed) from a URL or host string."""
    text = str(value or "").strip().lower()
    if allow_ip:
        try:
            return str(ipaddress.ip_address(text.strip("[]")))
        except ValueError:
            pass
    if "://" in text:
        text = urlsplit(text).hostname or ""
    else:
        text = text.split("/")[0].split("?")[0].rsplit("@", 1)[-1].split(":")[0]
    text = text.rstrip(".")
    if allow_ip:
        try:
            return str(ipaddress.ip_address(text))
        except ValueError:
            if SINGLE_LABEL.fullmatch(text):
                return text  # e.g. a LAN host name such as "router"
    if not DOMAIN.fullmatch(text):
        raise ValueError("Enter a domain name such as example.com.")
    return text


def finding(severity: str, title: str, detail: str = "") -> dict:
    return {"severity": severity, "title": title, "detail": detail}


def grade(score: float) -> str:
    for limit, letter in ((95, "A+"), (85, "A"), (70, "B"), (55, "C"), (40, "D")):
        if score >= limit:
            return letter
    return "F"


# ---------------------------------------------------------------- HTTP headers
HEADERS = [
    ("strict-transport-security", "Strict-Transport-Security", 20, "high",
     "Tells browsers to use HTTPS for every later visit, which stops SSL-stripping attacks.",
     "Strict-Transport-Security: max-age=31536000; includeSubDomains"),
    ("content-security-policy", "Content-Security-Policy", 25, "high",
     "Restricts where scripts, styles and frames may load from; the main defence against cross-site scripting.",
     "Content-Security-Policy: default-src 'self'; object-src 'none'; frame-ancestors 'self'"),
    ("x-frame-options", "X-Frame-Options", 10, "medium",
     "Stops other sites from framing the page (clickjacking). A CSP frame-ancestors rule also counts.",
     "X-Frame-Options: DENY"),
    ("x-content-type-options", "X-Content-Type-Options", 10, "medium",
     "Stops browsers from guessing content types (MIME sniffing).", "X-Content-Type-Options: nosniff"),
    ("referrer-policy", "Referrer-Policy", 10, "low",
     "Controls how much of the URL leaks to other sites in the Referer header.",
     "Referrer-Policy: strict-origin-when-cross-origin"),
    ("permissions-policy", "Permissions-Policy", 10, "low",
     "Turns off browser features such as the camera, microphone and location that the site does not use.",
     "Permissions-Policy: camera=(), microphone=(), geolocation=()"),
    ("cross-origin-opener-policy", "Cross-Origin-Opener-Policy", 5, "low",
     "Isolates the page from cross-origin pop-up windows.", "Cross-Origin-Opener-Policy: same-origin"),
]
DISCLOSURE = ("server", "x-powered-by", "x-aspnet-version", "x-aspnetmvc-version", "x-generator", "x-drupal-cache", "via")


def grade_headers(headers, final_url: str, cookies: list[str]) -> dict:
    """Score security headers (0–100). ``headers`` is any mapping with case-insensitive ``get``."""
    https = final_url.startswith("https://")
    score = 10 if https else 0
    findings = [] if https else [finding("high", "Page is served over plain HTTP",
                                         "Traffic can be read and changed in transit. Serve the site over HTTPS.")]
    csp = (headers.get("content-security-policy") or "").lower()
    checks = []
    for key, name, weight, severity, why, fix in HEADERS:
        value = headers.get(key)
        status, note = ("pass" if value else "fail"), ""
        if key == "x-frame-options" and not value and "frame-ancestors" in csp:
            status, note = "pass", "Covered by CSP frame-ancestors."
        elif key == "strict-transport-security" and value:
            match = re.search(r"max-age=\"?(\d+)", value, re.I)
            age = int(match.group(1)) if match else 0
            if age < 15_552_000:
                status, note = "weak", f"max-age is {age // 86400} days; use at least 180 days."
        elif key == "strict-transport-security" and not https:
            note = "Only applies once the site uses HTTPS."
        elif key == "x-content-type-options" and value and value.strip().lower() != "nosniff":
            status, note = "weak", "Expected the value nosniff."
        elif key == "content-security-policy" and value:
            if "'unsafe-inline'" in csp and "script-src" in csp or "'unsafe-eval'" in csp:
                status, note = "weak", "Allows 'unsafe-inline' scripts or 'unsafe-eval', which weakens XSS protection."
            elif "default-src" not in csp and "script-src" not in csp:
                status, note = "weak", "Sets no default-src or script-src, so scripts are not restricted."
        score += weight if status == "pass" else weight // 2 if status == "weak" else 0
        checks.append({"header": name, "status": status, "value": (value or "")[:400], "why": why, "fix": fix, "note": note})
        if status == "fail":
            findings.append(finding(severity, f"Missing {name}", f"{why} Suggested: {fix}"))
        elif status == "weak":
            findings.append(finding("low" if severity == "low" else "medium", f"Weak {name}", note))

    disclosure = []
    for key in DISCLOSURE:
        value = headers.get(key)
        if value:
            disclosure.append({"header": key, "value": value[:200]})
            if re.search(r"\d", value) and key != "via":
                findings.append(finding("low", f"{key} header reveals software versions",
                                        f"“{value[:80]}” tells attackers which versions to target. Remove the version number."))

    cookie_report = []
    for raw in cookies:
        parts = [p.strip() for p in raw.split(";")]
        name = parts[0].split("=", 1)[0]
        flags = {p.split("=", 1)[0].lower(): (p.split("=", 1)[1] if "=" in p else True) for p in parts[1:]}
        entry = {"name": name, "secure": "secure" in flags, "httponly": "httponly" in flags,
                 "samesite": str(flags.get("samesite", "")) or None}
        cookie_report.append(entry)
        missing = [label for label, ok in (("Secure", entry["secure"] or not https), ("HttpOnly", entry["httponly"]),
                                           ("SameSite", entry["samesite"])) if not ok]
        if missing:
            findings.append(finding("low", f"Cookie {name} lacks {', '.join(missing)}",
                                    "Secure keeps it off plain HTTP, HttpOnly hides it from scripts, SameSite limits cross-site requests."))

    score = max(0, min(100, score))
    return {"score": score, "grade": grade(score), "https": https, "checks": checks,
            "disclosure": disclosure, "cookies": cookie_report, "findings": findings}


class _Redirects(HTTPRedirectHandler):
    def __init__(self):
        super().__init__()
        self.chain = []

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.chain.append({"status": code, "url": newurl})
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, timeout: float = 12):
    redirects = _Redirects()
    opener = build_opener(redirects, HTTPSHandler(context=tls_context()))
    started = time.perf_counter()
    try:
        response = opener.open(Request(url, headers={"User-Agent": AGENT, "Accept": "text/html,*/*"}), timeout=timeout)
    except HTTPError as error:
        response = error
    with response:
        body = response.read(300_000)
        return {"url": response.geturl(), "status": response.getcode(), "headers": response.headers, "body": body,
                "chain": redirects.chain, "ms": round((time.perf_counter() - started) * 1000)}


def audit_headers(target) -> dict:
    host = parse_target(target, allow_ip=True)
    tls_error = None
    try:
        page = _open(f"https://{host}/")
    except (URLError, OSError) as error:
        tls_error = str(getattr(error, "reason", error))
        try:
            page = _open(f"http://{host}/")
        except (URLError, OSError) as second:
            raise LookupError(f"{host} did not answer over HTTPS ({tls_error}) or HTTP ({getattr(second, 'reason', second)}).")
    headers = page["headers"]
    result = grade_headers(headers, page["url"], headers.get_all("set-cookie") or [])
    if tls_error:
        result["findings"].insert(0, finding("high", "HTTPS connection failed", tls_error))

    upgrade = None
    if result["https"]:
        try:
            upgrade = _open(f"http://{host}/", timeout=8)["url"].startswith("https://")
        except (URLError, OSError):
            upgrade = None  # port 80 closed is fine
        if upgrade is False:
            result["findings"].append(finding("medium", "HTTP does not redirect to HTTPS",
                                              "Visitors who type the bare domain stay on an unencrypted page."))
    try:
        txt = fetch(f"https://{host}/.well-known/security.txt", timeout=6, headers={"Accept": "text/plain"}, limit=20_000)
        security_txt = b"contact:" in txt.lower()
    except (URLError, OSError, ValueError):
        security_txt = False
    if not security_txt:
        result["findings"].append(finding("info", "No security.txt",
                                          "A /.well-known/security.txt file tells researchers how to report vulnerabilities (RFC 9116)."))

    raw = [{"name": k, "value": v[:300]} for k, v in list(headers.items())[:50]]
    result.update(host=host, url=page["url"], status=page["status"], ms=page["ms"], chain=page["chain"],
                  redirects_to_https=upgrade, security_txt=security_txt, raw=raw)
    return result


# ---------------------------------------------------------------- TLS certificate
def _decode_der(der: bytes) -> dict:
    """Decode a certificate we could not verify, using the ssl module's own parser."""
    with tempfile.NamedTemporaryFile("w", suffix=".pem", delete=False) as handle:
        handle.write(ssl.DER_cert_to_PEM_cert(der))
        path = handle.name
    try:
        return ssl._ssl._test_decode_cert(path)  # noqa: SLF001 - no public API decodes an unverified certificate
    except Exception:  # noqa: BLE001
        return {}
    finally:
        Path(path).unlink(missing_ok=True)


def summarize_certificate(cert: dict, version: str | None, verified: bool, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    subject = dict(item[0] for item in cert.get("subject", ()) if item)
    issuer = dict(item[0] for item in cert.get("issuer", ()) if item)
    names = [value for kind, value in cert.get("subjectAltName", ()) if kind in ("DNS", "IP Address")]
    start = ssl.cert_time_to_seconds(cert["notBefore"]) if cert.get("notBefore") else None
    end = ssl.cert_time_to_seconds(cert["notAfter"]) if cert.get("notAfter") else None
    days = None if end is None else int((end - now) // 86400)
    iso = lambda t: None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat()[:19] + "Z"
    findings, score = [], 100
    if not verified:
        score = 10
        findings.append(finding("high", "Certificate is not trusted", "Browsers will show a warning on this site."))
    if days is not None and days < 0:
        score = 0
        findings.append(finding("critical", "Certificate has expired", f"It expired {-days} days ago."))
    elif days is not None and days < 14:
        score = min(score, 40)
        findings.append(finding("high", "Certificate expires within two weeks", f"{days} days left."))
    elif days is not None and days < 30:
        score = min(score, 70)
        findings.append(finding("medium", "Certificate expires within a month", f"{days} days left."))
    if version in ("TLSv1", "TLSv1.1", "SSLv3"):
        score = min(score, 30)
        findings.append(finding("high", f"Outdated protocol {version}", "Use TLS 1.2 or 1.3."))
    elif version == "TLSv1.2":
        score = min(score, 92)
        findings.append(finding("info", "Negotiated TLS 1.2", "TLS 1.3 is faster and drops legacy ciphers."))
    if subject and subject == issuer:
        findings.append(finding("medium", "Self-signed certificate", "No certificate authority vouches for it."))
    return {"subject": subject.get("commonName"), "organization": subject.get("organizationName"),
            "issuer": issuer.get("commonName"), "issuer_org": issuer.get("organizationName"),
            "names": names[:60], "name_count": len(names), "not_before": iso(start), "not_after": iso(end),
            "days_left": days, "lifetime_days": None if None in (start, end) else int((end - start) // 86400),
            "serial": cert.get("serialNumber"), "version": version, "verified": verified,
            "score": score, "grade": grade(score), "findings": findings}


def tls_certificate(target, port: int = 443) -> dict:
    host = parse_target(target, allow_ip=True)
    port = int(port)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be between 1 and 65535.")
    verified, error = True, None
    try:
        with socket.create_connection((host, port), timeout=8) as sock:
            with tls_context().wrap_socket(sock, server_hostname=host) as tls:
                cert, version, cipher = tls.getpeercert(), tls.version(), tls.cipher()
    except ssl.SSLCertVerificationError as failure:
        verified, error = False, failure.verify_message or str(failure)
        try:
            with socket.create_connection((host, port), timeout=8) as sock:
                with tls_context(verify=False).wrap_socket(sock, server_hostname=host) as tls:
                    cert, version, cipher = _decode_der(tls.getpeercert(binary_form=True)), tls.version(), tls.cipher()
        except (OSError, ssl.SSLError) as again:
            raise LookupError(f"No TLS handshake with {host}:{port} ({again}).") from again
    except (OSError, ssl.SSLError) as failure:
        raise LookupError(f"No TLS handshake with {host}:{port} ({failure}).") from failure
    result = summarize_certificate(cert, version, verified)
    result.update(host=host, port=port, cipher=cipher[0] if cipher else None, bits=cipher[2] if cipher else None,
                  error=error)
    if error:
        result["findings"][0]["detail"] = f"{error}. Browsers will show a warning on this site."
    return result


# ---------------------------------------------------------------- DNS and email security
DOH_URL = "https://cloudflare-dns.com/dns-query?"
RECORD_TYPES = {"A": 1, "AAAA": 28, "CNAME": 5, "MX": 15, "NS": 2, "TXT": 16, "CAA": 257, "SOA": 6, "PTR": 12}


def _txt(data: str) -> str:
    chunks = re.findall(r'"((?:[^"\\]|\\.)*)"', data)
    return "".join(chunks) if chunks else data


def email_security(txt_records: list[str], dmarc_records: list[str], has_mx: bool) -> dict:
    """Score SPF and DMARC (0–70 of the DNS score) and explain what is missing."""
    findings, score = [], 0
    spf_records = [t for t in txt_records if t.lower().startswith("v=spf1")]
    spf = {"record": spf_records[0] if spf_records else None, "policy": None}
    if len(spf_records) > 1:
        findings.append(finding("medium", "More than one SPF record", "Receivers treat this as a permanent error; merge them."))
    if spf_records:
        match = re.search(r"([-~+?]?)all\b", spf_records[0].lower())
        qualifier = match.group(1) if match else None
        spf["policy"] = {"-": "fail (strict)", "~": "softfail", "?": "neutral", "+": "pass (allows anyone)", "": "pass (allows anyone)"}.get(qualifier, "no all rule")
        if qualifier == "-":
            score += 35
        elif qualifier == "~":
            score += 25
        elif qualifier in ("+", ""):
            findings.append(finding("high", "SPF allows any sender", "The record ends in +all, so anyone may send as this domain."))
        else:
            score += 10
            findings.append(finding("low", "SPF does not reject unknown senders", "End the record with -all or ~all."))
    else:
        findings.append(finding("medium" if has_mx else "low", "No SPF record",
                                "Anyone can send mail that claims to come from this domain."
                                + ("" if has_mx else " If the domain sends no mail, publish v=spf1 -all.")))

    dmarc_list = [t for t in dmarc_records if t.lower().startswith("v=dmarc1")]
    dmarc = {"record": dmarc_list[0] if dmarc_list else None, "policy": None, "reports": False}
    if dmarc_list:
        tags = dict(part.strip().split("=", 1) for part in dmarc_list[0].split(";") if "=" in part)
        policy = tags.get("p", "").strip().lower()
        dmarc.update(policy=policy or None, reports=bool(tags.get("rua")))
        score += {"reject": 35, "quarantine": 25, "none": 10}.get(policy, 0)
        if policy == "none":
            findings.append(finding("medium", "DMARC policy is p=none", "Spoofed mail is reported but still delivered. Move to quarantine or reject."))
    else:
        findings.append(finding("medium", "No DMARC record", "Receivers get no instructions for mail that fails SPF or DKIM."))
    return {"spf": spf, "dmarc": dmarc, "score": score, "findings": findings}


def dns_records(target) -> dict:
    host = parse_target(target)

    def query(name, rtype):
        try:
            return fetch_json(DOH_URL + urlencode({"name": name, "type": rtype}), timeout=10,
                              headers={"Accept": "application/dns-json"})
        except (URLError, OSError, ValueError):
            return {"Status": -1}

    jobs = [(host, t) for t in ("A", "AAAA", "MX", "NS", "TXT", "CAA", "SOA")] + [("_dmarc." + host, "TXT")]
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda job: query(*job), jobs))
    if all(a.get("Status") == -1 for a in answers):
        raise LookupError("DNS-over-HTTPS lookups failed. Check the network connection.")
    records = {}
    for (name, rtype), answer in zip(jobs[:-1], answers[:-1]):
        for item in answer.get("Answer", []):
            kind = next((k for k, v in RECORD_TYPES.items() if v == item.get("type")), None)
            if kind and (kind == rtype or kind == "CNAME"):
                value = _txt(item["data"]) if kind == "TXT" else item["data"]
                records.setdefault(kind, [])
                if value not in records[kind]:
                    records[kind].append(value)
    if answers[0].get("Status") == 3:
        raise LookupError(f"{host} does not exist (NXDOMAIN).")
    dmarc = [_txt(item["data"]) for item in answers[-1].get("Answer", []) if item.get("type") == 16]
    email = email_security(records.get("TXT", []), dmarc, bool(records.get("MX")))
    dnssec = bool(answers[0].get("AD"))
    findings = list(email["findings"])
    score = email["score"]
    if dnssec:
        score += 15
    else:
        findings.append(finding("low", "DNSSEC not validated", "Answers for this domain are not signed, so they could be spoofed."))
    if records.get("CAA"):
        score += 15
    else:
        findings.append(finding("low", "No CAA record", "Any certificate authority may issue certificates for this domain."))
    if not records.get("A") and not records.get("AAAA"):
        findings.append(finding("info", "No address records", "The name has no A or AAAA record."))
    return {"host": host, "records": records, "dmarc": email["dmarc"], "spf": email["spf"], "dnssec": dnssec,
            "score": score, "grade": grade(score), "findings": findings, "resolver": "Cloudflare DNS over HTTPS"}


# ---------------------------------------------------------------- registration (RDAP)
def _vcard_value(entity: dict, field: str):
    for item in (entity.get("vcardArray") or [None, []])[1]:
        if item and item[0] == field:
            return item[3] if not isinstance(item[3], list) else " ".join(str(p) for p in item[3] if p)
    return None


def summarize_rdap(data: dict, today: date | None = None) -> dict:
    today = today or datetime.now(timezone.utc).date()
    events = {e.get("eventAction"): e.get("eventDate", "")[:10] for e in data.get("events", [])}
    registrar = abuse = None
    for entity in data.get("entities", []):
        if "registrar" in entity.get("roles", []):
            registrar = _vcard_value(entity, "fn") or entity.get("handle")
            for inner in entity.get("entities", []):
                if "abuse" in inner.get("roles", []):
                    abuse = _vcard_value(inner, "email")
    created, expires = events.get("registration"), events.get("expiration")
    age = (today - date.fromisoformat(created)).days if created else None
    left = (date.fromisoformat(expires) - today).days if expires else None
    findings, score = [], 100
    if age is not None and age < 30:
        score = 30
        findings.append(finding("high", f"Domain registered {age} days ago",
                                "Newly registered domains are common in phishing and scam campaigns."))
    elif age is not None and age < 180:
        score = 70
        findings.append(finding("medium", f"Domain is young ({age} days)", "Treat with some caution if it asks for credentials or payment."))
    if left is not None and left < 30:
        score = min(score, 60)
        findings.append(finding("medium", f"Registration expires in {left} days", "An expired domain can be bought by someone else."))
    statuses = data.get("status", [])
    if not any("transfer prohibited" in s for s in statuses):
        findings.append(finding("low", "No transfer lock", "clientTransferProhibited protects against domain hijacking."))
    return {"domain": data.get("ldhName", "").lower(), "registrar": registrar, "abuse": abuse,
            "created": created, "updated": events.get("last changed"), "expires": expires, "age_days": age,
            "expires_in": left, "status": statuses, "dnssec": (data.get("secureDNS") or {}).get("delegationSigned"),
            "nameservers": [n.get("ldhName", "").lower() for n in data.get("nameservers", [])],
            "score": score, "grade": grade(score), "findings": findings}


RDAP_BOOTSTRAP = "https://data.iana.org/rdap/dns.json"
_rdap_servers: dict[str, str] = {}


def rdap_server(tld: str) -> str:
    """Registry RDAP base URL for a top-level domain, from IANA's bootstrap file (cached)."""
    if not _rdap_servers:
        for tlds, urls in fetch_json(RDAP_BOOTSTRAP, timeout=15).get("services", []):
            base = next((u for u in urls if u.startswith("https://")), urls[0])
            for name in tlds:
                _rdap_servers[name.lower()] = base.rstrip("/") + "/"
    return _rdap_servers.get(tld, "https://rdap.org/")


def registration(target) -> dict:
    labels = parse_target(target).split(".")
    try:
        base = rdap_server(labels[-1])
    except (URLError, OSError, ValueError):
        base = "https://rdap.org/"
    for start in range(max(1, len(labels) - 1)):
        name = ".".join(labels[start:])
        try:
            data = fetch_json(f"{base}domain/{quote(name)}", timeout=20,
                              headers={"Accept": "application/rdap+json, application/json"})
        except HTTPError as error:
            if error.code == 404:
                continue
            raise LookupError(f"RDAP lookup failed ({error.code}).") from error
        except (URLError, OSError, ValueError) as error:
            raise LookupError(f"RDAP lookup failed ({getattr(error, 'reason', error)}).") from error
        return summarize_rdap(data)
    raise LookupError("No registration record found. Some country-code domains do not publish RDAP data.")


# ---------------------------------------------------------------- subdomains (certificate transparency)
def collect_names(rows, host: str, name_key: str = "name_value") -> dict:
    names: dict[str, dict] = {}
    for row in rows:
        values = row.get("dns_names") or str(row.get(name_key, "")).splitlines()
        for raw in values:
            name = raw.strip().lower()
            wildcard = name.startswith("*.")
            name = name.removeprefix("*.")
            if not (name == host or name.endswith("." + host)):
                continue
            entry = names.setdefault(name, {"name": name, "certs": 0, "wildcard": False, "first": None, "last": None})
            entry["certs"] += 1
            entry["wildcard"] |= wildcard
            start = (row.get("not_before") or "")[:10] or None
            end = (row.get("not_after") or "")[:10] or None
            if start and (entry["first"] is None or start < entry["first"]):
                entry["first"] = start
            if end and (entry["last"] is None or end > entry["last"]):
                entry["last"] = end
    return names


def subdomains(target) -> dict:
    host = parse_target(target)
    source, rows, error = "crt.sh", None, None
    for attempt in range(2):
        try:
            rows = fetch_json(f"https://crt.sh/?q=%25.{quote(host)}&output=json", timeout=60, limit=60_000_000)
            break
        except HTTPError as failure:
            if failure.code == 404:  # crt.sh answers 404 when no certificate matches
                rows = []
                break
            error = f"HTTP {failure.code}"
        except (URLError, OSError, ValueError) as failure:
            error = str(getattr(failure, "reason", failure))
        time.sleep(2)
    if rows is None:
        source = "Cert Spotter"
        try:
            rows = fetch_json("https://api.certspotter.com/v1/issuances?" + urlencode(
                {"domain": host, "include_subdomains": "true", "expand": "dns_names"}), timeout=30)
        except (URLError, OSError, ValueError) as second:
            raise LookupError(f"Certificate logs are busy (crt.sh: {error}; Cert Spotter: "
                              f"{getattr(second, 'reason', second)}). Try again in a minute.") from second
    names = sorted(collect_names(rows, host).values(), key=lambda e: (e["last"] or "", e["certs"]), reverse=True)
    today = datetime.now(timezone.utc).date().isoformat()
    findings = []
    risky = [e["name"] for e in names if re.search(r"(^|[.-])(dev|test|stag(e|ing)|uat|admin|vpn|jenkins|git|internal|old|backup)([.-]|$)", e["name"])]
    if risky:
        findings.append(finding("info", f"{len(risky)} names look like internal or staging systems",
                                ", ".join(risky[:8]) + (" …" if len(risky) > 8 else "")))
    return {"host": host, "source": source, "certificates": len(rows), "total": len(names),
            "active": sum(1 for e in names if (e["last"] or "") >= today), "names": names[:1000], "findings": findings}


# ---------------------------------------------------------------- port check (active, needs authorisation)
COMMON_PORTS = {21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP", 110: "POP3", 143: "IMAP",
                443: "HTTPS", 445: "SMB", 465: "SMTPS", 587: "Mail submission", 993: "IMAPS", 995: "POP3S",
                1433: "MS SQL", 3306: "MySQL", 3389: "RDP", 5432: "PostgreSQL", 5900: "VNC", 6379: "Redis",
                8080: "HTTP alt", 8443: "HTTPS alt", 9200: "Elasticsearch", 27017: "MongoDB"}
EXPOSED = {21: ("medium", "FTP sends passwords in clear text."), 23: ("high", "Telnet sends everything in clear text."),
           445: ("high", "SMB on the internet is a common ransomware entry point."),
           3389: ("high", "Exposed RDP is brute-forced constantly; put it behind a VPN."),
           5900: ("high", "VNC is often weakly protected."), 6379: ("critical", "Redis often runs without authentication."),
           9200: ("critical", "Elasticsearch often runs without authentication."),
           27017: ("critical", "MongoDB often runs without authentication."), 1433: ("high", "Databases should not face the internet."),
           3306: ("high", "Databases should not face the internet."), 5432: ("high", "Databases should not face the internet.")}
_port_lock = threading.Lock()


def port_check(target, authorized) -> dict:
    if authorized is not True:
        raise PermissionError("Confirm that you own this host or have permission to test it.")
    host = parse_target(target, allow_ip=True)
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as error:
        raise LookupError(f"{host} does not resolve.") from error
    addresses = list(dict.fromkeys(info[4][0] for info in infos))
    ip = next((a for a in addresses if ":" not in a), addresses[0])

    def probe(port):
        started = time.perf_counter()
        try:
            with socket.create_connection((ip, port), timeout=1.5):
                state = "open"
        except ConnectionRefusedError:
            state = "closed"
        except (TimeoutError, socket.timeout):
            state = "filtered"
        except OSError:
            state = "filtered"
        return {"port": port, "service": COMMON_PORTS[port], "state": state,
                "ms": round((time.perf_counter() - started) * 1000)}

    if not _port_lock.acquire(timeout=1):
        raise LookupError("Another port check is running.")
    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            ports = list(pool.map(probe, COMMON_PORTS))
    finally:
        _port_lock.release()
    findings = []
    for entry in ports:
        if entry["state"] == "open" and entry["port"] in EXPOSED:
            severity, why = EXPOSED[entry["port"]]
            if ipaddress.ip_address(ip).is_private or ipaddress.ip_address(ip).is_loopback:
                severity = "low"
            findings.append(finding(severity, f"{entry['service']} open on port {entry['port']}", why))
    return {"host": host, "ip": ip, "ports": ports, "open": sum(p["state"] == "open" for p in ports), "findings": findings}


# ---------------------------------------------------------------- vulnerabilities
NVD_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0?"
KEV_URL = "https://www.cisa.gov/sites/default/files/feeds/known_exploited_vulnerabilities.json"
_kev = {"at": 0.0, "data": None}
_kev_lock = threading.Lock()


def kev_catalog() -> dict:
    with _kev_lock:
        if _kev["data"] is None or time.time() - _kev["at"] > 6 * 3600:
            try:
                _kev["data"] = fetch_json(KEV_URL, timeout=30, limit=30_000_000)
                _kev["at"] = time.time()
            except (URLError, OSError, ValueError) as error:
                if _kev["data"] is None:
                    raise LookupError(f"CISA KEV catalog unavailable ({getattr(error, 'reason', error)}).") from error
        return _kev["data"]


def summarize_kev(data: dict, query: str = "", today: date | None = None, limit: int = 40) -> dict:
    today = today or datetime.now(timezone.utc).date()
    items = sorted(data.get("vulnerabilities", []), key=lambda v: (v.get("dateAdded", ""), v.get("cveID", "")), reverse=True)
    def age(v):
        try:
            return (today - date.fromisoformat(v.get("dateAdded", ""))).days
        except ValueError:
            return 10_000
    week = sum(1 for v in items if age(v) <= 7)
    month = sum(1 for v in items if age(v) <= 30)
    q = query.strip().lower()
    if q:
        items = [v for v in items if q in " ".join(str(v.get(k, "")) for k in
                 ("cveID", "vendorProject", "product", "vulnerabilityName", "shortDescription")).lower()]
    level = "low" if week <= 5 else "guarded" if week <= 12 else "elevated" if week <= 25 else "high"
    keep = ("cveID", "vendorProject", "product", "vulnerabilityName", "dateAdded", "shortDescription",
            "requiredAction", "dueDate", "knownRansomwareCampaignUse")
    return {"version": data.get("catalogVersion"), "released": data.get("dateReleased", "")[:10],
            "total": len(data.get("vulnerabilities", [])), "added_7d": week, "added_30d": month, "level": level,
            "matches": len(items), "items": [{k: v.get(k) for k in keep} for v in items[:limit]]}


def exploited(query: str = "") -> dict:
    if len(query) > 80:
        raise ValueError("Search text is too long.")
    return summarize_kev(kev_catalog(), query)


def parse_cve(item: dict, known: set | dict = ()) -> dict:
    metrics, score = item.get("metrics", {}), {}
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if metrics.get(key):
            metric = metrics[key][0]
            data = metric.get("cvssData", {})
            score = {"score": data.get("baseScore"), "severity": (data.get("baseSeverity") or metric.get("baseSeverity") or "").lower() or None,
                     "vector": data.get("vectorString"), "version": data.get("version")}
            break
    description = next((d["value"] for d in item.get("descriptions", []) if d.get("lang") == "en"), "")
    weaknesses = sorted({d["value"] for w in item.get("weaknesses", []) for d in w.get("description", [])
                         if d.get("value", "").startswith("CWE-")})
    return {"id": item.get("id"), "published": (item.get("published") or "")[:10],
            "modified": (item.get("lastModified") or "")[:10], "status": item.get("vulnStatus"),
            "description": description[:1200], "cwe": weaknesses, **score,
            "references": [r["url"] for r in item.get("references", [])[:5]],
            "exploited": item.get("id") in known}


def cves(query) -> dict:
    text = str(query or "").strip()
    if CVE_ID.fullmatch(text):
        data = fetch_json(NVD_URL + urlencode({"cveId": text.upper()}), timeout=25)
        total = data.get("totalResults", 0)
    else:
        if not 2 <= len(text) <= 80:
            raise ValueError("Search for a CVE ID or a product keyword (2–80 characters).")
        first = fetch_json(NVD_URL + urlencode({"keywordSearch": text, "resultsPerPage": 1}), timeout=25)
        total = first.get("totalResults", 0)
        if not total:
            return {"query": text, "total": 0, "items": []}
        data = fetch_json(NVD_URL + urlencode({"keywordSearch": text, "resultsPerPage": 25,
                                               "startIndex": max(0, total - 25)}), timeout=25)
    try:
        known = {v.get("cveID") for v in kev_catalog().get("vulnerabilities", [])}
    except LookupError:
        known = set()
    items = [parse_cve(v["cve"], known) for v in data.get("vulnerabilities", [])]
    items.sort(key=lambda c: c["published"], reverse=True)
    return {"query": text, "total": total, "items": items}


def safe_cves(query) -> dict:
    try:
        return cves(query)
    except HTTPError as error:
        raise LookupError("The NVD rate limit was reached; wait 30 seconds." if error.code in (403, 429, 503)
                          else f"NVD lookup failed ({error.code}).") from error
    except (URLError, OSError) as error:
        raise LookupError(f"NVD lookup failed ({getattr(error, 'reason', error)}).") from error


# ---------------------------------------------------------------- breached passwords (k-anonymity)
def parse_range(text: str) -> dict:
    result = {}
    for line in text.splitlines():
        suffix, _, count = line.strip().partition(":")
        if suffix and count.isdigit() and int(count) > 0:
            result[suffix.upper()] = int(count)
    return result


def pwned_range(prefix) -> dict:
    """Hash suffixes that share a 5-character SHA-1 prefix. The password itself never leaves the browser."""
    prefix = str(prefix or "").upper()
    if not re.fullmatch(r"[0-9A-F]{5}", prefix):
        raise ValueError("Send the first five hex characters of a SHA-1 hash.")
    try:
        text = fetch(f"https://api.pwnedpasswords.com/range/{prefix}", timeout=15,
                     headers={"Add-Padding": "true", "Accept": "text/plain"}).decode("ascii", "ignore")
    except (URLError, OSError) as error:
        raise LookupError(f"Pwned Passwords unavailable ({getattr(error, 'reason', error)}).") from error
    return {"prefix": prefix, "suffixes": parse_range(text)}


# ---------------------------------------------------------------- host lookup (dig, host and whois style)
LOOKUP_TYPES = ("A", "AAAA", "CNAME", "MX", "NS", "TXT", "SOA", "CAA")


def _doh(name: str, rtype: str) -> dict:
    try:
        return fetch_json(DOH_URL + urlencode({"name": name, "type": rtype}), timeout=10,
                          headers={"Accept": "application/dns-json"})
    except (URLError, OSError, ValueError):
        return {"Status": -1}


def ip_info(ip: str) -> dict | None:
    """Network owner and approximate location of a public IP address (ipwho.is)."""
    try:
        data = fetch_json(f"https://ipwho.is/{quote(ip)}", timeout=8)
    except (URLError, OSError, ValueError):
        return None
    if not data.get("success"):
        return None
    connection = data.get("connection") or {}
    return {"country": data.get("country"), "country_code": data.get("country_code"), "region": data.get("region"),
            "city": data.get("city"), "asn": connection.get("asn"), "org": connection.get("org"),
            "isp": connection.get("isp"), "domain": connection.get("domain")}


def host_lookup(target) -> dict:
    """DNS records for a domain, or reverse DNS and network owner for an IP address."""
    host = parse_target(target, allow_ip=True)
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        address = None
    if address is not None:
        answer = _doh(address.reverse_pointer, "PTR")
        if answer.get("Status") == -1:
            raise LookupError("DNS-over-HTTPS lookups failed. Check the network connection.")
        ptr = [item["data"].rstrip(".") for item in answer.get("Answer", []) if item.get("type") == 12]
        return {"query": host, "kind": "ip", "version": address.version, "ptr": ptr,
                "scope": "public" if address.is_global else "private or reserved",
                "network": ip_info(host) if address.is_global else None}
    if not DOMAIN.fullmatch(host):
        raise ValueError("Enter a domain name such as example.com, or an IP address.")
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(lambda rtype: _doh(host, rtype), LOOKUP_TYPES))
    if all(a.get("Status") == -1 for a in answers):
        raise LookupError("DNS-over-HTTPS lookups failed. Check the network connection.")
    if answers[0].get("Status") == 3:
        raise LookupError(f"{host} does not exist (NXDOMAIN).")
    names = {v: k for k, v in RECORD_TYPES.items()}
    records: dict[str, list] = {}
    for rtype, answer in zip(LOOKUP_TYPES, answers):
        for item in answer.get("Answer", []):
            kind = names.get(item.get("type"))
            if kind not in (rtype, "CNAME"):
                continue
            entry = {"name": str(item.get("name", "")).rstrip("."),
                     "value": _txt(item["data"]) if kind == "TXT" else item["data"], "ttl": item.get("TTL")}
            if entry not in records.setdefault(kind, []):
                records[kind].append(entry)
    first = (records.get("A") or records.get("AAAA") or [{}])[0].get("value")
    network = None
    if first:
        try:
            network = ip_info(first) if ipaddress.ip_address(first).is_global else None
        except ValueError:
            network = None
    return {"query": host, "kind": "domain", "records": records, "address": first, "network": network,
            "dnssec": bool(answers[0].get("AD")), "resolver": "Cloudflare DNS over HTTPS"}


# ---------------------------------------------------------------- technology fingerprint (WhatWeb style)
# (name, category, [(where, pattern)]): where is "header:<name>", "cookie", "generator" or "html".
# The first regex group, when present, is the version.
TECH = [
    ("nginx", "Web server", [("header:server", r"\bnginx(?:/([\d.]+))?")]),
    ("Apache HTTP Server", "Web server", [("header:server", r"\bapache(?:/([\d.]+))?")]),
    ("Microsoft IIS", "Web server", [("header:server", r"microsoft-iis(?:/([\d.]+))?")]),
    ("LiteSpeed", "Web server", [("header:server", r"litespeed")]),
    ("Caddy", "Web server", [("header:server", r"\bcaddy")]),
    ("OpenResty", "Web server", [("header:server", r"openresty(?:/([\d.]+))?")]),
    ("Envoy", "Web server", [("header:server", r"\benvoy"), ("header:x-envoy-upstream-service-time", r".")]),
    ("Gunicorn", "Web server", [("header:server", r"gunicorn(?:/([\d.]+))?")]),
    ("Cloudflare", "CDN / WAF", [("header:server", r"cloudflare"), ("header:cf-ray", r".")]),
    ("Akamai", "CDN / WAF", [("header:server", r"akamai"), ("header:x-akamai-transformed", r".")]),
    ("Fastly", "CDN / WAF", [("header:x-fastly-request-id", r"."), ("header:x-served-by", r"\bcache-")]),
    ("Amazon CloudFront", "CDN / WAF", [("header:x-amz-cf-id", r"."), ("header:via", r"cloudfront")]),
    ("Sucuri", "CDN / WAF", [("header:x-sucuri-id", r".")]),
    ("Imperva", "CDN / WAF", [("header:x-iinfo", r"."), ("cookie", r"^incap_ses")]),
    ("Varnish", "Cache", [("header:x-varnish", r"."), ("header:via", r"varnish")]),
    ("Vercel", "Hosting", [("header:x-vercel-id", r"."), ("header:server", r"^vercel")]),
    ("Netlify", "Hosting", [("header:x-nf-request-id", r"."), ("header:server", r"^netlify")]),
    ("GitHub Pages", "Hosting", [("header:server", r"^github\.com")]),
    ("PHP", "Language", [("header:x-powered-by", r"\bphp(?:/([\d.]+))?"), ("cookie", r"^phpsessid$")]),
    ("Java servlet", "Language", [("cookie", r"^jsessionid$")]),
    ("ASP.NET", "Framework", [("header:x-aspnet-version", r"([\d.]+)"), ("header:x-powered-by", r"asp\.net"),
                              ("cookie", r"^asp\.net_sessionid$")]),
    ("Express", "Framework", [("header:x-powered-by", r"^express")]),
    ("Next.js", "Framework", [("header:x-powered-by", r"next\.js"), ("html", r"/_next/static/")]),
    ("Nuxt", "Framework", [("html", r"/_nuxt/|window\.__NUXT__")]),
    ("Django", "Framework", [("html", r"csrfmiddlewaretoken")]),
    ("Ruby on Rails", "Framework", [("html", r"<meta name=\"csrf-param\" content=\"authenticity_token\"")]),
    ("Laravel", "Framework", [("cookie", r"^laravel_session$")]),
    ("WordPress", "CMS", [("generator", r"wordpress ?([\d.]+)?"), ("html", r"/wp-(?:content|includes)/")]),
    ("Drupal", "CMS", [("generator", r"drupal ?(\d+)?"), ("header:x-generator", r"drupal ?(\d+)?"),
                       ("html", r"drupal-settings-json|/sites/default/files/")]),
    ("Joomla", "CMS", [("generator", r"joomla")]),
    ("Ghost", "CMS", [("generator", r"ghost ?([\d.]+)?")]),
    ("Shopify", "E-commerce", [("header:x-shopid", r"."), ("html", r"cdn\.shopify\.com")]),
    ("Squarespace", "Site builder", [("html", r"static1\.squarespace\.com")]),
    ("Wix", "Site builder", [("header:x-wix-request-id", r"."), ("html", r"static\.wixstatic\.com")]),
    ("Webflow", "Site builder", [("html", r"data-wf-site=")]),
    ("Hugo", "Static site", [("generator", r"hugo ?([\d.]+)?")]),
    ("Jekyll", "Static site", [("generator", r"jekyll ?v?([\d.]+)?")]),
    ("React", "JavaScript", [("html", r"data-reactroot|react-dom(?:\.production)?(?:\.min)?\.js")]),
    ("Vue.js", "JavaScript", [("html", r"\bdata-v-[0-9a-f]{6,}|\bvue(?:\.global)?(?:\.min)?\.js")]),
    ("Angular", "JavaScript", [("html", r"ng-version=\"([\d.]+)\"")]),
    ("Svelte", "JavaScript", [("html", r"class=\"[^\"]*\bsvelte-[a-z0-9]+")]),
    ("jQuery", "JavaScript", [("html", r"jquery[.-]?(\d+\.\d+(?:\.\d+)?)?(?:\.slim)?(?:\.min)?\.js")]),
    ("Bootstrap", "UI", [("html", r"bootstrap(?:[.-](\d+\.\d+(?:\.\d+)?))?(?:\.bundle)?(?:\.min)?\.(?:css|js)")]),
    ("Font Awesome", "UI", [("html", r"font-?awesome")]),
    ("Google Fonts", "UI", [("html", r"fonts\.googleapis\.com")]),
    ("Google Analytics", "Analytics", [("html", r"googletagmanager\.com/gtag/js|google-analytics\.com/(?:analytics|ga)\.js")]),
    ("Google Tag Manager", "Analytics", [("html", r"googletagmanager\.com/gtm\.js")]),
    ("Plausible", "Analytics", [("html", r"plausible\.io/js")]),
    ("Matomo", "Analytics", [("html", r"\b(?:matomo|piwik)\.js")]),
    ("Hotjar", "Analytics", [("html", r"static\.hotjar\.com")]),
    ("Segment", "Analytics", [("html", r"cdn\.segment\.com")]),
    ("Meta Pixel", "Advertising", [("html", r"connect\.facebook\.net/[^\"']*/fbevents\.js")]),
    ("HubSpot", "Marketing", [("html", r"js\.hs-scripts\.com|js\.hsforms\.net")]),
    ("Google reCAPTCHA", "Security", [("html", r"google\.com/recaptcha|recaptcha/api\.js")]),
    ("hCaptcha", "Security", [("html", r"hcaptcha\.com/1/api\.js")]),
    ("Cloudflare Turnstile", "Security", [("html", r"challenges\.cloudflare\.com/turnstile")]),
]
_TECH = [(name, category, [(where, re.compile(pattern, re.I)) for where, pattern in rules]) for name, category, rules in TECH]
GENERATOR = re.compile(r"<meta\b(?=[^>]*\bname=[\"']generator[\"'])[^>]*\bcontent=[\"']([^\"']+)", re.I)


def _version_tuple(text: str) -> tuple:
    return tuple(int(part) for part in re.findall(r"\d+", text)[:3])


def detect_technologies(headers: dict, cookies: list[str], html: str) -> dict:
    """Match response headers, cookie names and page source against TECH. Headers are keyed in lower case."""
    generators = GENERATOR.findall(html)
    found = []
    for name, category, rules in _TECH:
        for where, pattern in rules:
            if where.startswith("header:"):
                field = where[7:]
                candidates = [(headers.get(field, ""), f"{field} header")] if field in headers else []
            elif where == "cookie":
                candidates = [(c, f"cookie {c}") for c in cookies]
            elif where == "generator":
                candidates = [(g, f"generator meta “{g}”") for g in generators]
            else:
                candidates = [(html, "page source")]
            match, evidence = next(((m, e) for text, e in candidates if (m := pattern.search(text))), (None, None))
            if match:
                version = next((g for g in match.groups() if g), None)
                found.append({"name": name, "category": category, "version": version, "evidence": evidence})
                break
    findings = []
    disclosed = [f"{k}: {headers[k]}" for k in ("server", "x-powered-by", "x-aspnet-version", "x-generator")
                 if k in headers and re.search(r"\d+\.\d+", headers[k])]
    if disclosed:
        findings.append(finding("low", "Software versions disclosed in headers",
                                "; ".join(disclosed) + ". Version strings help attackers match known vulnerabilities."))
    for tech in found:
        if tech["name"] == "jQuery" and tech["version"] and _version_tuple(tech["version"]) < (3, 5):
            findings.append(finding("medium", f"Outdated jQuery {tech['version']}",
                                    "jQuery before 3.5.0 has known cross-site scripting issues (CVE-2020-11022, CVE-2020-11023)."))
        if tech["category"] == "CMS" and tech["version"] and tech["evidence"].startswith("generator"):
            findings.append(finding("low", f"{tech['name']} version published in the page",
                                    "The generator meta tag reveals the exact version; it can usually be turned off."))
    if not found:
        findings.append(finding("info", "No known technologies recognised",
                                "The site may hide its stack, or render everything with JavaScript."))
    return {"technologies": found, "findings": findings}


def fingerprint(target) -> dict:
    host = parse_target(target, allow_ip=True)
    try:
        page = _open(f"https://{host}/")
    except (URLError, OSError) as error:
        try:
            page = _open(f"http://{host}/")
        except (URLError, OSError) as second:
            raise LookupError(f"{host} did not answer over HTTPS ({getattr(error, 'reason', error)}) "
                              f"or HTTP ({getattr(second, 'reason', second)}).") from second
    headers = {k.lower(): v for k, v in page["headers"].items()}
    cookies = [c.split("=", 1)[0].strip().lower() for c in page["headers"].get_all("set-cookie") or []]
    html = page["body"].decode("utf-8", "replace")
    title = re.search(r"<title[^>]*>(.*?)</title>", html, re.I | re.S)
    result = detect_technologies(headers, cookies, html)
    result.update(host=host, url=page["url"], status=page["status"], ms=page["ms"], bytes=len(page["body"]),
                  title=htmllib.unescape(re.sub(r"\s+", " ", title.group(1))).strip()[:200] if title else None,
                  headers=[{"name": k, "value": v[:300]} for k, v in list(page["headers"].items())[:50]])
    return result


# ---------------------------------------------------------------- Wayback Machine history (OSINT)
CDX_URL = "https://web.archive.org/cdx/search/cdx?"
FILE_KINDS = {"document": ("pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", "rtf", "txt"),
              "data": ("json", "xml", "csv", "rss", "atom", "yaml", "yml"), "script": ("js", "css", "map"),
              "archive": ("zip", "gz", "tgz", "tar", "rar", "7z"),
              "image": ("png", "jpg", "jpeg", "gif", "svg", "webp", "ico"), "media": ("mp3", "mp4", "webm", "mov", "wav")}


def _file_kind(url: str, mimetype: str) -> str:
    extension = urlsplit(url).path.rsplit("/", 1)[-1].rpartition(".")[2].lower()
    for kind, extensions in FILE_KINDS.items():
        if extension in extensions:
            return kind
    if mimetype.startswith("text/html") or extension in ("", "html", "htm", "php", "asp", "aspx", "jsp"):
        return "page"
    return "other"


def _stamp(ts: str) -> str:
    return f"{ts[:4]}-{ts[4:6]}-{ts[6:8]}" if len(ts) >= 8 else ts


def summarize_wayback(host: str, timeline: list, urls: list | None) -> dict:
    """Summarise CDX rows: timeline rows are [timestamp, status]; URL rows [timestamp, original, mimetype, status]."""
    stamps = sorted(row[0] for row in timeline if row and str(row[0]).isdigit())
    years: dict[str, int] = {}
    for ts in stamps:
        years[ts[:4]] = years.get(ts[:4], 0) + 1
    result = {"host": host, "captures": len(stamps), "years": [{"year": y, "days": n} for y, n in sorted(years.items())],
              "first": _stamp(stamps[0]) if stamps else None, "last": _stamp(stamps[-1]) if stamps else None,
              "first_link": f"https://web.archive.org/web/{stamps[0]}/{host}/" if stamps else None,
              "last_link": f"https://web.archive.org/web/{stamps[-1]}/{host}/" if stamps else None,
              "urls": None, "kinds": {}, "hosts": []}
    if urls is not None:
        entries, kinds, hosts = [], {}, {}
        for row in urls:
            if len(row) < 4 or not str(row[0]).isdigit():
                continue
            ts, original, mimetype, status = row[:4]
            kind = _file_kind(original, mimetype)
            kinds[kind] = kinds.get(kind, 0) + 1
            name = (urlsplit(original if "://" in original else "http://" + original).hostname or "").lower()
            if name:
                hosts[name] = hosts.get(name, 0) + 1
            entries.append({"url": original, "first": _stamp(ts), "kind": kind, "status": status, "mimetype": mimetype,
                            "link": f"https://web.archive.org/web/{ts}/{original}"})
        result.update(urls=entries, kinds=dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
                      hosts=[{"host": h, "urls": n} for h, n in sorted(hosts.items(), key=lambda kv: -kv[1])[:40]])
    return result


def wayback(target) -> dict:
    host = parse_target(target)

    def cdx(params):
        error = None
        for attempt in range(2):  # the archive's response time varies widely, so retry once
            try:
                rows = fetch_json(CDX_URL + urlencode({"output": "json", **params}), timeout=40, limit=30_000_000)
                return rows[1:] if rows else []  # the first row names the fields
            except (URLError, OSError, ValueError) as failure:
                error = failure
                time.sleep(1.5)
        return error

    # One query at a time: the archive throttles parallel requests from the same client.
    timeline = cdx({"url": host + "/", "fl": "timestamp,statuscode", "collapse": "timestamp:8", "limit": "20000"})
    urls = cdx({"url": host, "matchType": "domain", "fl": "timestamp,original,mimetype,statuscode", "collapse": "urlkey",
                "limit": "2000"})
    if isinstance(timeline, Exception) and isinstance(urls, Exception):
        raise LookupError(f"The Wayback Machine is unavailable ({getattr(timeline, 'reason', timeline)}). Try again shortly.")
    result = summarize_wayback(host, [] if isinstance(timeline, Exception) else timeline,
                               None if isinstance(urls, Exception) else urls)
    if isinstance(urls, Exception):
        result["partial"] = "The archived URL list timed out; large domains can take several tries."
    elif isinstance(timeline, Exception):
        result["partial"] = "The capture timeline timed out; try again for the yearly chart."
    return result


# ---------------------------------------------------------------- dispatch
TOOLS = {
    "headers": lambda d: audit_headers(d["target"]),
    "tls": lambda d: tls_certificate(d["target"], d.get("port", 443)),
    "dns": lambda d: dns_records(d["target"]),
    "rdap": lambda d: registration(d["target"]),
    "subdomains": lambda d: subdomains(d["target"]),
    "ports": lambda d: port_check(d["target"], d.get("authorized")),
    "cve": lambda d: safe_cves(d["query"]),
    "kev": lambda d: exploited(str(d.get("query", ""))),
    "pwned": lambda d: pwned_range(d["prefix"]),
    "lookup": lambda d: host_lookup(d["target"]),
    "fingerprint": lambda d: fingerprint(d["target"]),
    "wayback": lambda d: wayback(d["target"]),
}


def run(data: dict) -> dict:
    """Run one tool. Raises ValueError/KeyError/PermissionError for bad input, LookupError when a source fails."""
    tool = TOOLS.get(data.get("tool"))
    if tool is None:
        raise ValueError("Unknown tool.")
    result = tool(data)
    if "findings" in result:
        result["findings"].sort(key=lambda f: SEVERITY_ORDER.get(f["severity"], 9))
    return result
