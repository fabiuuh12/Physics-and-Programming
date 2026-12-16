"""Pull entities (emails, domains, accounts, tickers, documents, IPs, phones) out of crawled pages."""
import ipaddress
import re
from urllib.parse import unquote, urlsplit

EMAIL = re.compile(r"(?<![\w.+-])[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,24}(?![\w-])")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\.?\d)")
PHONE = re.compile(r"(?<![\w+])\+\d{1,3}[\s.-]?\(?\d{1,4}\)?(?:[\s.-]?\d{2,4}){2,4}(?!\w)")
CASHTAG = re.compile(r"(?<![\w$])\$([A-Z]{1,5})(?![A-Za-z0-9])")
LISTING = re.compile(r"\b(?:NYSE|NASDAQ|Nasdaq|NYSE American|AMEX|TSX|LSE|OTC)\s*:\s*([A-Z]{1,5}(?:\.[A-Z])?)\b")
DOCUMENT = re.compile(r"\.(pdf|docx?|xlsx?|pptx?|csv|txt|zip)$", re.IGNORECASE)
IMAGE_SUFFIX = re.compile(r"\.(png|jpe?g|gif|svg|webp|ico)$", re.IGNORECASE)
SOCIAL = {
    "twitter.com": "X", "x.com": "X", "instagram.com": "Instagram", "facebook.com": "Facebook",
    "linkedin.com": "LinkedIn", "github.com": "GitHub", "youtube.com": "YouTube", "tiktok.com": "TikTok",
    "reddit.com": "Reddit", "threads.net": "Threads", "bsky.app": "Bluesky", "t.me": "Telegram",
    "medium.com": "Medium", "pinterest.com": "Pinterest", "discord.gg": "Discord",
}
SOCIAL_SKIP = {"share", "sharer", "sharer.php", "intent", "home", "login", "signup", "help", "about",
               "privacy", "legal", "terms", "policies", "hashtag", "search", "explore", "watch", "embed"}
PER_TYPE = 40  # cap per page and type, so link-heavy pages do not flood the graph


def host(url):
    name = (urlsplit(url).hostname or "").lower()
    return name.removeprefix("www.")


def social_network(url):
    name = host(url)
    return SOCIAL.get(name) or next((n for d, n in SOCIAL.items() if name.endswith("." + d)), None)


def social_account(url):
    """Return (network, handle) for a profile link such as https://x.com/nasa, else None."""
    parts = urlsplit(url)
    network = social_network(url)
    if not network:
        return None
    segments = [unquote(s) for s in parts.path.split("/") if s]
    if network == "LinkedIn":
        segments = segments[1:2] if segments[:1] and segments[0] in {"in", "company", "school"} else []
    elif network == "YouTube" and segments and segments[0] in {"c", "channel", "user"}:
        segments = segments[1:2]
    elif network == "Reddit":
        segments = segments[1:2] if segments[:1] and segments[0] in {"r", "u", "user"} else []
    if not segments or segments[0].lower() in SOCIAL_SKIP or not re.fullmatch(r"@?[\w.-]{1,60}", segments[0]):
        return None
    return network, "@" + segments[0].lstrip("@")


def valid_ip(text):
    try:
        address = ipaddress.ip_address(text)
    except ValueError:
        return False
    return not (address.is_unspecified or address.is_loopback or text.startswith("0."))


def extract(page):
    """Entities from one crawler "page" event: dicts with type, value, and an optional url and detail."""
    found, seen = [], set()
    counts = {}

    def add(kind, value, url=None, detail=None):
        key = (kind, value.lower())
        if key in seen or counts.get(kind, 0) >= PER_TYPE:
            return
        seen.add(key)
        counts[kind] = counts.get(kind, 0) + 1
        entity = {"type": kind, "value": value}
        if url:
            entity["url"] = url
        if detail:
            entity["detail"] = detail
        found.append(entity)

    text = page.get("title", "") + " " + page.get("text", "")
    own = host(page["url"])
    for word in page.get("matches") or []:
        add("keyword", word)
    for link in page.get("links") or []:
        scheme = urlsplit(link).scheme.lower()
        if scheme == "mailto":
            address = unquote(link[7:].split("?")[0]).strip()
            if EMAIL.fullmatch(address):
                add("email", address.lower())
            continue
        if scheme == "tel":
            add("phone", unquote(link[4:]).strip())
            continue
        if scheme not in {"http", "https"}:
            continue
        account = social_account(link)
        if account:
            add("account", f"{account[0]} {account[1]}", link, account[0])
        elif DOCUMENT.search(urlsplit(link).path):
            add("document", unquote(urlsplit(link).path.rsplit("/", 1)[-1]), link, host(link))
        name = host(link)
        if name and name != own and not social_network(link):
            add("domain", name, f"{urlsplit(link).scheme}://{urlsplit(link).netloc}/")
    for match in EMAIL.finditer(text):
        if not IMAGE_SUFFIX.search(match.group()):
            add("email", match.group().lower())
    for match in PHONE.finditer(text):
        add("phone", " ".join(match.group().split()))
    for match in IPV4.finditer(text):
        if valid_ip(match.group()):
            add("ip", match.group())
    for match in CASHTAG.finditer(text):
        add("ticker", match.group(1))
    for match in LISTING.finditer(text):
        add("ticker", match.group(1), detail=match.group().split(":")[0].strip())
    return found
