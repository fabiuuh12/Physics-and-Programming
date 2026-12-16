"""Offline checks for the Web Crawler's HTML parsing."""
import importlib.util
from pathlib import Path
import sys

PATH = Path(__file__).resolve().parents[1] / "src/cybertools/web/Web Crawler.py"
spec = importlib.util.spec_from_file_location("web_crawler_under_test", PATH)
crawler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(crawler)


def test_svg_icon_titles_do_not_join_the_page_title():
    page = crawler.Page()
    page.feed('<html><head><title>Aeronautics</title></head><body>'
              '<a href="/x"><svg><title>Facebook logo</title><path/></svg></a>'
              '<script>var hidden = 1;</script><p>Aircraft research</p></body></html>')
    page.close()
    assert " ".join(page.title).strip() == "Aeronautics"
    assert page.links == ["/x"]
    assert "hidden" not in " ".join(page.words)
    assert "Aircraft research" in " ".join(page.words)


WEB = PATH.parent
sys.path.insert(0, str(WEB))
from dashboard.entities import extract  # noqa: E402
from dashboard import server  # noqa: E402


def test_entities_are_extracted_from_text_and_links():
    page = {
        "url": "https://lab.example/about",
        "title": "About", "matches": ["propulsion"],
        "text": "Write to press@lab.example or call +1 555 010 2026. Mirror at 203.0.113.42. "
                "Shares trade as $LABX (NASDAQ: LABX). Build 1.2.3.4.5 and logo@2x.png are not entities.",
        "links": ["mailto:jobs@lab.example?subject=hi", "tel:+15550100000", "https://x.com/lab_example",
                  "https://youtube.com/@lab_example", "https://x.com/intent/tweet", "https://partner.example/news",
                  "https://lab.example/report.pdf", "https://lab.example/next", "javascript:alert(1)"],
    }
    found = {(e["type"], e["value"]) for e in extract(page)}
    assert {("keyword", "propulsion"), ("email", "press@lab.example"), ("email", "jobs@lab.example"),
            ("phone", "+15550100000"), ("phone", "+1 555 010 2026"), ("ip", "203.0.113.42"),
            ("ticker", "LABX"), ("account", "X @lab_example"), ("account", "YouTube @lab_example"),
            ("domain", "partner.example"), ("document", "report.pdf")} <= found
    assert not any(kind == "domain" and value in {"lab.example", "x.com"} for kind, value in found)
    assert not any(value.startswith("X @intent") for _, value in found)
    assert ("email", "logo@2x.png") not in found
    assert not any(kind == "ip" and value.startswith("1.2.3") for kind, value in found)


def test_dashboard_stream_adds_entity_events_and_hides_raw_links():
    events = []
    forward = server.with_entities(events.append)
    forward({"kind": "found", "url": "https://a.example/", "parent": None})
    forward({"kind": "page", "url": "https://a.example/", "title": "A", "text": "", "matches": [],
             "metadata": {}, "links": ["https://b.example/"]})
    assert [e["kind"] for e in events] == ["found", "page", "entity"]
    assert "links" not in events[1]
    assert events[2] == {"kind": "entity", "source": "https://a.example/", "type": "domain",
                         "value": "b.example", "url": "https://b.example/"}


def test_market_endpoint_rejects_bad_symbol_lists():
    import pytest
    for symbols in ([], ["AAPL"] * 0, ["<script>"], [f"S{i}" for i in range(9)]):
        with pytest.raises(ValueError):
            server.market(symbols)


def test_geolocate_validates_hosts_and_skips_private_addresses(monkeypatch):
    import pytest
    for hosts in ([], ["bad host!"], [f"h{i}.example" for i in range(41)]):
        with pytest.raises(ValueError):
            server.geolocate(hosts)
    monkeypatch.setattr(server.socket, "getaddrinfo", lambda host, *a, **k: [(None, None, None, None, ("127.0.0.1", 443))])
    monkeypatch.setattr(server, "locate_ip", lambda ip: pytest.fail("private addresses must not be looked up"))
    assert server.geolocate(["intranet.example"]) == [{"host": "intranet.example", "ip": "127.0.0.1", "error": "private or local address"}]
