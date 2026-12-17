"""Offline checks for the ORBIT console's security toolkit (no network access)."""
from datetime import date
from email.message import Message
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/cybertools/web"))
from dashboard import security  # noqa: E402


def headers(**values):
    message = Message()
    for key, value in values.items():
        message[key.replace("_", "-")] = value
    return message


def titles(result):
    return [f["title"] for f in result["findings"]]


def test_targets_are_reduced_to_host_names():
    assert security.parse_target("https://Example.COM/login?x=1") == "example.com"
    assert security.parse_target("user@mail.example.org:8443/path") == "mail.example.org"
    assert security.parse_target("192.168.1.10", allow_ip=True) == "192.168.1.10"
    assert security.parse_target("router", allow_ip=True) == "router"
    for bad in ("", "not a host", "localhost", "192.168.1.10", "exa_mple.com"):
        with pytest.raises(ValueError):
            security.parse_target(bad)


def test_a_hardened_site_scores_full_marks():
    result = security.grade_headers(headers(
        Strict_Transport_Security="max-age=63072000; includeSubDomains; preload",
        Content_Security_Policy="default-src 'self'; frame-ancestors 'none'",
        X_Content_Type_Options="nosniff", Referrer_Policy="no-referrer",
        Permissions_Policy="camera=()", Cross_Origin_Opener_Policy="same-origin"),
        "https://secure.example/", ["sid=1; Secure; HttpOnly; SameSite=Lax"])
    assert result["score"] == 100 and result["grade"] == "A+"
    assert result["findings"] == []
    frame = next(c for c in result["checks"] if c["header"] == "X-Frame-Options")
    assert frame["status"] == "pass" and "frame-ancestors" in frame["note"]


def test_weak_and_missing_headers_become_findings():
    result = security.grade_headers(headers(
        Strict_Transport_Security="max-age=600", Content_Security_Policy="script-src 'self' 'unsafe-inline'",
        Server="Apache/2.4.49 (Unix)", X_Powered_By="PHP/7.4.3"),
        "http://plain.example/", ["session=abc; Path=/"])
    assert not result["https"]
    found = titles(result)
    assert "Page is served over plain HTTP" in found
    assert "Weak Strict-Transport-Security" in found and "Weak Content-Security-Policy" in found
    assert "Missing X-Frame-Options" in found
    assert "server header reveals software versions" in found
    assert "x-powered-by header reveals software versions" in found
    assert any(t.startswith("Cookie session lacks HttpOnly, SameSite") for t in found)
    assert result["score"] < 40 and result["grade"] in ("D", "F")


def test_email_security_reads_spf_and_dmarc_policies():
    strict = security.email_security(["v=spf1 include:_spf.example -all", "other"], ["v=DMARC1; p=reject; rua=mailto:d@example"], True)
    assert strict["score"] == 70 and strict["findings"] == []
    assert strict["spf"]["policy"] == "fail (strict)" and strict["dmarc"]["reports"]
    open_relay = security.email_security(["v=spf1 +all"], ["v=DMARC1; p=none"], True)
    assert "SPF allows any sender" in titles(open_relay)
    assert "DMARC policy is p=none" in titles(open_relay)
    missing = security.email_security([], [], False)
    assert {"No SPF record", "No DMARC record"} <= set(titles(missing))


def test_certificate_summary_flags_expiry_and_old_protocols():
    cert = {"subject": ((("commonName", "site.example"),),), "issuer": ((("commonName", "Example CA"),),),
            "subjectAltName": (("DNS", "site.example"), ("DNS", "www.site.example")),
            "notBefore": "Jan  1 00:00:00 2026 GMT", "notAfter": "Mar  1 00:00:00 2026 GMT", "serialNumber": "01"}
    now = security.ssl.cert_time_to_seconds("Feb 20 00:00:00 2026 GMT")
    result = security.summarize_certificate(cert, "TLSv1.1", True, now=now)
    assert result["days_left"] == 9 and result["names"] == ["site.example", "www.site.example"]
    assert {"Certificate expires within two weeks", "Outdated protocol TLSv1.1"} <= set(titles(result))
    expired = security.summarize_certificate(cert, "TLSv1.3", False, now=now + 30 * 86400)
    assert expired["score"] == 0 and "Certificate has expired" in titles(expired)


def test_rdap_summary_flags_new_domains():
    data = {"ldhName": "NEW-SHOP.EXAMPLE", "status": ["active"],
            "events": [{"eventAction": "registration", "eventDate": "2026-12-01T10:00:00Z"},
                       {"eventAction": "expiration", "eventDate": "2027-12-01T10:00:00Z"}],
            "entities": [{"roles": ["registrar"], "vcardArray": ["vcard", [["fn", {}, "text", "Example Registrar"]]],
                          "entities": [{"roles": ["abuse"], "vcardArray": ["vcard", [["email", {}, "text", "abuse@registrar.example"]]]}]}],
            "nameservers": [{"ldhName": "NS1.EXAMPLE"}]}
    result = security.summarize_rdap(data, today=date(2026, 12, 16))
    assert result["domain"] == "new-shop.example" and result["registrar"] == "Example Registrar"
    assert result["abuse"] == "abuse@registrar.example" and result["age_days"] == 15
    assert "Domain registered 15 days ago" in titles(result) and "No transfer lock" in titles(result)


def test_certificate_log_names_are_merged_per_host():
    rows = [{"name_value": "*.shop.example\nshop.example", "not_before": "2025-01-01T00:00:00", "not_after": "2025-04-01T00:00:00"},
            {"name_value": "api.shop.example", "not_before": "2026-01-01T00:00:00", "not_after": "2026-04-01T00:00:00"},
            {"dns_names": ["api.shop.example", "evil-shop.example"], "not_before": "2026-02-01", "not_after": "2026-05-01"}]
    names = security.collect_names(rows, "shop.example")
    assert set(names) == {"shop.example", "api.shop.example"}
    assert names["shop.example"]["wildcard"] and names["shop.example"]["certs"] == 2
    assert names["api.shop.example"] | {} == {"name": "api.shop.example", "certs": 2, "wildcard": False,
                                              "first": "2026-01-01", "last": "2026-05-01"}


def test_kev_summary_counts_recent_additions_and_filters():
    data = {"catalogVersion": "1", "dateReleased": "2026-12-16T00:00:00Z", "vulnerabilities": [
        {"cveID": "CVE-2026-0001", "vendorProject": "Acme", "product": "Router", "dateAdded": "2026-12-15", "knownRansomwareCampaignUse": "Known"},
        {"cveID": "CVE-2026-0002", "vendorProject": "Globex", "product": "VPN", "dateAdded": "2026-12-01"},
        {"cveID": "CVE-2020-0003", "vendorProject": "Acme", "product": "Mail", "dateAdded": "2021-11-03"}]}
    result = security.summarize_kev(data, today=date(2026, 12, 16))
    assert (result["total"], result["added_7d"], result["added_30d"], result["level"]) == (3, 1, 2, "low")
    assert [v["cveID"] for v in result["items"]] == ["CVE-2026-0001", "CVE-2026-0002", "CVE-2020-0003"]
    assert [v["cveID"] for v in security.summarize_kev(data, "acme", date(2026, 12, 16))["items"]] == ["CVE-2026-0001", "CVE-2020-0003"]


def test_cve_records_take_the_newest_cvss_metric():
    item = {"id": "CVE-2021-44228", "published": "2021-12-10T10:15:09", "vulnStatus": "Analyzed",
            "descriptions": [{"lang": "es", "value": "x"}, {"lang": "en", "value": "Log4j JNDI injection"}],
            "metrics": {"cvssMetricV2": [{"cvssData": {"baseScore": 9.3, "version": "2.0"}, "baseSeverity": "HIGH"}],
                        "cvssMetricV31": [{"cvssData": {"baseScore": 10.0, "baseSeverity": "CRITICAL", "version": "3.1", "vectorString": "CVSS:3.1/AV:N"}}]},
            "weaknesses": [{"description": [{"value": "CWE-502"}, {"value": "NVD-CWE-Other"}]}],
            "references": [{"url": "https://logging.apache.org/"}]}
    cve = security.parse_cve(item, {"CVE-2021-44228"})
    assert (cve["score"], cve["severity"], cve["version"]) == (10.0, "critical", "3.1")
    assert cve["description"] == "Log4j JNDI injection" and cve["cwe"] == ["CWE-502"] and cve["exploited"]


def test_breach_ranges_drop_padding_rows():
    text = "0018A45C4D1DEF81644B54AB7F969B88D65:3\r\n00D4F6E8FA6EECAD2A3AA415EEC418D38EC:0\r\nbad line\n"
    assert security.parse_range(text) == {"0018A45C4D1DEF81644B54AB7F969B88D65": 3}
    with pytest.raises(ValueError):
        security.pwned_range("password")


def test_port_check_needs_explicit_authorisation_and_tools_are_validated():
    with pytest.raises(PermissionError):
        security.run({"tool": "ports", "target": "127.0.0.1"})
    with pytest.raises(PermissionError):
        security.run({"tool": "ports", "target": "127.0.0.1", "authorized": "yes"})
    with pytest.raises(ValueError):
        security.run({"tool": "shell", "target": "x"})
    with pytest.raises(ValueError):
        security.run({"tool": "cve", "query": "x"})


def test_port_check_reports_an_open_local_port(monkeypatch):
    import socket
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    monkeypatch.setattr(security, "COMMON_PORTS", {port: "Test service"})
    try:
        result = security.port_check("127.0.0.1", True)
    finally:
        listener.close()
    assert result["open"] == 1 and result["ports"][0]["state"] == "open"


def test_technology_signatures_find_versions_and_risks():
    html = ('<html><head><meta name="generator" content="WordPress 6.4.2"><title>x</title>'
            '<script src="/wp-includes/js/jquery/jquery-1.12.4.min.js"></script>'
            '<script async src="https://www.googletagmanager.com/gtag/js?id=G-1"></script></head></html>')
    result = security.detect_technologies({"server": "nginx/1.18.0", "x-powered-by": "PHP/7.4.3", "cf-ray": "abc"},
                                          ["phpsessid"], html)
    found = {t["name"]: t["version"] for t in result["technologies"]}
    assert found["nginx"] == "1.18.0" and found["PHP"] == "7.4.3" and found["WordPress"] == "6.4.2"
    assert found["jQuery"] == "1.12.4" and "Google Analytics" in found and "Cloudflare" in found
    assert {"Software versions disclosed in headers", "Outdated jQuery 1.12.4",
            "WordPress version published in the page"} <= set(titles(result))


def test_an_unrecognised_site_gets_an_info_finding():
    result = security.detect_technologies({"server": "custom"}, [], "<html><body>hello</body></html>")
    assert result["technologies"] == [] and titles(result) == ["No known technologies recognised"]


def test_wayback_rows_are_grouped_by_year_kind_and_host():
    timeline = [["20190101000000", "200"], ["20190502000000", "200"], ["20240101000000", "301"]]
    urls = [["20190101000000", "https://example.com/", "text/html", "200"],
            ["20200101000000", "http://old.example.com/report.pdf", "application/pdf", "200"],
            ["20210101000000", "https://example.com/app.js", "application/javascript", "200"]]
    result = security.summarize_wayback("example.com", timeline, urls)
    assert result["captures"] == 3 and result["first"] == "2019-01-01" and result["last"] == "2024-01-01"
    assert result["years"] == [{"year": "2019", "days": 2}, {"year": "2024", "days": 1}]
    assert result["kinds"] == {"page": 1, "document": 1, "script": 1}
    assert {h["host"] for h in result["hosts"]} == {"example.com", "old.example.com"}
    assert result["urls"][1]["link"] == "https://web.archive.org/web/20200101000000/http://old.example.com/report.pdf"
    assert security.summarize_wayback("example.com", [], None)["urls"] is None


def test_host_lookup_reads_records_and_reverse_dns(monkeypatch):
    answers = {("example.com", "A"): [{"name": "example.com.", "type": 1, "TTL": 60, "data": "93.184.216.34"}],
               ("example.com", "MX"): [{"name": "example.com.", "type": 15, "TTL": 300, "data": "10 mail.example.com."}],
               ("34.216.184.93.in-addr.arpa", "PTR"): [{"name": "34.216.184.93.in-addr.arpa.", "type": 12, "data": "edge.example.net."}]}
    monkeypatch.setattr(security, "_doh", lambda name, rtype: {"Status": 0, "Answer": answers.get((name, rtype), [])})
    monkeypatch.setattr(security, "ip_info", lambda ip: {"asn": 15133, "org": "Edgecast"})
    domain = security.run({"tool": "lookup", "target": "https://example.com/path"})
    assert domain["address"] == "93.184.216.34" and domain["network"]["asn"] == 15133
    assert domain["records"]["MX"][0] == {"name": "example.com", "value": "10 mail.example.com.", "ttl": 300}
    ip = security.run({"tool": "lookup", "target": "93.184.216.34"})
    assert ip["kind"] == "ip" and ip["ptr"] == ["edge.example.net"] and ip["scope"] == "public"
    private = security.host_lookup("192.168.1.1")
    assert private["scope"] == "private or reserved" and private["network"] is None


from dashboard import footprint  # noqa: E402


def test_footprint_follows_the_whatsmyname_detection_rules():
    raw = {"name": "Example", "uri_check": "https://e.test/{account}", "e_code": 200, "e_string": "profile-header",
           "m_code": 404, "m_string": "Not found", "cat": "social", "known": ["realuser"]}
    data = {"sites": [raw, {**raw, "name": "Adult", "cat": "xx NSFW xx"}, {**raw, "name": "Date", "cat": "dating"},
                      {**raw, "name": "Off", "valid": False}]}
    sites = footprint.from_wmn(data)
    assert [s["name"] for s in sites] == ["Example"]
    site = sites[0]
    assert site["url"] == "https://e.test/{u}" and site["source"] == "WhatsMyName" and site["known"] == ["realuser"]
    assert footprint.classify(site, 200, "<div class=profile-header>") == "found"
    assert footprint.classify(site, 404, "Not found") == "free"
    assert footprint.classify(site, 200, "captcha") == "unknown"
    assert footprint.classify(site, 403, "blocked") == "unknown"


def test_footprint_reads_sherlock_and_maigret_lists_and_merges_by_host():
    sherlock = footprint.from_sherlock({
        "$schema": "x",
        "Code": {"url": "https://code.test/{}", "errorType": "status_code", "username_claimed": "alice"},
        "Talk": {"url": "https://talk.test/u/{}", "errorType": "message", "errorMsg": "No such user"},
        "Moved": {"url": "https://moved.test/{}", "errorType": "response_url", "errorUrl": "https://moved.test/404"},
        "Spicy": {"url": "https://spicy.test/{}", "errorType": "status_code", "isNSFW": True},
    })
    assert [s["name"] for s in sherlock] == ["Code", "Talk", "Moved"]
    code, talk, moved = sherlock
    assert footprint.classify(code, 200, "") == "found" and footprint.classify(code, 404, "") == "free"
    assert footprint.classify(code, 429, "") == "unknown"
    assert footprint.classify(talk, 200, "No such user here") == "free" and footprint.classify(talk, 200, "hi") == "found"
    assert footprint.classify(moved, 200, "", "https://moved.test/404", "https://moved.test/bob") == "free"
    assert footprint.classify(moved, 200, "", "https://moved.test/bob", "https://moved.test/bob") == "found"
    maigret = footprint.from_maigret({"sites": {
        "Low": {"url": "{urlMain}/@{username}", "urlMain": "https://low.test", "checkType": "message", "alexaRank": 900,
                "presenseStrs": ["profile"], "absenceStrs": ["missing"], "usernameClaimed": "bob", "tags": ["coding"]},
        "Top": {"url": "https://top.test/{username}", "checkType": "status_code", "alexaRank": 5},
        "Dup": {"url": "https://code.test/{username}", "checkType": "status_code", "alexaRank": 50},
        "Off": {"url": "https://off.test/{username}", "checkType": "status_code", "alexaRank": 1, "disabled": True},
        "Unranked": {"url": "https://nr.test/{username}", "checkType": "status_code"},
        "Adult": {"url": "https://a.test/{username}", "checkType": "status_code", "alexaRank": 2, "tags": ["porn"]},
    }})
    assert [s["name"] for s in maigret] == ["Top", "Dup", "Low"]           # ranked, disabled/unranked/adult dropped
    low = maigret[-1]
    assert low["url"] == "https://low.test/@{u}" and low["cat"] == "coding" and low["known"] == ["bob"]
    assert footprint.classify(low, 200, "a profile") == "found" and footprint.classify(low, 200, "missing") == "free"
    merged = footprint.merge(sherlock, maigret)
    assert [s["name"] for s in merged] == ["Code", "Talk", "Moved", "Top", "Low"]   # Dup shares code.test


def test_footprint_validates_usernames_and_builds_lookalikes():
    assert footprint.validate("@jane_doe") == "jane_doe"
    for bad in ("", "has space", "a" * 41, "semi;colon"):
        with pytest.raises(ValueError):
            footprint.validate(bad)
    variants = footprint.lookalikes("orbit")
    assert "0rbit" in variants and "orbit_" in variants and "orb1t" in variants and "orbitofficial" in variants
    assert "orbit" not in variants and len(variants) == len(set(variants)) <= 12
    assert footprint.privacy_link("GitHub (User)") == "https://github.com/settings/admin"
    assert footprint.privacy_link("Gitea") is None


def test_footprint_distrusts_free_answers_from_sites_that_miss_known_accounts(monkeypatch):
    site = footprint.from_wmn({"sites": [{"name": "Walled", "uri_check": "https://w.test/{account}", "e_code": 200,
                                          "e_string": "profile", "m_code": 200, "m_string": "login",
                                          "known": ["realuser"], "cat": "social"}]})[0]
    monkeypatch.setattr(footprint, "_calibration", {})
    monkeypatch.setattr(footprint, "check_site", lambda s, name, timeout=8: {"site": s["name"], "state": "free"})
    assert footprint.checked(site, "someone")["state"] == "unknown"      # login wall: even realuser looks free
    monkeypatch.setattr(footprint, "_calibration", {})
    monkeypatch.setattr(footprint, "check_site",
                        lambda s, name, timeout=8: {"site": s["name"], "state": "found" if name == "realuser" else "free"})
    assert footprint.checked(site, "someone")["state"] == "free"


def test_footprint_distrusts_sites_that_report_every_name_as_taken(monkeypatch):
    site = footprint.from_sherlock({"Echo": {"url": "https://echo.test/{}", "errorType": "status_code"}})[0]
    monkeypatch.setattr(footprint, "_calibration", {})
    monkeypatch.setattr(footprint, "check_site", lambda s, name, timeout=8: {"site": s["name"], "state": "found"})
    assert footprint.checked(site, "someone")["state"] == "unknown"      # a random name is "found" too
    monkeypatch.setattr(footprint, "_calibration", {})
    monkeypatch.setattr(footprint, "check_site",
                        lambda s, name, timeout=8: {"site": s["name"], "state": "free" if name.startswith("zq") else "found"})
    assert footprint.checked(site, "someone")["state"] == "found"


def test_tls_context_prefers_certifi_when_python_has_no_ca_bundle(monkeypatch):
    certifi = pytest.importorskip("certifi")
    import ssl
    paths = ssl.get_default_verify_paths()
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths._replace(cafile=None))
    assert security._ca_file() == certifi.where()
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths._replace(cafile="/some/bundle.pem"))
    assert security._ca_file() is None
