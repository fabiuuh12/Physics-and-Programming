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
