"""Offline checks for the market scout's parsing, indicators and mention search."""
import pytest

from trading import market_scout as scout


def chart(closes, volume=100):
    n = len(closes)
    return {"chart": {"error": None, "result": [{
        "meta": {"regularMarketPrice": closes[-1], "chartPreviousClose": 100.0, "currency": "USD"},
        "timestamp": [1_800_000_000 + 300 * i for i in range(n)],
        "indicators": {"quote": [{"close": closes, "high": [c + 1 for c in closes],
                                  "low": [c - 1 for c in closes], "volume": [volume] * n}]},
    }]}}


def test_rising_chart_reports_uptrend_and_vwap():
    closes = [100 + i * 0.5 for i in range(30)]
    summary = scout.parse_chart(chart(closes))
    assert summary["trend"] == "up"
    assert summary["rsi"] == 100.0
    assert summary["change_pct"] == pytest.approx((closes[-1] / 100 - 1) * 100, abs=1e-3)
    assert summary["vwap"] == pytest.approx(sum(closes) / len(closes))
    assert summary["bars"] == 30


def test_missing_bars_are_skipped_and_short_history_has_no_trend():
    data = chart([101.0, 102.0, 103.0])
    data["chart"]["result"][0]["indicators"]["quote"][0]["close"][1] = None
    summary = scout.parse_chart(data)
    assert summary["bars"] == 2 and summary["trend"] is None and summary["rsi"] is None


def test_chart_error_is_raised():
    with pytest.raises(ValueError, match="No data"):
        scout.parse_chart({"chart": {"result": None, "error": {"description": "No data found"}}})


def test_headline_sentiment_and_rss_parsing():
    assert scout.sentiment("Shares surge after earnings beat") == 1.0
    assert scout.sentiment("Stock plunges on fraud probe") == -1.0
    assert scout.sentiment("Company holds annual meeting") == 0.0
    rss = """<rss><channel>
      <item><title>ACME beats estimates</title><link>https://x/1</link><pubDate>Wed</pubDate></item>
      <item><title>ACME faces lawsuit</title><link>https://x/2</link></item>
      <item><title></title></item>
    </channel></rss>"""
    items = scout.parse_news(rss)
    assert [i["score"] for i in items] == [1.0, -1.0]
    assert items[0]["link"] == "https://x/1"


def test_mentions_match_whole_words_and_cashtags_only():
    pages = [
        {"url": "https://a", "title": "Why $NVDA rallies", "text": "NVDA strong. NVDAX is another fund."},
        {"url": "https://b", "title": "Markets", "text": "Nothing here about AMDOCS."},
    ]
    found = scout.find_mentions(pages, ["NVDA", "AMD"])
    assert found["NVDA"]["count"] == 2
    assert [p["url"] for p in found["NVDA"]["pages"]] == ["https://a"]
    assert found["NVDA"]["score"] > 0
    assert found["AMD"]["count"] == 0


def test_crawl_mentions_uses_supplied_crawler():
    calls = []

    def fake_crawl(seed, limit, keywords):
        calls.append((seed, limit, keywords))
        yield {"url": seed, "title": "", "text": "TSLA drops after recall"}

    found = scout.crawl_mentions(["https://news.example"], ["TSLA"], 5, {"TSLA": ["Tesla"]}, crawl=fake_crawl)
    assert calls == [("https://news.example", 5, ["TSLA", "Tesla"])]
    assert found["TSLA"]["count"] == 1 and found["TSLA"]["score"] == -1.0


def test_company_names_count_as_mentions_in_any_case():
    assert scout.company_alias("NVIDIA Corporation") == "NVIDIA"
    assert scout.company_alias("Tesla, Inc.") == "Tesla"
    assert scout.company_alias("Alphabet Inc. Class A") == "Alphabet"
    assert scout.company_alias(None) is None
    pages = [{"url": "https://a", "title": "", "text": "Nvidia shares surge. NVIDIA again; nvidiax no."}]
    found = scout.find_mentions(pages, ["NVDA"], {"NVDA": ["NVIDIA"]})
    assert found["NVDA"]["count"] == 2 and found["NVDA"]["terms"] == ["NVDA", "NVIDIA"]


def test_crawler_module_loads():
    assert callable(scout.load_crawler())


def test_spark_payload_gives_one_quote_per_symbol():
    payload = {"spark": {"result": [
        {"symbol": "^GSPC", "response": [{"meta": {"regularMarketPrice": 110.0, "chartPreviousClose": 100.0, "shortName": "S&P 500"},
                                          "indicators": {"quote": [{"close": [100.0, None, 105.0, 110.0]}]}}]},
        {"symbol": "BAD", "response": []},
    ]}}
    [quote] = scout.parse_spark(payload)
    assert quote["symbol"] == "^GSPC" and quote["name"] == "S&P 500"
    assert quote["change_pct"] == 10.0 and quote["closes"] == [100.0, 105.0, 110.0]


def test_fear_greed_payload_is_parsed_newest_first():
    payload = {"data": [{"value": "6", "value_classification": "Extreme Fear", "timestamp": "1797379200"},
                        {"value": "41", "value_classification": "Fear", "timestamp": "1797292800"},
                        {"value": "", "timestamp": "1"}]}
    result = scout.parse_fear_greed(payload)
    assert result["now"] == {"value": 6, "label": "Extreme Fear", "time": 1797379200}
    assert [d["value"] for d in result["history"]] == [6, 41]
    assert scout.parse_fear_greed({})["now"] is None
