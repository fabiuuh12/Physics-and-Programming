# Trading

Tools for watching stocks. The first piece is the **market scout**, a crawler that collects data a trading bot can later act on. The bot itself is not built yet.

## Market scout

From the repository root:

```sh
python3 CompPhysics/src/trading/market_scout.py AAPL NVDA MSFT
```

Each line of output is a JSON snapshot for one symbol:

| Field | Contents |
| --- | --- |
| `quote` | Price, change from the previous close, day high and low, volume, VWAP, 9/21-bar EMAs, `trend` (`up`/`down`) and 14-bar RSI from today's intraday bars |
| `news` | Recent Yahoo Finance headlines with a crude word-list `score` from -1 (negative) to 1 (positive) |
| `news_score` | Average headline score |
| `mentions` | With `--site`: mentions of the ticker (exact case, optional `$`) or the company name (any case, e.g. *Nvidia* for NVDA) on crawled pages, with snippets and scores |
| `errors` | Any source that failed for this snapshot |

Options:

```sh
# Also crawl a site for mentions (uses the Web Crawler: robots.txt, 1 s between requests)
python3 CompPhysics/src/trading/market_scout.py TSLA --site https://example-news-site.com/markets --limit 15

# Refresh every 5 minutes and keep a log for the future bot
python3 CompPhysics/src/trading/market_scout.py AAPL NVDA --watch 300 --out CompPhysics/output/data/market_scout.jsonl
```

`--interval` picks the bar size (`1m` to `60m`, default `5m`); `--no-news` skips headlines. Stop `--watch` with Ctrl+C.

From Python, `tape(symbols)` returns lightweight quotes with intraday sparklines for many symbols at once (20 per request), and `fear_greed()` returns the crypto Fear & Greed index (0 = extreme fear, 100 = extreme greed) with 30 days of history from [alternative.me](https://alternative.me/crypto/fear-and-greed-index/). The ORBIT console's market board and ticker use both.

### Limits

- Quotes and headlines come from Yahoo Finance's public, unofficial endpoints. They can change or rate-limit without notice, and quotes may be delayed. A real-money bot should use a broker's market-data API instead.
- Outside market hours the snapshot shows the last session.
- Sentiment scores only count words such as *beat*, *surge*, *downgrade* or *lawsuit*. They are a hint for filtering, not a prediction.
- Site crawling stays on each starting site and only reads server-rendered HTML, like the [Web Crawler](../cybertools/web/).
