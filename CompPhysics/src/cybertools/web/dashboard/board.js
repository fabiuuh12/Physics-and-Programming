"use strict";
// Market board: a heatmap of crypto, cybersecurity stocks and other groups, plus the crypto Fear & Greed index.
const board = (() => {
  const GROUPS = {
    "Crypto": ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD", "BNB-USD", "DOGE-USD", "ADA-USD", "TRX-USD", "AVAX-USD", "LINK-USD",
               "TON11419-USD", "SUI20947-USD", "DOT-USD", "LTC-USD", "BCH-USD", "XLM-USD", "XMR-USD", "NEAR-USD", "UNI7083-USD",
               "APT21794-USD", "ATOM-USD", "ETC-USD", "HBAR-USD", "SHIB-USD"],
    "Cybersecurity": ["CRWD", "PANW", "FTNT", "ZS", "NET", "OKTA", "RBRK", "CHKP", "GEN", "S", "QLYS", "TENB", "RPD", "VRNS", "HACK", "CIBR", "BUG"],
    "Crypto stocks": ["COIN", "MSTR", "HOOD", "MARA", "RIOT", "CLSK", "HUT", "XYZ", "IBIT", "FBTC", "ETHA"],
    "Mega caps": ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "BRK-B", "LLY", "JPM", "V", "WMT", "ORCL", "NFLX", "COST"],
    "Semis": ["NVDA", "AMD", "AVGO", "TSM", "ASML", "QCOM", "INTC", "MU", "ARM", "AMAT", "LRCX", "MRVL", "TXN", "SMCI"],
    "Finance": ["JPM", "BAC", "WFC", "GS", "MS", "C", "SCHW", "BLK", "AXP", "MA", "V", "PYPL"],
    "Energy": ["XOM", "CVX", "COP", "OXY", "SLB", "EOG", "BP", "SHEL", "CL=F", "NG=F"],
    "ETFs": ["SPY", "QQQ", "DIA", "IWM", "VTI", "ARKK", "XLK", "XLF", "XLE", "SMH", "GLD", "TLT"],
    "Macro": ["^GSPC", "^DJI", "^IXIC", "^RUT", "^VIX", "^TNX", "DX-Y.NYB", "GC=F", "SI=F", "CL=F", "EURUSD=X", "JPY=X"],
  };
  const SHORT = {"TON11419-USD": "TON", "SUI20947-USD": "SUI", "UNI7083-USD": "UNI", "APT21794-USD": "APT", "^GSPC": "S&P 500", "^DJI": "DOW",
                 "^IXIC": "NASDAQ", "^RUT": "RUSSELL", "^VIX": "VIX", "^TNX": "US 10Y", "DX-Y.NYB": "DXY", "GC=F": "GOLD", "SI=F": "SILVER",
                 "CL=F": "WTI OIL", "NG=F": "NAT GAS", "EURUSD=X": "EUR/USD", "JPY=X": "USD/JPY"};
  const label = symbol => SHORT[symbol] || symbol.replace(/-USD$/, "");
  const cache = {};
  let active = "Crypto", sortBy = "default", timer = null, fearGreed = null;

  function el2(tag, text, cls) { const n = document.createElement(tag); if (text !== undefined && text !== null) n.textContent = text; if (cls) n.className = cls; return n; }
  function price(value) {
    if (value === null || value === undefined) return "—";
    const digits = value >= 1000 ? 0 : value >= 1 ? 2 : value >= 0.01 ? 4 : 8;
    return Number(value).toLocaleString(undefined, {maximumFractionDigits: digits, minimumFractionDigits: Math.min(digits, 2)});
  }
  function heat(pct, scale) {
    const t = Math.max(-1, Math.min(1, (pct || 0) / scale));
    const [r, g, b] = t >= 0 ? [22, 163, 74] : [220, 38, 38];
    const a = 0.08 + Math.abs(t) * 0.5;
    return `rgba(${r},${g},${b},${a.toFixed(3)})`;
  }
  function spark(closes) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 100 28"); svg.setAttribute("preserveAspectRatio", "none"); svg.classList.add("tile-spark");
    if (!closes || closes.length < 2) return svg;
    const lo = Math.min(...closes), hi = Math.max(...closes), span = hi - lo || 1;
    const line = document.createElementNS(ns, "polyline");
    line.setAttribute("points", closes.map((c, i) => `${(i / (closes.length - 1) * 100).toFixed(1)},${(26 - (c - lo) / span * 24).toFixed(1)}`).join(" "));
    line.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(line);
    return svg;
  }

  function renderTabs() {
    $("boardTabs").replaceChildren(...Object.keys(GROUPS).map(name => {
      const b = el2("button", name);
      b.setAttribute("aria-pressed", String(name === active));
      const quotes = cache[name]?.quotes;
      if (quotes?.length) {
        const avg = quotes.reduce((n, q) => n + (q.change_pct || 0), 0) / quotes.length;
        b.append(el2("small", (avg >= 0 ? "+" : "") + avg.toFixed(2) + "%", avg >= 0 ? "up" : "down"));
      }
      b.onclick = () => { active = name; renderTabs(); load(); };
      return b;
    }));
  }

  function renderBoard() {
    const entry = cache[active];
    const tiles = $("boardTiles");
    const fg = $("fearGreed");
    fg.hidden = active !== "Crypto" || !fearGreed;
    if (!entry) return;
    const quotes = entry.quotes.slice();
    if (sortBy === "change") quotes.sort((a, b) => (b.change_pct ?? -1e9) - (a.change_pct ?? -1e9));
    const scale = active === "Crypto" || active === "Crypto stocks" ? 8 : 3;
    const up = quotes.filter(q => (q.change_pct || 0) > 0).length;
    const avg = quotes.length ? quotes.reduce((n, q) => n + (q.change_pct || 0), 0) / quotes.length : 0;
    const best = quotes.reduce((m, q) => (q.change_pct ?? -1e9) > (m?.change_pct ?? -1e9) ? q : m, null);
    const worst = quotes.reduce((m, q) => (q.change_pct ?? 1e9) < (m?.change_pct ?? 1e9) ? q : m, null);
    const breadth = $("boardBreadth");
    breadth.replaceChildren(
      el2("span", `${up} up · ${quotes.length - up} down`),
      Object.assign(el2("div", null, "breadth-bar"), {innerHTML: `<i style="width:${quotes.length ? up / quotes.length * 100 : 0}%"></i>`}),
      el2("span", `avg ${(avg >= 0 ? "+" : "") + avg.toFixed(2)}%`, avg >= 0 ? "up" : "down"),
      best ? el2("span", `▲ ${label(best.symbol)} ${best.change_pct >= 0 ? "+" : ""}${best.change_pct?.toFixed(2)}%`, "up") : "",
      worst ? el2("span", `▼ ${label(worst.symbol)} ${worst.change_pct?.toFixed(2)}%`, "down") : "",
      el2("span", "updated " + new Date(entry.at).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}), "muted"));
    const previous = entry.previous || {};
    tiles.replaceChildren(...quotes.map((q, i) => {
      const tile = el2("button", null, "tile");
      const pct = q.change_pct;
      tile.style.background = heat(pct, scale);
      tile.style.animationDelay = Math.min(i, 30) * 22 + "ms";
      tile.classList.add((pct || 0) >= 0 ? "up" : "down");
      if (previous[q.symbol] && previous[q.symbol] !== q.price) tile.classList.add(q.price > previous[q.symbol] ? "tick-up" : "tick-down");
      tile.title = `${q.name || q.symbol}\nClick for the full quote, chart and headlines`;
      tile.append(el2("b", label(q.symbol)), el2("small", q.name || q.symbol), el2("span", price(q.price), "tp"),
                  el2("em", pct === null || pct === undefined ? "—" : (pct >= 0 ? "+" : "") + pct.toFixed(2) + "%"), spark(q.closes));
      tile.onclick = () => {
        const current = $("symbols").value.split(/[\s,]+/).filter(Boolean).filter(s => s.toUpperCase() !== q.symbol);
        $("symbols").value = [q.symbol, ...current].slice(0, 8).join(", ");
        loadMarkets();
        $("marketCards").scrollIntoView({behavior: "smooth", block: "start"});
      };
      return tile;
    }));
  }

  function renderFearGreed() {
    const box = $("fearGreed");
    if (!fearGreed?.now) { box.hidden = true; return; }
    const {value, label: text} = fearGreed.now;
    const angle = -90 + value * 1.8;
    const tone = value < 25 ? "#f87171" : value < 45 ? "#fb923c" : value <= 55 ? "#facc15" : value < 75 ? "#a3e635" : "#4ade80";
    const history = fearGreed.history.slice(0, 30).reverse();
    const yesterday = fearGreed.history[1]?.value, week = fearGreed.history[7]?.value;
    box.innerHTML = `
      <div class="fg-gauge"><svg viewBox="0 0 200 116" aria-hidden="true">
        <defs><linearGradient id="fgGrad"><stop offset="0" stop-color="#ef4444"/><stop offset=".3" stop-color="#fb923c"/><stop offset=".5" stop-color="#facc15"/><stop offset=".72" stop-color="#a3e635"/><stop offset="1" stop-color="#22c55e"/></linearGradient></defs>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="rgba(125,147,173,.18)" stroke-width="16" stroke-linecap="round"/>
        <path d="M20 100 A80 80 0 0 1 180 100" fill="none" stroke="url(#fgGrad)" stroke-width="16" stroke-linecap="round" opacity=".85"/>
        <g class="fg-needle" style="transform:rotate(${angle}deg)"><line x1="100" y1="100" x2="100" y2="34" stroke="#f0f9ff" stroke-width="3" stroke-linecap="round"/><circle cx="100" cy="100" r="7" fill="#f0f9ff"/></g>
      </svg><b style="color:${tone}">${value}</b><span>${text.replace(/[<>&]/g, "")}</span></div>
      <div class="fg-side"><h3>Crypto Fear &amp; Greed</h3>
        <div class="fg-compare"><span>Yesterday <b>${yesterday ?? "—"}</b></span><span>Last week <b>${week ?? "—"}</b></span></div>
        <div class="fg-bars">${history.map(d => `<i style="height:${Math.max(4, d.value)}%;background:${d.value < 25 ? "#f87171" : d.value < 45 ? "#fb923c" : d.value <= 55 ? "#facc15" : d.value < 75 ? "#a3e635" : "#4ade80"}" title="${new Date(d.time * 1000).toISOString().slice(0, 10)}: ${d.value}"></i>`).join("")}</div>
        <small class="muted">30 days · alternative.me · extreme fear can mark capitulation, extreme greed froth</small></div>`;
    box.hidden = active !== "Crypto";
  }

  async function load(force = false) {
    const name = active;
    const entry = cache[name];
    renderTabs();
    if (entry && !force && Date.now() - entry.at < 55_000) { renderBoard(); return; }
    if (!entry) $("boardTiles").replaceChildren(...GROUPS[name].map(s => { const t = el2("div", null, "tile loading"); t.append(el2("b", label(s))); return t; }));
    $("boardState").textContent = "Loading " + name.toLowerCase() + "…";
    try {
      const response = await fetch("/ticker", {method: "POST", body: JSON.stringify({symbols: GROUPS[name]})});
      if (!response.ok) throw new Error("Quotes unavailable (" + response.status + ")");
      const quotes = await response.json();
      cache[name] = {quotes, at: Date.now(), previous: entry ? Object.fromEntries(entry.quotes.map(q => [q.symbol, q.price])) : {}};
      $("boardState").textContent = "";
      if (active === name) { renderTabs(); renderBoard(); }
    } catch (error) {
      $("boardState").textContent = error.message;
    }
  }

  async function loadFearGreed() {
    try {
      const response = await fetch("/sentiment", {method: "POST", body: "{}"});
      if (!response.ok) return;
      fearGreed = await response.json();
      renderFearGreed();
    } catch { /* optional */ }
  }

  $("boardSort").onclick = () => {
    sortBy = sortBy === "default" ? "change" : "default";
    $("boardSort").textContent = sortBy === "change" ? "Sort: % change" : "Sort: default";
    renderBoard();
  };
  return {
    shown() {
      load();
      if (!fearGreed) loadFearGreed();
      clearInterval(timer);
      timer = setInterval(() => { if (!$("view-markets").hidden) load(true); }, 60_000);
    },
  };
})();
