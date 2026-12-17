"use strict";
// Mission view: the crawl as a satellite operation. Everything shown is measured from the crawl;
// server locations come from DNS plus an IP-location lookup when the crawl finishes.

const mission = (() => {
  const $m = id => document.getElementById(id);
  const globe = new OrbitGlobe($m("mGlobe"));
  const events = [];
  const steps = ["Recon", "Crawl", "Extract", "Geolocate", "Report"];
  const stamps = {};
  let started = null, finished = null, geo = null, geoState = "idle", tickerTimer = null;

  function hostOf(url) { try { return new URL(url).hostname; } catch { return ""; } }
  function fmtMs(ms) { return ms == null ? "—" : ms < 1000 ? Math.round(ms) + " ms" : (ms / 1000).toFixed(2) + " s"; }
  function fmtBytes(b) { return b == null ? "—" : b < 1024 ? b + " B" : b < 1048576 ? (b / 1024).toFixed(1) + " KB" : (b / 1048576).toFixed(2) + " MB"; }
  function clock(d) { return d ? d.toISOString().slice(11, 19) : "—"; }
  function dur(ms) { if (ms == null) return "—"; const s = Math.round(ms / 1000); return `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`; }
  function row(label, value, icon, cls) {
    const r = el("div", null, "trow" + (cls ? " " + cls : ""));
    const l = el("span"); if (icon) l.append(el("i", icon, "ico")); l.append(label);
    r.append(l, el("b", value)); return r;
  }
  function chip(text, tone) { return el("span", text, "mchip " + (tone || "")); }

  function stats() {
    const list = [...pages.values()];
    const fetched = list.filter(p => p.status === "Fetched");
    const times = fetched.map(p => p.ms).filter(v => v != null);
    const bytes = fetched.reduce((a, p) => a + (p.bytes || 0), 0);
    const redirects = list.filter(p => /Redirect/.test(p.status)).length;
    const errors = list.filter(p => p.status && !/Fetched|Queued|Redirect|Skipped/.test(p.status)).length;
    const elapsed = started ? ((finished || new Date()) - started) : null;
    const rate = elapsed && fetched.length ? fetched.length / (elapsed / 60000) : null;
    const remaining = Math.max(0, (crawlLimit || 0) - fetched.length - redirects - errors);
    return {list, fetched, times, bytes, redirects, errors, elapsed, rate, remaining,
            avg: times.length ? times.reduce((a, b) => a + b, 0) / times.length : null,
            p95: times.length ? [...times].sort((a, b) => a - b)[Math.floor(times.length * 0.95)] : null,
            words: fetched.reduce((a, p) => a + (p.text ? p.text.split(/\s+/).length : 0), 0)};
  }

  function renderTarget(s) {
    const box = $m("mTarget");
    const root = rootUrl ? pages.get(rootUrl) : null;
    const host = rootUrl ? hostOf(rootUrl) : "No target";
    const state = crawling ? ["CRAWLING", "live"] : finished ? ["MAPPED", "ok"] : ["STANDBY", ""];
    const head = el("div", null, "thead");
    const icon = el("div", null, "ticon");
    icon.innerHTML = '<svg viewBox="0 0 40 40"><circle cx="20" cy="20" r="7"/><ellipse cx="20" cy="20" rx="17" ry="7" transform="rotate(-25 20 20)"/><circle cx="34" cy="13" r="2.2"/></svg>';
    const title = el("div"); title.append(el("h2", host), chip(state[0], state[1]));
    head.append(icon, title);
    const sub = el("p", root?.title || "Enter a target URL and launch a crawl.", "tsub");
    const t = geo?.find(g => g.host === host);
    const kv = el("div", null, "kv");
    for (const [k, v] of [["IP", t?.ip || "—"], ["ASN", t?.asn ? "AS" + t.asn : "—"], ["Host org", t?.org || "—"],
                          ["Location", t?.city ? `${t.city}, ${t.country_code}` : t?.error || "—"]]) {
      kv.append(el("span", k), el("b", v));
    }
    box.replaceChildren(head, sub, kv);
  }

  function renderPass(s) {
    const box = $m("mPass");
    const next = crawling ? "in progress" : finished ? "complete" : "awaiting launch";
    box.replaceChildren(el("h3", "Crawl pass"),
      row("Status", next), row("Started", clock(started) + (started ? " UTC" : "")),
      row("Elapsed", dur(s.elapsed)), row("Pages", `${s.fetched.length} / ${crawlLimit || "—"}`),
      row("Rate", s.rate ? s.rate.toFixed(1) + " pages/min" : "—"),
      row("ETA", crawling && s.rate ? dur(s.remaining / s.rate * 60000) : "—"));
  }

  function renderDepth(s) {
    const box = $m("mDepth");
    if (!box) return;
    const depths = {};
    for (const p of s.list) depths[p.depth] = (depths[p.depth] || 0) + 1;
    const max = Math.max(1, ...Object.values(depths));
    const bars = el("div", null, "dbars");
    for (let d = 0; d <= Math.max(3, ...Object.keys(depths).map(Number)); d++) {
      const b = el("div", null, "dbar"); const fill = el("i"); fill.style.height = ((depths[d] || 0) / max * 100) + "%";
      b.title = `Depth ${d}: ${depths[d] || 0} pages`;
      b.append(fill, el("small", "D" + d)); bars.append(b);
    }
    box.replaceChildren(el("h3", "Discovery depth"), bars);
  }

  let telemetryTab = "crawl";
  function renderTelemetry(s) {
    const box = $m("mTelemetryBody");
    const counts = {};
    for (const e of entities.values()) counts[e.type] = (counts[e.type] || 0) + 1;
    const rows = {
      crawl: [["Pages fetched", s.fetched.length, "◉"], ["Discovered", s.list.length, "◎"], ["Links mapped", graph.links.length, "⟷"],
              ["Keyword matches", s.fetched.filter(p => p.matches?.length).length, "✦"], ["Redirects", s.redirects, "↪"],
              ["Errors", s.errors, "⚠"], ["Request rate", s.rate ? s.rate.toFixed(1) + "/min" : "—", "⏱"]],
      content: [["Words read", s.words.toLocaleString(), "¶"], ["Entities", entities.size, "◈"],
                ...Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([t, n]) => [TYPES[t]?.label || t, n, "•"])],
      network: [["Avg response", fmtMs(s.avg), "⚡"], ["p95 response", fmtMs(s.p95), "⚡"], ["Data received", fmtBytes(s.bytes), "⇩"],
                ["Throughput", s.elapsed ? fmtBytes(Math.round(s.bytes / (s.elapsed / 1000))) + "/s" : "—", "⇅"],
                ["Hosts located", geo ? geo.filter(g => g.lat != null).length + " / " + geo.length : "—", "⌖"],
                ["Countries", geo ? new Set(geo.filter(g => g.country_code).map(g => g.country_code)).size : "—", "⚑"]],
    }[telemetryTab];
    box.replaceChildren(...rows.map(([l, v, i]) => row(l, String(v), i)));
  }

  function renderComm(s) {
    const box = $m("mComm");
    const spark = latencySpark(s.fetched);
    box.replaceChildren(el("h3", "Link status"),
      commRow("HTTP 2xx", s.fetched.length, s.fetched.length ? "OK" : "IDLE", s.fetched.length ? "ok" : ""),
      commRow("HTTP 3xx", s.redirects, s.redirects ? "REDIRECT" : "NONE", s.redirects ? "warn" : ""),
      commRow("Errors", s.errors, s.errors ? "FAULT" : "CLEAR", s.errors ? "bad" : "ok"),
      commRow("robots.txt", "obeyed", "LOCKED", "ok"),
      el("div", "Response time per page", "slabel"), spark);
  }
  function commRow(label, value, state, tone) {
    const r = el("div", null, "crow"); r.append(el("span", label), el("b", String(value)), chip(state, tone)); return r;
  }
  function latencySpark(fetched) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", "0 0 300 54"); svg.setAttribute("preserveAspectRatio", "none"); svg.classList.add("lspark");
    const values = fetched.map(p => p.ms).filter(v => v != null).slice(-40);
    if (values.length < 2) return svg;
    const max = Math.max(...values) * 1.1, w = 300 / values.length;
    values.forEach((v, i) => {
      const r = document.createElementNS(ns, "rect");
      const h = Math.max(2, v / max * 50);
      r.setAttribute("x", i * w + 1); r.setAttribute("width", Math.max(1, w - 2)); r.setAttribute("y", 54 - h); r.setAttribute("height", h);
      r.setAttribute("rx", 1.5);
      const t = document.createElementNS(ns, "title"); t.textContent = fmtMs(v); r.append(t);
      svg.append(r);
    });
    return svg;
  }

  function renderPages(s) {
    const rows = [...s.list].filter(p => p.status !== "Queued").sort((a, b) => (b.fetchedAt || 0) - (a.fetchedAt || 0)).slice(0, 7);
    $m("mPagesBody").replaceChildren(...(rows.length ? rows.map(p => {
      const tr = el("tr");
      let path = p.url; try { path = new URL(p.url).pathname; } catch {}
      const st = el("td"); st.append(chip(p.status === "Fetched" ? "Fetched" : /Redirect/.test(p.status) ? "Redirect" : "Fault",
        p.status === "Fetched" ? "ok" : /Redirect/.test(p.status) ? "warn" : "bad"));
      tr.append(el("td", p.fetchedAt ? clock(new Date(p.fetchedAt)) : "—"), el("td", path, "path"), el("td", fmtMs(p.ms)), st);
      tr.title = `${p.url} · ${p.entities.size} entities`;
      tr.onclick = () => { showView("graph"); graph.select(p.url); graph.focusOn(p.url); };
      return tr;
    }) : [emptyRow(4, "No pages yet.")]));
  }

  function renderIntel() {
    const counts = {};
    for (const e of entities.values()) counts[e.type] = (counts[e.type] || 0) + 1;
    const total = entities.size;
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg"); svg.setAttribute("viewBox", "0 0 120 120"); svg.classList.add("donut");
    let at = 0;
    const ring = (color, frac) => {
      const c = document.createElementNS(ns, "circle");
      c.setAttribute("cx", 60); c.setAttribute("cy", 60); c.setAttribute("r", 46); c.setAttribute("fill", "none");
      c.setAttribute("stroke", color); c.setAttribute("stroke-width", 12); c.setAttribute("pathLength", 100);
      c.setAttribute("stroke-dasharray", `${Math.max(0, frac * 100 - 0.8)} ${100 - Math.max(0, frac * 100 - 0.8)}`);
      c.setAttribute("stroke-dashoffset", -at * 100 + 25);
      svg.append(c); at += frac;
    };
    if (!total) ring("#1b2721", 1);
    for (const [t, n] of Object.entries(counts).sort((a, b) => b[1] - a[1])) ring(TYPES[t]?.color || "#888", n / total);
    const label = document.createElementNS(ns, "text"); label.setAttribute("x", 60); label.setAttribute("y", 58); label.setAttribute("text-anchor", "middle"); label.classList.add("dn");
    label.textContent = total;
    const small = document.createElementNS(ns, "text"); small.setAttribute("x", 60); small.setAttribute("y", 74); small.setAttribute("text-anchor", "middle"); small.classList.add("ds");
    small.textContent = "ENTITIES";
    svg.append(label, small);
    const legend = el("div", null, "dlegend");
    for (const [t, n] of Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6)) {
      const r = el("div"); r.append(dot(t), el("span", TYPES[t]?.label || t), el("b", n)); legend.append(r);
    }
    const top = [...entities.values()].filter(e => e.type !== "keyword").sort((a, b) => b.sources.length - a.sources.length).slice(0, 4);
    const list = el("div", null, "topents");
    for (const e of top) {
      const b = el("button"); b.append(dot(e.type), el("span", e.value), el("small", "×" + e.sources.length));
      b.onclick = () => { showView("graph"); graph.select(e.id); graph.focusOn(e.id); }; list.append(b);
    }
    const depth = el("div", null, "depthbox"); depth.id = "mDepth";
    const wrap = el("div", null, "intel"); wrap.append(svg, legend, depth);
    $m("mIntelBody").replaceChildren(wrap, el("div", "Most corroborated", "slabel"), list);
  }

  function stepState() {
    const fetched = fetchOrder.length;
    return {
      Recon: rootUrl ? (fetched ? "done" : "active") : "pending",
      Crawl: crawling ? "active" : finished ? "done" : "pending",
      Extract: entities.size ? (crawling ? "active" : "done") : "pending",
      Geolocate: geoState === "running" ? "active" : geoState === "done" ? "done" : "pending",
      Report: geoState === "done" && finished ? "done" : "pending",
    };
  }

  function renderStatus() {
    const st = stepState();
    const box = $m("mSteps");
    box.replaceChildren(...steps.map((name, i) => {
      if (st[name] !== "pending" && !stamps[name]) stamps[name] = new Date();
      const s = el("div", null, "step " + st[name]);
      const dotEl = el("i"); dotEl.textContent = st[name] === "done" ? "✓" : st[name] === "active" ? "" : "";
      s.append(dotEl, el("b", name), el("small", st[name] === "done" ? "Completed" : st[name] === "active" ? "In progress" : "Pending"),
               el("small", stamps[name] ? clock(stamps[name]) : "—", "stamp"));
      return s;
    }));
    const done = steps.filter(n => st[n] === "done").length + steps.filter(n => st[n] === "active").length * 0.5;
    box.style.setProperty("--progress", (done / steps.length * 100) + "%");
  }

  function renderEvents() {
    $m("mEvents").replaceChildren(...(events.length ? events.slice(0, 6).map(e => {
      const r = el("div", null, "evt"); r.append(el("time", clock(e.at)), el("span", e.text)); return r;
    }) : [el("div", "Waiting for the first crawl event.", "muted evt")]));
  }

  function renderSat(s) {
    globe.callout = rootUrl ? ["CRAWLER-01", `pages ${s.fetched.length}/${crawlLimit || "—"}`,
      `${entities.size} entities · ${s.rate ? s.rate.toFixed(1) : "0.0"} pg/min`] : ["CRAWLER-01", "standing by"];
    globe.orbit.alt = crawling ? 0.3 + 0.02 * Math.sin(Date.now() / 900) : 0.32;
  }

  let queued = false;
  function refresh() {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => {
      queued = false;
      const s = stats();
      renderSat(s);
      if ($m("view-mission").hidden) return;
      renderTarget(s); renderPass(s); renderTelemetry(s); renderComm(s);
      renderPages(s); renderIntel(); renderDepth(s); renderStatus(); renderEvents();
      $m("mGlobeTitle").textContent = rootUrl ? hostOf(rootUrl) : "Global view";
      $m("mGlobeSub").textContent = geo ? (() => { const n = geo.filter(g => g.lat != null).length, c = new Set(geo.filter(g => g.country).map(g => g.country)).size;
          return `${n} server${n === 1 ? "" : "s"} located in ${c} countr${c === 1 ? "y" : "ies"}`; })()
        : geoState === "running" ? "Locating servers…" : rootUrl ? "Servers are located when the crawl finishes" : "Day and night shading follows the real sun position";
    });
  }

  async function locate() {
    if (!rootUrl) return;
    const root = hostOf(rootUrl);
    const domains = [...entities.values()].filter(e => e.type === "domain").sort((a, b) => b.sources.length - a.sources.length)
      .map(e => e.value).filter(h => h !== root).slice(0, 29);
    geoState = "running"; refresh();
    try {
      const response = await fetch("/geo", {method: "POST", body: JSON.stringify({hosts: [root, ...domains]})});
      if (!response.ok) throw new Error("status " + response.status);
      geo = await response.json();
      const target = geo.find(g => g.host === root && g.lat != null);
      globe.setData({target, hosts: geo.filter(g => g.host !== root && g.lat != null)});
      const located = geo.filter(g => g.lat != null).length;
      event(`Located ${located} of ${geo.length} servers`);
      geoState = "done";
    } catch (error) {
      event("Server location failed: " + error.message);
      geoState = "done";
    }
    refresh();
  }

  function event(text) {
    events.unshift({at: new Date(), text});
    events.length = Math.min(events.length, 40);
    refresh();
  }

  // Market ticker tape along the bottom: indices, crypto, commodities, currencies and large caps.
  const TAPE = [
    ["Indices", ["^GSPC", "^DJI", "^IXIC", "^RUT", "^VIX", "^TNX"]],
    ["Crypto", ["BTC-USD", "ETH-USD", "SOL-USD"]],
    ["Commodities", ["GC=F", "SI=F", "CL=F", "NG=F"]],
    ["FX", ["EURUSD=X", "GBPUSD=X", "JPY=X"]],
    ["Stocks", ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "JPM", "V", "NFLX", "AMD"]],
  ];
  const LABELS = {"^GSPC": "S&P 500", "^DJI": "DOW", "^IXIC": "NASDAQ", "^RUT": "RUSSELL 2K", "^VIX": "VIX", "^TNX": "US 10Y",
    "BTC-USD": "BTC", "ETH-USD": "ETH", "SOL-USD": "SOL", "GC=F": "GOLD", "SI=F": "SILVER", "CL=F": "WTI OIL", "NG=F": "NAT GAS",
    "EURUSD=X": "EUR/USD", "GBPUSD=X": "GBP/USD", "JPY=X": "USD/JPY"};
  let tapeData = [];

  function tickSpark(closes, up) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 44 16"); svg.setAttribute("preserveAspectRatio", "none"); svg.classList.add("tspark");
    if (closes?.length > 1) {
      const lo = Math.min(...closes), hi = Math.max(...closes), span = hi - lo || 1;
      const line = document.createElementNS(ns, "polyline");
      line.setAttribute("points", closes.map((c, i) => `${(i / (closes.length - 1) * 44).toFixed(1)},${(14 - (c - lo) / span * 12).toFixed(1)}`).join(" "));
      line.setAttribute("fill", "none"); line.setAttribute("stroke", up ? "#4ade80" : "#f87171"); line.setAttribute("stroke-width", "1.3");
      line.setAttribute("vector-effect", "non-scaling-stroke");
      svg.append(line);
    }
    return svg;
  }

  function tapePrice(r) {
    const digits = /=X$/.test(r.symbol) ? 4 : r.price >= 1000 ? 2 : r.price >= 1 ? 2 : 4;
    return Number(r.price).toLocaleString(undefined, {minimumFractionDigits: digits, maximumFractionDigits: digits});
  }

  function tapeSet() {
    const bySymbol = new Map(tapeData.map(r => [r.symbol, r]));
    const set = el("div", null, "tset");
    for (const [group, symbols] of TAPE) {
      const rows = symbols.map(s => bySymbol.get(s)).filter(r => r?.price != null);
      if (!rows.length) continue;
      set.append(el("span", group, "tgroup"));
      for (const r of rows) {
        const up = (r.change_pct ?? 0) >= 0;
        const item = el("span", null, "tick");
        item.title = `${r.name || r.symbol} (${r.symbol})`;
        item.append(el("b", LABELS[r.symbol] || r.symbol), el("span", tapePrice(r)),
                    el("em", (up ? "▲ +" : "▼ ") + (r.change_pct ?? 0).toFixed(2) + "%", up ? "up" : "down"), tickSpark(r.closes, up));
        set.append(item);
      }
    }
    return set;
  }

  // Repeat the set until one half of the track is wider than the bar, then duplicate that half,
  // so the loop is seamless and the bar is never empty.
  function renderTape() {
    const tape = $m("mTicker");
    if (!tapeData.length || !tape.clientWidth) return;
    const track = el("div", null, "track");
    const label = el("span", "MARKETS", "tlabel");
    tape.replaceChildren(label, track);
    const first = tapeSet();
    track.append(first);
    const setWidth = first.getBoundingClientRect().width || 1;
    const visible = tape.clientWidth - label.getBoundingClientRect().width;
    const copies = Math.max(1, Math.ceil(visible / setWidth));
    for (let i = 1; i < copies; i++) track.append(tapeSet());
    for (let i = 0; i < copies; i++) track.append(tapeSet());
    track.style.animationDuration = (setWidth * copies / 55) + "s";   // about 55 px per second
  }
  new ResizeObserver(() => renderTape()).observe($m("mTicker"));

  async function loadTicker() {
    try {
      const response = await fetch("/ticker", {method: "POST", body: JSON.stringify({symbols: TAPE.flatMap(([, s]) => s)})});
      if (!response.ok) throw new Error(response.status);
      tapeData = await response.json();
      renderTape();
    } catch { if (!tapeData.length) $m("mTicker").replaceChildren(el("span", "MARKETS", "tlabel"), el("span", "Quotes unavailable right now.", "muted")); }
  }
  function renderTicker() { /* the tape has its own symbol list */ }

  for (const b of document.querySelectorAll("#mTelemetryTabs button")) {
    b.onclick = () => {
      telemetryTab = b.dataset.tab;
      for (const o of document.querySelectorAll("#mTelemetryTabs button")) o.setAttribute("aria-pressed", String(o === b));
      refresh();
    };
  }
  $m("mZoomIn").onclick = () => globe.zoomBy(1.2);
  $m("mZoomOut").onclick = () => globe.zoomBy(1 / 1.2);
  $m("mFocus").onclick = () => { const t = globe.target; t ? globe.focus(t.lat, t.lon) : (globe.spin = true); };
  setInterval(() => { if (crawling) refresh(); }, 1000);
  loadTicker();
  tickerTimer = setInterval(loadTicker, 60000);

  return {
    refresh, event, renderTicker,
    started() { started = new Date(); finished = null; geo = null; geoState = "idle"; for (const k in stamps) delete stamps[k];
                globe.setData({target: null, hosts: []}); globe.spin = true; event("Crawl launched"); },
    finished() { finished = new Date(); locate(); },
    shown() { globe.resize(); refresh(); },
  };
})();
