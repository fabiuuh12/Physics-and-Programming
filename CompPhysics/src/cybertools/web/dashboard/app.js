"use strict";
const $ = id => document.getElementById(id);
const pages = new Map();     // url -> page record
const entities = new Map();  // "type:value" -> entity record
let rootUrl = null;
const fetchOrder = [];   // fetched page URLs, in crawl order
let crawling = false;
let lastMarket = [];
let previousMarket = [];
const typeFilter = new Set();

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function dot(type) { const i = el("i"); i.style.background = TYPES[type]?.color || "#888"; return i; }
function safeHref(url) {
  try { const u = new URL(url); return ["http:", "https:"].includes(u.protocol) ? u.href : null; } catch { return null; }
}
function link(text, url, className) {
  const href = safeHref(url);
  if (!href) return el("span", text, className);
  const a = el("a", text, className);
  a.href = href; a.target = "_blank"; a.rel = "noopener noreferrer";
  return a;
}
function pageLabel(page) {
  if (page.title) return page.title;
  try { const u = new URL(page.url); return u.pathname === "/" ? u.host : u.pathname; } catch { return page.url; }
}
function entityId(type, value) { return type + ":" + value.toLowerCase(); }
function logEvent(text) { $("lastEvent").textContent = text; }
function download(name, mime, text) {
  const a = el("a"); a.href = URL.createObjectURL(new Blob([text], {type: mime})); a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

// ---------------- graph ----------------
const graph = new OrbitGraph($("graph"), {
  onSelect: node => inspect(node),
  onHover: (node, x, y) => {
    const tip = $("tooltip");
    if (!node) { tip.hidden = true; return; }
    tip.replaceChildren(el("em", TYPES[node.type]?.label || node.type), document.createTextNode(node.label || node.id));
    tip.hidden = false;
    tip.style.left = Math.min(x + 14, $("graph").clientWidth - 330) + "px";
    tip.style.top = (y + 14) + "px";
  },
});

function renderLegend() {
  const counts = {};
  for (const n of graph.nodes.values()) counts[n.type] = (counts[n.type] || 0) + 1;
  const legend = $("legend");
  legend.replaceChildren();
  for (const [type, info] of Object.entries(TYPES)) {
    if (!counts[type] && graph.nodes.size) continue;
    const b = el("button");
    b.setAttribute("aria-pressed", String(!graph.hidden.has(type)));
    b.title = graph.hidden.has(type) ? "Show " + info.label : "Hide " + info.label;
    b.append(dot(type), info.label);
    if (counts[type]) b.append(el("small", counts[type]));
    b.onclick = () => {
      graph.hidden.has(type) ? graph.hidden.delete(type) : graph.hidden.add(type);
      graph.alpha = Math.max(graph.alpha, 0.2);
      renderLegend();
    };
    legend.append(b);
  }
}

// Stat tiles count up to their new values.
const shown = {};
function renderStats(stats) {
  const box = $("stats");
  if (box.children.length !== stats.length) {
    box.replaceChildren(...stats.map(([label]) => { const d = el("div"); d.append(el("b", "0"), el("span", label)); return d; }));
  }
  stats.forEach(([label, value, suffix = ""], i) => {
    const b = box.children[i].firstChild;
    const from = shown[label] ?? 0;
    if (from === value && b.dataset.suffix === suffix) return;
    shown[label] = value; b.dataset.suffix = suffix;
    if (value > from) { b.classList.remove("bump"); void b.offsetWidth; b.classList.add("bump"); }
    const start = performance.now();
    const step = now => {
      const t = Math.min(1, (now - start) / 450);
      b.textContent = Math.round(from + (value - from) * (1 - (1 - t) ** 3)) + suffix;
      if (t < 1 && shown[label] === value) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  });
}

// Activity feed: entity bursts for one page are grouped into one line.
const feedPending = new Map();
let feedTimer = null;
function feed(text, color, strong) {
  const li = el("li");
  li.style.setProperty("--c", color);
  const span = el("span");
  if (strong) span.append(el("b", strong), " ");
  span.append(text);
  li.append(el("i"), span);
  const list = $("feed");
  list.prepend(li);
  if (typeof mission !== "undefined") mission.event((strong ? strong + " " : "") + text);
  while (list.children.length > 6) list.lastChild.remove();
}
function feedEntity(type, source) {
  const key = source;
  const group = feedPending.get(key) || {};
  group[type] = (group[type] || 0) + 1;
  feedPending.set(key, group);
  clearTimeout(feedTimer);
  feedTimer = setTimeout(() => {
    for (const [url, counts] of feedPending) {
      const total = Object.values(counts).reduce((a, b) => a + b, 0);
      const top = Object.entries(counts).sort((a, b) => b[1] - a[1]);
      const page = pages.get(url);
      feed(top.slice(0, 3).map(([t, n]) => `${n} ${(TYPES[t]?.label || t).toLowerCase()}`).join(" · ") + " on " + (page ? pageLabel(page) : url),
           TYPES[top[0][0]]?.color || "#4ade80", "+" + total);
    }
    feedPending.clear();
  }, 140);
}

let crawlLimit = 0;
let statsQueued = false;
function refreshStats() {
  if (statsQueued) return;
  statsQueued = true;
  requestAnimationFrame(() => {
    statsQueued = false;
    const fetched = [...pages.values()].filter(p => p.status === "Fetched").length;
    const matched = [...pages.values()].filter(p => p.matches?.length).length;
    renderStats([["Pages", fetched, "/" + pages.size], ["Entities", entities.size], ["Matches", matched],
                 ["Links", graph.links.length]]);
    $("progressBar").style.width = (crawlLimit ? Math.min(100, fetched / crawlLimit * 100) : 0) + "%";
    $("entityBadge").hidden = !entities.size;
    $("entityBadge").textContent = entities.size;
    $("empty").hidden = graph.nodes.size > 0;
    renderLegend();
    if (!$("view-entities").hidden) renderEntities();
    if (!$("view-sources").hidden) renderSources();
    renderCrawlTickers();
    if (graph.selected) inspect(graph.node(graph.selected), true);
    if (typeof mission !== "undefined") mission.refresh();
  });
}

// ---------------- crawl events ----------------
function receive(event, origin) {
  if (event.kind === "found") {
    if (!pages.has(event.url)) {
      pages.set(event.url, {url: event.url, parent: event.parent, status: "Queued", entities: new Set(),
                            depth: event.parent ? (pages.get(event.parent)?.depth ?? 0) + 1 : 0});
      const isRoot = !rootUrl;
      if (isRoot) rootUrl = event.url;
      graph.upsert(event.url, {type: isRoot ? "target" : "page", label: pageLabel({url: event.url}), status: "queued"},
                   event.parent || origin);
    }
    if (event.parent) graph.link(event.parent, event.url, "links_to");
    else if (origin && origin !== event.url) graph.link(origin, event.url, "expanded_to");
  } else if (event.kind === "status") {
    const page = pages.get(event.url);
    if (!page) return;
    const node = graph.node(event.url);
    if (event.status === "Fetching") {
      for (const n of graph.nodes.values()) n.pulse = false;
      node.pulse = true;
      graph.crawlTo(event.url);
      logEvent("Fetching " + event.url);
      feed(new URL(event.url).pathname || "/", "#38ff95", "Fetching");
    } else {
      page.status = event.status;
      page.fetchedAt = Date.now();
      node.pulse = false;
      node.failed = !/Redirected/.test(event.status);
      if (node.status === "queued") node.status = node.failed ? "failed" : "redirect";
      logEvent(event.status + " — " + event.url);
    }
  } else if (event.kind === "page") {
    const page = pages.get(event.url);
    Object.assign(page, {title: event.title, text: event.text, matches: event.matches, metadata: event.metadata, status: "Fetched",
                         ms: event.ms, bytes: event.bytes, fetchedAt: Date.now()});
    graph.upsert(event.url, {label: pageLabel(page), status: "fetched", match: event.matches.length > 0, pulse: false});
    if (!fetchOrder.includes(event.url)) fetchOrder.push(event.url);
    // Entities for this page arrive right after it, so let them land before the reader starts.
    setTimeout(() => reader.pageFetched(event.url), 50);
    logEvent("Read " + pageLabel(page) + (event.matches.length ? " · matched " + event.matches.join(", ") : ""));
    if (event.matches.length) feed(pageLabel(page), "#4ade80", "Match · " + event.matches.join(", "));
  } else if (event.kind === "entity") {
    const id = entityId(event.type, event.value);
    let entity = entities.get(id);
    if (!entity) {
      entity = {id, type: event.type, value: event.value, url: event.url, detail: event.detail, sources: [], firstSeen: event.source};
      entities.set(id, entity);
      logEvent("Found " + (TYPES[event.type]?.label || event.type).toLowerCase() + " " + event.value);
      if (event.type !== "keyword") feedEntity(event.type, event.source);
    }
    if (!entity.sources.includes(event.source)) entity.sources.push(event.source);
    pages.get(event.source)?.entities.add(id);
    graph.upsert(id, {type: event.type, label: event.value, sources: entity.sources.length}, event.source);
    graph.link(event.source, id, event.type === "keyword" ? "matched" : "found_on");
  } else if (event.kind === "error") {
    throw new Error(event.message);
  } else if (event.kind === "done") {
    for (const n of graph.nodes.values()) n.pulse = false;
  }
  refreshStats();
}

function setState(state, text) {
  $("statusPill").className = "pill " + state;
  $("state").textContent = text;
  graph.crawling = state === "running";
  document.body.classList.toggle("crawling", graph.crawling);
}

async function crawl(url, keywords, limit, origin = null) {
  if (crawling) return;
  crawling = true;
  $("start").disabled = true;
  crawlLimit = (origin ? crawlLimit : 0) + Number(limit);
  if (!origin) {
    $("feed").replaceChildren();
    mission.started();
    pages.clear(); entities.clear(); rootUrl = null; graph.clear();
    fetchOrder.length = 0; reader.reset();
    inspect(null);
  }
  setState("running", "Crawling");
  let complete = false;
  try {
    const response = await fetch("/crawl", {method: "POST", body: JSON.stringify({url, keywords, limit})});
    if (response.status === 409) throw new Error("Another crawl is still running.");
    if (!response.ok) throw new Error("The server rejected the crawl (" + response.status + "). Check the URL and page count.");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) {
        if (!line) continue;
        const event = JSON.parse(line);
        if (event.kind === "done") complete = true;
        receive(event, origin);
      }
    }
    if (!complete) throw new Error("The connection ended before the crawl finished.");
    setState("done", "Complete");
    mission.finished();
    motion.notify({title: "Crawl complete", body: `${pages.size} pages · ${entities.size} entities found`, tone: "ok",
                   action: $("view-graph").hidden ? {label: "Open the graph", run: () => showView("graph")} : null});
    feed(`${pages.size} pages · ${entities.size} entities`, "#facc15", "Crawl complete");
    logEvent(`Crawl complete · ${pages.size} pages · ${entities.size} entities`);
  } catch (error) {
    setState("failed", "Failed");
    logEvent(error.message);
    motion.notify({title: "Crawl failed", body: error.message, tone: "bad"});
  } finally {
    for (const n of graph.nodes.values()) n.pulse = false;
    crawling = false;
    $("start").disabled = false;
    refreshStats();
  }
}

$("crawlForm").onsubmit = event => {
  event.preventDefault();
  const stop = hunt.guard($("url").value.trim(), "crawl");
  if (stop) { logEvent(stop); return; }
  if ($("view-mission").hidden && $("view-graph").hidden) showView("mission");
  crawl($("url").value.trim(), $("keywords").value, $("limit").value);
};

// ---------------- inspector ----------------
function section(title) { return el("h3", title); }
function attrs(pairs) {
  const dl = el("dl", null, "attrs");
  for (const [k, v] of pairs) if (v !== undefined && v !== null && v !== "") dl.append(el("dt", k), el("dd", String(v)));
  return dl;
}
function jumpButton(id, text, note, type) {
  const b = el("button");
  if (type) b.append(dot(type));
  b.append(el("span", text));
  if (note) b.append(el("small", note));
  b.onclick = () => { graph.select(id); graph.focusOn(id); };
  return b;
}

function inspect(node, refresh = false) {
  const panel = $("inspector");
  if (!node) {
    panel.replaceChildren(el("p", "Select a node to see where it came from, what it connects to and the evidence behind it.\n\nDrag nodes to arrange them, scroll to zoom, and click legend items to hide types.", "placeholder"));
    panel.firstChild.style.whiteSpace = "pre-line";
    return;
  }
  const scroll = refresh ? panel.scrollTop : 0;
  if (!refresh) { panel.classList.remove("enter"); void panel.offsetWidth; panel.classList.add("enter"); }
  else panel.classList.remove("enter");
  const isPage = node.type === "page" || node.type === "target";
  const page = isPage ? pages.get(node.id) : null;
  const entity = isPage ? null : entities.get(node.id);
  const kind = el("div", null, "kind");
  kind.append(dot(node.type), (TYPES[node.type]?.label || node.type) + (node.type === "target" ? " · crawl root" : ""));
  const parts = [kind, el("h2", isPage ? pageLabel(page) : entity.value)];
  if (isPage) parts.push(el("div", page.url, "sub"));
  else if (entity.url) parts.push(el("div", entity.url, "sub"));

  const actions = el("div", null, "actions");
  const target = isPage ? page.url : entity.type === "domain" ? entity.url : null;
  if (target) {
    const expand = el("button", "⤢ Expand", "go");
    expand.title = "Crawl from here and merge the results into the graph";
    expand.disabled = crawling;
    expand.onclick = () => crawl(target, $("keywords").value, Math.min(10, Number($("limit").value) || 10), node.id);
    actions.append(expand);
  }
  let auditHost = null;
  try { auditHost = isPage ? new URL(page.url).hostname : entity.type === "domain" ? entity.value : entity.type === "email" ? entity.value.split("@")[1] : null; } catch { /* not a URL */ }
  if (auditHost && typeof security !== "undefined") {
    const audit = el("button", "🛡 Audit security", "go");
    audit.title = "Grade " + auditHost + "'s headers, TLS, DNS and registration";
    audit.onclick = () => security.open("audit", {target: auditHost, run: true});
    actions.append(audit);
  }
  if (isPage && page.status === "Fetched") {
    const read = el("button", "🕷 Read with spider", "go");
    read.onclick = () => { showView("reader"); reader.open(page.url); };
    actions.append(read);
  }
  const source = isPage ? page.url : entity.url;
  if (safeHref(source)) actions.append(link("Open source ↗", source));
  if (node.type === "ticker") {
    const quote = el("button", "Load market data", "go");
    quote.onclick = () => loadTickerInto(entity.value, panel, quote);
    actions.append(quote);
  }
  parts.push(actions);

  if (isPage) {
    parts.push(section("Attributes"), attrs([
      ["status", page.status], ["depth", page.depth], ["words", page.text ? page.text.split(/\s+/).length : null],
      ["entities", page.entities.size || null], ["matches", page.matches?.join(", ")],
      ["description", page.metadata?.["og:description"] || page.metadata?.description],
    ]));
    if (page.matches?.length && page.text) {
      parts.push(section("Matched passages"));
      for (const word of page.matches) {
        const at = page.text.toLowerCase().indexOf(word.toLowerCase());
        if (at < 0) continue;
        const p = el("p", null, "passage");
        p.append(page.text.slice(Math.max(0, at - 110), at), el("mark", page.text.slice(at, at + word.length)),
                 page.text.slice(at + word.length, at + word.length + 160));
        parts.push(p);
      }
    }
    const trail = [];
    for (let step = page; step; step = pages.get(step.parent)) trail.unshift(step);
    if (trail.length > 1) {
      parts.push(section("Discovery trail"));
      const ol = el("ol", null, "trail");
      for (const step of trail) {
        const li = el("li"); const b = el("button", pageLabel(step));
        b.onclick = () => { graph.select(step.url); graph.focusOn(step.url); };
        li.append(b); ol.append(li);
      }
      parts.push(ol);
    }
  } else {
    const n = entity.sources.length;
    const conf = el("div", null, "confidence");
    const row = el("div"); row.append(el("span", "Confidence"), el("b", n >= 3 ? `Confirmed · ${n} sources` : n === 2 ? "Corroborated · 2 sources" : "Single source"));
    const meter = el("div", null, "meter"); const fill = el("i"); fill.style.width = Math.min(100, n * 34) + "%"; meter.append(fill);
    conf.append(row, meter);
    parts.push(conf, section(`Provenance (${n})`));
    const prov = el("div", null, "prov");
    for (const url of entity.sources.slice(0, 30)) {
      const p = pages.get(url);
      prov.append(jumpButton(url, p ? pageLabel(p) : url, "depth " + (p?.depth ?? "?"), p?.url === rootUrl ? "target" : "page"));
    }
    parts.push(prov, section("Attributes"), attrs([
      ["type", TYPES[entity.type]?.label], ["value", entity.value], ["detail", entity.detail],
      ["first seen", entity.firstSeen],
    ]));
  }

  const near = graph.neighbors(node.id);
  if (near.length) {
    parts.push(section(`Connected to (${near.length})`));
    const list = el("div", null, "nlist");
    for (const {node: other, relation} of near.slice(0, 80)) list.append(jumpButton(other.id, other.label || other.id, relation, other.type));
    parts.push(list);
  }
  if (page?.text) {
    const details = el("details"); details.append(el("summary", "Extracted text"), el("p", page.text));
    parts.push(details);
  }
  const keepOpen = refresh && panel.querySelector("details")?.open;
  const market = refresh ? panel.querySelector(".card") : null;
  panel.replaceChildren(...parts);
  if (market && node.type === "ticker") panel.append(market);
  if (keepOpen) panel.querySelector("details").open = true;
  panel.scrollTop = scroll;
}

$("zoomIn").onclick = () => graph.zoomAt(1.3);
$("zoomOut").onclick = () => graph.zoomAt(1 / 1.3);
$("recenter").onclick = () => graph.recenter();

function exportData() {
  return {
    root: rootUrl,
    exported: new Date().toISOString(),
    pages: [...pages.values()].map(p => ({url: p.url, parent: p.parent, depth: p.depth, status: p.status, title: p.title,
                                          matches: p.matches, entities: [...p.entities]})),
    entities: [...entities.values()],
  };
}
$("exportGraph").onclick = () => download("orbit-graph.json", "application/json", JSON.stringify(exportData(), null, 2));
$("exportJson").onclick = () => download("orbit-entities.json", "application/json", JSON.stringify(filteredEntities(), null, 2));
$("exportCsv").onclick = () => {
  const quote = v => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const rows = [["type", "value", "detail", "url", "sources", "first_seen"]].concat(
    filteredEntities().map(e => [e.type, e.value, e.detail, e.url, e.sources.length, e.firstSeen]));
  download("orbit-entities.csv", "text/csv", rows.map(r => r.map(quote).join(",")).join("\n"));
};

// ---------------- views ----------------
const VIEW_ORDER = [...document.querySelectorAll(".rail button[data-view]")].map(b => b.dataset.view);
let currentView = null;
function placeRailGlow() {
  const button = document.querySelector(".rail button[aria-pressed=true]");
  const glow = document.querySelector(".rail-glow");
  if (!button || !glow) return;
  glow.style.setProperty("--y", button.offsetTop + "px");
  glow.style.setProperty("--h", button.offsetHeight + "px");
}
addEventListener("resize", placeRailGlow);
function showView(name) {
  if (name === currentView) return;
  const direction = VIEW_ORDER.indexOf(name) - VIEW_ORDER.indexOf(currentView);
  const first = currentView === null;
  currentView = name;
  for (const button of document.querySelectorAll(".rail button[data-view]")) {
    button.setAttribute("aria-pressed", String(button.dataset.view === name));
  }
  placeRailGlow();
  const reveal = () => {
    document.documentElement.dataset.view = name;
    for (const view of document.querySelectorAll(".view")) view.hidden = view.id !== "view-" + name;
    showViewHooks(name);
    // The hooks render first, then whatever is on screen animates in.
    const shownView = $("view-" + name);
    if (name !== "security") motion.enter(shownView);   // security animates its own tool pane
    motion.decode(shownView.querySelector(".sec-head h1, .toolbar h1, .globe-head h2"));
  };
  if (first) reveal(); else motion.swap(reveal, direction);
}
function showViewHooks(name) {
  if (name === "entities") renderEntities();
  if (name === "sources") renderSources();
  // footprint.js loads after this file, so a #footprint link at boot runs before it exists.
  if (name === "footprint" && typeof footprintView !== "undefined") footprintView.show();
  if (name === "reader") reader.shown();
  if (name === "mission") mission.shown();
  if (name === "markets") { board.shown(); if (!lastMarket.length) loadMarkets(); }
  if (name === "security") security.shown();
  if (name === "hunt") hunt.shown();
}
for (const button of document.querySelectorAll(".rail button[data-view]")) button.onclick = () => showView(button.dataset.view);

function filteredEntities() {
  const query = $("entitySearch").value.trim().toLowerCase();
  return [...entities.values()].filter(e => (!typeFilter.size || typeFilter.has(e.type)) &&
    (!query || (e.value + " " + (e.detail || "") + " " + e.sources.join(" ")).toLowerCase().includes(query)));
}
function emptyRow(columns, text) {
  const tr = el("tr", null, "empty-row"); const td = el("td", text); td.colSpan = columns; tr.append(td); return tr;
}
function openInGraph(id) { showView("graph"); graph.select(id); graph.focusOn(id); }

function renderEntities() {
  const counts = {};
  for (const e of entities.values()) counts[e.type] = (counts[e.type] || 0) + 1;
  $("typeChips").replaceChildren(...Object.keys(counts).map(type => {
    const b = el("button"); b.append(dot(type), `${TYPES[type]?.label || type} ${counts[type]}`);
    b.setAttribute("aria-pressed", String(typeFilter.has(type)));
    b.onclick = () => { typeFilter.has(type) ? typeFilter.delete(type) : typeFilter.add(type); renderEntities(); };
    return b;
  }));
  const rows = filteredEntities().sort((a, b) => b.sources.length - a.sources.length || a.type.localeCompare(b.type));
  const most = Math.max(1, ...rows.map(e => e.sources.length));
  $("entityRows").replaceChildren(...(rows.length ? rows.slice(0, 2000).map(e => {
    const tr = el("tr");
    tr.style.setProperty("--c", TYPES[e.type]?.color || "#888");
    const type = el("span", null, "tag pill"); type.append(dot(e.type), TYPES[e.type]?.label || e.type);
    const tdType = el("td"); tdType.append(type);
    const count = el("td", null, "num");
    const bar = el("span", null, "srcbar"); const fill = el("i"); fill.style.width = (e.sources.length / most * 100) + "%"; bar.append(fill);
    const wrap = el("span", null, "srcwrap"); wrap.append(bar, el("b", e.sources.length)); count.append(wrap);
    tr.append(tdType, el("td", e.value, "value"), el("td", e.detail || ""), count, el("td", e.firstSeen, "muted"));
    tr.title = e.value;
    tr.onclick = () => openInGraph(e.id);
    return tr;
  }) : [emptyRow(5, entities.size ? "No entities match the filter." : "Launch a crawl to collect entities.")]));
}

function renderSources() {
  const list = [...pages.values()];
  $("sourceSummary").textContent = list.length ? `${list.filter(p => p.status === "Fetched").length} fetched of ${list.length} discovered` : "";
  $("sourceRows").replaceChildren(...(list.length ? list.map(p => {
    const tr = el("tr");
    const status = el("td", p.status); status.className = p.status === "Fetched" ? "up" : p.status === "Queued" ? "muted" : "down";
    tr.append(status, el("td", p.title || "—"), el("td", p.url), el("td", p.depth, "num"), el("td", p.entities.size, "num"),
              el("td", p.matches?.join(", ") || ""));
    tr.title = p.url;
    tr.onclick = () => openInGraph(p.url);
    return tr;
  }) : [emptyRow(6, "Launch a crawl to see the pages it reads.")]));
}
$("entitySearch").oninput = renderEntities;

// ---------------- markets ----------------
function fmt(n, digits = 2) { return n === null || n === undefined ? "—" : Number(n).toLocaleString(undefined, {maximumFractionDigits: digits, minimumFractionDigits: digits}); }
function compact(n) { return n === null || n === undefined ? "—" : Intl.NumberFormat(undefined, {notation: "compact", maximumFractionDigits: 1}).format(n); }

function sparkline(closes, vwap) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 300 84"); svg.setAttribute("preserveAspectRatio", "none"); svg.classList.add("spark");
  if (!closes || closes.length < 2) return svg;
  const values = vwap ? closes.concat([vwap]) : closes;
  const lo = Math.min(...values), hi = Math.max(...values), span = hi - lo || 1;
  const y = v => 78 - (v - lo) / span * 72;
  const pts = closes.map((c, i) => `${(i / (closes.length - 1) * 300).toFixed(1)},${y(c).toFixed(1)}`);
  const up = closes.at(-1) >= closes[0];
  const color = up ? "#4ade80" : "#f87171";
  const area = document.createElementNS(ns, "path");
  area.setAttribute("d", `M0,84 L${pts.join(" L")} L300,84 Z`); area.setAttribute("fill", up ? "rgba(74,222,128,.1)" : "rgba(248,113,113,.1)");
  const line = document.createElementNS(ns, "polyline");
  line.setAttribute("points", pts.join(" ")); line.setAttribute("fill", "none"); line.setAttribute("stroke", color);
  line.setAttribute("stroke-width", "1.6"); line.setAttribute("vector-effect", "non-scaling-stroke");
  line.style.color = color;
  svg.append(area, line);
  if (vwap) {
    const v = document.createElementNS(ns, "line");
    v.setAttribute("x1", 0); v.setAttribute("x2", 300); v.setAttribute("y1", y(vwap)); v.setAttribute("y2", y(vwap));
    v.setAttribute("stroke", "#888888"); v.setAttribute("stroke-dasharray", "4 4"); v.setAttribute("vector-effect", "non-scaling-stroke");
    const t = document.createElementNS(ns, "title"); t.textContent = "VWAP " + fmt(vwap); v.append(t);
    svg.append(v);
  }
  return svg;
}

function quoteCard(record) {
  const card = el("article", null, "card");
  const q = record.quote;
  if (q?.trend) card.classList.add("trend-" + q.trend);
  const head = el("div", null, "quote-head");
  const name = el("div"); name.append(el("h2", record.symbol), el("small", q?.name || q?.exchange || ""));
  head.append(name);
  if (q) {
    const up = (q.change_pct ?? 0) >= 0;
    const price = el("div", fmt(q.price), "price");
    const before = previousMarket.find(r => r.symbol === record.symbol)?.quote?.price;
    if (before && before !== q.price) price.classList.add(q.price > before ? "flash-up" : "flash-down");
    price.append(el("small", (up ? "▲ +" : "▼ ") + fmt(q.change_pct) + "%", up ? "up" : "down"));
    head.append(price);
    card.append(head, sparkline(q.closes, q.vwap));
    const stats = el("div", null, "qstats");
    for (const [label, value] of [["Day range", `${fmt(q.day_low)} – ${fmt(q.day_high)}`], ["Volume", compact(q.volume)],
                                  ["VWAP", fmt(q.vwap)], ["EMA 9 / 21", `${fmt(q.ema_fast)} / ${fmt(q.ema_slow)}`],
                                  ["Prev close", fmt(q.previous_close)], ["Last bar", q.last_bar ? new Date(q.last_bar).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"}) : "—"]]) {
      const d = el("div"); d.append(el("span", label), el("b", value)); stats.append(d);
    }
    card.append(stats);
    const rsi = el("div", null, "rsi");
    const top = el("div");
    top.append(`RSI 14 · ${q.rsi === null ? "—" : fmt(q.rsi, 1)}  `);
    if (q.trend) top.append(el("span", "trend " + q.trend, "chip " + (q.trend === "up" ? "up" : "down")));
    const bar = el("div", null, "bar");
    if (q.rsi !== null) { const mark = el("i"); mark.style.left = q.rsi + "%"; bar.append(mark); }
    rsi.append(top, bar);
    card.append(rsi);
  } else card.append(head);
  if (record.news?.length) {
    const list = el("ul", null, "news");
    for (const item of record.news.slice(0, 5)) {
      const li = el("li"); const mood = el("i", null, item.score > 0 ? "pos" : item.score < 0 ? "neg" : "");
      mood.title = "Headline score " + item.score;
      li.append(mood, link(item.title, item.link)); list.append(li);
    }
    card.append(list);
  }
  if (record.errors?.length) card.append(el("div", record.errors.join(" · "), "errors"));
  return card;
}

async function fetchMarket(symbols) {
  const response = await fetch("/market", {method: "POST", body: JSON.stringify({symbols})});
  if (!response.ok) throw new Error(response.status === 400 ? "Enter one to eight ticker symbols, e.g. AAPL, NVDA." : "Market data unavailable (" + response.status + ").");
  return response.json();
}

async function loadMarkets() {
  const symbols = $("symbols").value.split(/[\s,]+/).filter(Boolean);
  $("loadMarket").disabled = true;
  $("marketState").textContent = "Loading " + symbols.length + " symbols…";
  if (!lastMarket.length) $("marketCards").replaceChildren(...symbols.slice(0, 8).map(symbol => {
    const card = el("article", null, "card loading"); card.append(el("h2", symbol.toUpperCase()), el("p", "Fetching quote and headlines…", "muted"));
    return card;
  }));
  try {
    previousMarket = lastMarket;
    lastMarket = await fetchMarket(symbols);
    $("marketCards").replaceChildren(...lastMarket.map(quoteCard));
    mission.renderTicker(lastMarket);
    $("marketState").textContent = "Updated " + new Date().toLocaleTimeString();
  } catch (error) {
    $("marketState").textContent = error.message;
  } finally {
    $("loadMarket").disabled = false;
  }
}
$("marketForm").onsubmit = event => { event.preventDefault(); loadMarkets(); };
let refreshTimer = null;
$("autoRefresh").onchange = event => {
  clearInterval(refreshTimer);
  if (event.target.checked) refreshTimer = setInterval(() => { if (!$("view-markets").hidden) loadMarkets(); }, 60000);
};

function renderCrawlTickers() {
  const tickers = [...entities.values()].filter(e => e.type === "ticker");
  const box = $("crawlTickers");
  box.hidden = !tickers.length;
  if (!tickers.length) return;
  box.replaceChildren(el("span", "FOUND IN CRAWL"), ...tickers.map(t => {
    const b = el("button", "$" + t.value);
    b.onclick = () => {
      const current = $("symbols").value.split(/[\s,]+/).filter(Boolean);
      if (!current.includes(t.value)) $("symbols").value = current.concat(t.value).slice(-8).join(", ");
      loadMarkets();
    };
    return b;
  }));
}

async function loadTickerInto(symbol, panel, button) {
  button.disabled = true; button.textContent = "Loading…";
  try {
    const [record] = await fetchMarket([symbol]);
    panel.querySelector(".card")?.remove();
    panel.append(quoteCard(record));
    button.textContent = "Reload market data";
  } catch (error) {
    button.textContent = error.message;
  } finally { button.disabled = false; }
}

// ---------------- boot ----------------
setInterval(() => { $("clock").textContent = "UTC " + new Date().toISOString().slice(11, 19); }, 1000);
inspect(null);
refreshStats();
// Later scripts (mission, security, footprint…) exist once every deferred script has run.
document.addEventListener("DOMContentLoaded", () => {
  showView(location.hash === "#footprint" ? "footprint" : "mission");
  registerCommands();
});
$("cmdOpen").onclick = () => motion.openPalette();

function registerCommands() {
  const VIEWS = {mission: ["MSN", "#a78bfa", "Globe, telemetry and crawl status"], graph: ["GRF", "#38ff95", "Entity graph of the crawl"],
    reader: ["RDR", "#fb923c", "Watch the spider read each page"], security: ["SEC", "#ff4fd8", "Security toolkit"],
    hunt: ["HNT", "#a3e635", "Bug bounty programs, recon, boxes and findings"],
    entities: ["ENT", "#facc15", "Everything the crawl extracted"], sources: ["SRC", "#2dd4bf", "Every page the crawl fetched"],
    markets: ["MKT", "#f5f5f5", "Quotes, breadth and headlines"], footprint: ["FPT", "#fb7185", "Where your username is registered"]};
  const title = name => name[0].toUpperCase() + name.slice(1);
  motion.register(Object.entries(VIEWS).map(([name, [icon, color, hint]]) => ({
    id: "view:" + name, title: "Go to " + title(name), hint, icon, color, group: "View", pinned: true, keywords: name,
    run: () => showView(name)})));
  // Tools that take a target run straight away: "audit example.com", "cve log4j".
  const TARGETS = {audit: "Audit a domain", lookup: "Look up a domain or IP", fingerprint: "Fingerprint a site",
    subdomains: "Find subdomains of a domain", wayback: "Archive history of a domain", cve: "Search CVEs", ports: "Port-check a host you own"};
  motion.register(security.tools.map(t => ({
    id: "tool:" + t.id, title: t.name, hint: t.desc, icon: t.code, color: "#ff4fd8", group: t.group,
    keywords: t.id + " " + t.desc + (t.id === "lookup" ? " dig whois dns" : t.id === "pcap" ? " wireshark pcap" : t.id === "ports" ? " nmap scan" : ""),
    takes: TARGETS[t.id], word: t.id,
    run: arg => security.open(t.id, arg ? (t.id === "cve" ? {query: arg} : t.id === "ports" ? {target: arg} : {target: arg, run: true}) : undefined)})));
  motion.register([
    {id: "act:crawl", title: "Launch crawl", hint: "Crawl the target URL in the header", takes: "Crawl this URL", word: "crawl", icon: "RUN", color: "#a78bfa", group: "Action",
     keywords: "start spider osint", run: arg => { if (arg) $("url").value = /^https?:\/\//.test(arg) ? arg : "https://" + arg; $("crawlForm").requestSubmit(); }},
    {id: "act:footprint", title: "Footprint scan", hint: "Check where your username is registered", takes: "Fill in this username", word: "footprint", icon: "FPT", color: "#fb7185", group: "Action",
     keywords: "username whatsmyname sherlock", run: arg => { showView("footprint"); footprintView.fill(arg); }},
    {id: "act:quote", title: "Load quotes", hint: "Show ticker symbols in Markets", takes: "Load these symbols", word: "quote", icon: "MKT", color: "#f5f5f5", group: "Action",
     keywords: "markets stocks tickers", run: arg => { showView("markets"); if (arg) { $("symbols").value = arg.toUpperCase(); $("marketForm").requestSubmit(); } }},
    {id: "act:scope", title: "Check scope", hint: "Is a target inside the active program's scope?", takes: "Check this target", word: "scope", icon: "SCP", color: "#a3e635", group: "Hunt",
     keywords: "bug bounty in scope", run: arg => {
       const s = arg && hunt.scopeOf(arg);
       if (!arg) hunt.show("programs");
       else if (!s) motion.notify({title: "No active program", body: "Pick one in Hunt to check scope.", tone: "warn"});
       else motion.notify({title: s.state === "in" ? `${s.host} is in scope` : s.state === "out" ? `${s.host} is out of scope` : `${s.host} isn't listed`,
                           body: s.rule ? "Rule: " + s.rule : "Anything not listed counts as out of scope.", tone: s.state === "in" ? "ok" : s.state === "out" ? "bad" : "warn"});
     }},
    {id: "act:recon", title: "Recon", hint: "Passive recon of the active program's scope", icon: "REC", color: "#a3e635", group: "Hunt", keywords: "subdomains bug bounty", run: () => hunt.show("recon")},
    {id: "act:box", title: "Open box", hint: "Your lab machines", takes: "Open the box with this name", word: "box", icon: "BOX", color: "#a3e635", group: "Hunt",
     keywords: "hack the box htb machine", run: arg => arg ? hunt.openBoxNamed(arg) : hunt.show("boxes")},
    {id: "act:finding", title: "New finding", hint: "Write up a finding with a CVSS score", icon: "FND", color: "#a3e635", group: "Hunt", keywords: "report bug cvss", run: () => hunt.newFinding()},
    {id: "act:export-graph", title: "Export graph as JSON", icon: "JSN", group: "Action", keywords: "download save", run: () => $("exportGraph").click()},
    {id: "act:export-csv", title: "Export entities as CSV", icon: "CSV", group: "Action", keywords: "download save", run: () => $("exportCsv").click()},
  ]);
}
fetch("/config").then(r => r.json()).then(config => {
  $("url").value = config.seed;
  $("keywords").value = config.keywords.join(", ");
  $("limit").value = config.limit;
  $("start").disabled = false;
}).catch(() => logEvent("Could not load crawl settings"));
