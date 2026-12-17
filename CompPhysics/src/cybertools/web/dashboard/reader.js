"use strict";
// Reader: the spider walks over a crawled page's text and catches figures, entities and keywords.
// Every highlight is a real match in the extracted text; nothing is placed for show.

const NUMBER = /(?:US)?\$\s?\d[\d,]*(?:\.\d+)?(?:\s?(?:million|billion|trillion|thousand|[MBKT])\b)?|\b\d[\d,]*(?:\.\d+)?\s?%|\b\d{1,3}(?:,\d{3})+(?:\.\d+)?\b|\b\d+(?:\.\d+)?\s(?:million|billion|trillion)\b/gi;
const STOP = new Set("a an and are as at be by for from has have how i in is it its of on or that the this to was were what when where which who why will with you your does do did can".split(" "));
const MAX_TEXT = 24000;
const MAX_TARGETS = 100;
// Sentences end at . ! or ? followed by whitespace, so "US$215.9" or "nvidia.com" stay whole.
const SENTENCE = /(?:[^.!?]|[.!?]+(?=\S))+(?:[.!?]+|$)\s*/g;

const reader = (() => {
  const $r = id => document.getElementById(id);
  const stage = $r("readerStage"), scroll = $r("readerScroll"), doc = $r("readerDoc");
  const canvas = $r("readerCanvas"), ctx = canvas.getContext("2d"), fx = $r("readerFx");
  const spider = new Spider({scale: 1.25, color: "#fdba74", glow: "rgba(251,146,60,.6)"});
  spider.speed = 360;
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const found = [];                // every catch this session, newest last
  const state = {url: null, targets: [], index: 0, mode: "idle", wait: 0, paused: false, rate: 1,
                 live: true, origin: {x: 0, y: 0}, answer: null};
  let lastTime = 0, placed = false;

  // ---------- targets ----------
  function occurrences(text, needle, limit) {
    const out = [], lower = text.toLowerCase(), n = needle.toLowerCase();
    if (n.length < 2) return out;
    for (let at = lower.indexOf(n); at >= 0 && out.length < limit; at = lower.indexOf(n, at + n.length)) {
      const before = lower[at - 1], after = lower[at + n.length];
      if ((before && /[a-z0-9]/.test(before)) || (after && /[a-z0-9]/.test(after))) continue;
      out.push(at);
    }
    return out;
  }

  function buildTargets(page) {
    const text = (page.text || "").slice(0, MAX_TEXT);
    const list = [];
    const add = (start, end, type, value, priority) => list.push({start, end, type, value, priority, caught: false});
    for (const id of page.entities || []) {
      const e = entities.get(id);
      if (!e) continue;
      const needle = e.type === "account" ? e.value.split(" ").pop() : e.type === "phone" ? e.value : e.value;
      for (const at of occurrences(text, needle, 3)) add(at, at + needle.length, e.type, e.value, 3);
    }
    for (const word of page.matches || []) for (const at of occurrences(text, word, 6)) add(at, at + word.length, "keyword", word, 2);
    for (const m of text.matchAll(NUMBER)) {
      if (list.length > 400) break;
      const value = m[0].trim();
      if (/^\d{4}$/.test(value)) continue;
      add(m.index, m.index + m[0].trimEnd().length, "figure", value, 1);
    }
    list.sort((a, b) => a.start - b.start || b.priority - a.priority);
    const kept = [];
    for (const t of list) if (!kept.length || t.start >= kept.at(-1).end) kept.push(t);
    let targets = kept.slice(0, MAX_TARGETS);
    if (!targets.length) {
      // Nothing to catch: walk the opening words of the first sentences instead.
      const re = /(?:^|[.!?]\s+)([A-Z][^.!?]{20,}?)(?=[,.;:!?]|\s\S+\s\S+\s\S+\s)/g;
      for (const m of text.matchAll(re)) {
        const start = m.index + m[0].indexOf(m[1]);
        const words = m[1].split(/\s+/).slice(0, 6).join(" ");
        targets.push({start, end: start + words.length, type: "excerpt", value: words, priority: 0, caught: false});
        if (targets.length >= 8) break;
      }
    }
    return {text, targets};
  }

  // ---------- document ----------
  function render(page, built) {
    const {text, targets} = built;
    doc.replaceChildren();
    const sentences = [...text.matchAll(SENTENCE)];
    let paragraph = null, count = 0, cursor = 0, ti = 0;
    const flushTo = (end, p) => {
      while (cursor < end) {
        const t = targets[ti];
        if (t && t.start >= cursor && t.start < end) {  // a target may run past the sentence end
          if (t.start > cursor) p.append(text.slice(cursor, t.start));
          const span = document.createElement("span");
          span.className = "target t-" + t.type + (t.caught ? " caught" : "");
          span.textContent = text.slice(t.start, t.end);
          span.dataset.index = ti;
          t.el = span;
          p.append(span);
          cursor = t.end; ti++;
        } else if (t && t.start < cursor) { ti++; }
        else { p.append(text.slice(cursor, end)); cursor = end; }
      }
    };
    const title = document.createElement("h1");
    title.textContent = page.title || page.url;
    doc.append(title);
    for (const m of sentences) {
      if (!paragraph || count >= 4) { paragraph = document.createElement("p"); doc.append(paragraph); count = 0; }
      flushTo(m.index + m[0].length, paragraph);
      count++;
    }
    if (cursor < text.length) flushTo(text.length, paragraph || doc.appendChild(document.createElement("p")));
    // Drop targets that could not be placed (for example, ones spanning a paragraph break).
    const placedTargets = targets.filter(t => t.el && t.el.isConnected);
    targets.splice(0, targets.length, ...placedTargets);
    if ((page.text || "").length > MAX_TEXT) doc.append(Object.assign(document.createElement("p"), {className: "cut", textContent: "… the rest of the page was not read."}));
    measure();
  }

  function measure() {
    const base = doc.getBoundingClientRect();
    for (const t of state.targets) {
      if (!t.el) continue;
      const r = t.el.getClientRects()[0] || t.el.getBoundingClientRect();
      t.x = r.left - base.left + Math.min(r.width / 2, 40);
      t.y = r.top - base.top + r.height / 2;
      t.w = r.width; t.h = r.height;
      t.left = r.left - base.left; t.top = r.top - base.top;
    }
  }
  new ResizeObserver(() => { resize(); measure(); }).observe(stage);

  function resize() {
    const ratio = devicePixelRatio || 1, r = stage.getBoundingClientRect();
    canvas.width = Math.round(r.width * ratio); canvas.height = Math.round(r.height * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }

  // ---------- opening pages ----------
  function readable() { return fetchOrder.filter(url => pages.get(url)?.status === "Fetched"); }

  function open(url, {fromTop = true} = {}) {
    const page = pages.get(url);
    if (!page || page.status !== "Fetched") return;
    const built = buildTargets(page);
    Object.assign(state, {url, targets: built.targets, index: 0, mode: "walk", wait: 0, answer: null});
    $r("readerEmpty").hidden = true;
    render(page, built);
    scroll.scrollTop = 0;
    const width = doc.clientWidth;
    if (fromTop || !placed) {
      // Rappel down on a silk line from above the page.
      spider.place(width * 0.5, -50, Math.PI / 2);
      spider.thread = {x: width * 0.5, y: -400};
      placed = true;
    }
    doc.classList.remove("swap"); void doc.offsetWidth; doc.classList.add("swap");
    renderReport();
    updateBar();
  }

  function nextTarget() {
    while (state.index < state.targets.length && state.targets[state.index].caught) state.index++;
    return state.targets[state.index];
  }

  function catchTarget(t, {quiet = false} = {}) {
    if (t.caught) return;
    t.caught = true;
    t.el?.classList.add("caught");
    const page = pages.get(state.url);
    const context = page.text.slice(Math.max(0, t.start - 60), Math.min(page.text.length, t.end + 80));
    found.push({type: t.type, value: t.value, url: state.url, title: page.title, context, start: t.start});
    if (!quiet && t.el && !reduced) {
      const pop = document.createElement("div");
      pop.className = "pop t-" + t.type;
      pop.textContent = t.type === "figure" ? t.value : (TYPES[t.type]?.label || t.type).toUpperCase() + " · " + t.value;
      const offset = docOffset();
      pop.style.left = (t.left + offset.x) + "px";
      pop.style.top = (t.top + offset.y - 30) + "px";
      fx.append(pop);
      setTimeout(() => pop.remove(), 1500);
    }
  }

  function skip() {
    for (const t of state.targets) catchTarget(t, {quiet: true});
    state.index = state.targets.length;
    state.mode = "done";
    renderReport(); updateBar();
  }

  function goPage(step) {
    const list = readable();
    const at = list.indexOf(state.url);
    const next = list[at + step];
    if (next) open(next);
  }

  // ---------- question ----------
  function ask(question) {
    const page = pages.get(state.url);
    if (!page) return;
    const words = question.toLowerCase().match(/[a-z0-9$%.]+/g)?.filter(w => !STOP.has(w) && w.length > 1) || [];
    if (!words.length) return;
    const text = page.text.slice(0, MAX_TEXT);
    let best = null;
    for (const m of text.matchAll(SENTENCE)) {
      const sentence = m[0].toLowerCase();
      let score = 0;
      for (const w of words) if (sentence.includes(w)) score += w.length > 4 ? 2 : 1;
      if (/\d/.test(sentence) && /how much|how many|what.*(price|revenue|cost|value)|when/.test(question.toLowerCase())) score += 1;
      if (score && (!best || score > best.score)) best = {score, start: m.index + (m[0].length - m[0].trimStart().length), end: m.index + m[0].trimEnd().length};
    }
    $r("askState").textContent = best ? "Running to the best passage…" : "No passage on this page matches.";
    if (!best) return;
    if (best.end - best.start > 260) {
      // Long run-on "sentences" (tables, menus): keep the part around the first matching word.
      const span = text.slice(best.start, best.end).toLowerCase();
      const hits = words.map(w => span.indexOf(w)).filter(i => i >= 0);
      const centre = best.start + (hits.length ? Math.min(...hits) : 0);
      let start = Math.max(best.start, centre - 60), end = Math.min(best.end, centre + 200);
      while (start > best.start && /\S/.test(text[start - 1])) start--;
      while (end < best.end && /\S/.test(text[end])) end++;
      best.start = start; best.end = end;
    }
    // Re-render with the answer as an extra target the spider visits first.
    const built = {text, targets: state.targets.filter(t => t.type !== "answer" && (t.end <= best.start || t.start >= best.end))};
    const answer = {start: best.start, end: best.end, type: "answer", value: text.slice(best.start, best.end).slice(0, 80), caught: false, priority: 9};
    built.targets.push(answer);
    built.targets.sort((a, b) => a.start - b.start);
    state.targets = built.targets;
    render(page, built);
    state.answer = answer;
    state.mode = "walk";
    answer.el?.scrollIntoView({block: "center", behavior: reduced ? "auto" : "smooth"});
  }

  // ---------- frame loop ----------
  function docOffset() {
    const d = doc.getBoundingClientRect(), s = stage.getBoundingClientRect();
    return {x: d.left - s.left, y: d.top - s.top};
  }

  function step(dt) {
    if (state.mode === "idle" || !state.url) return;
    if (spider.thread && spider.y > 60) spider.thread = null;
    if (state.mode === "bite") {
      state.wait -= dt;
      if (state.wait <= 0) state.mode = "walk";
      return;
    }
    if (state.mode === "walk") {
      const t = state.answer && !state.answer.caught ? state.answer : nextTarget();
      if (!t) {
        state.mode = "done";
        renderReport(); updateBar();
        return;
      }
      if (t.x === undefined) measure();
      if (!spider.target || spider.target.x !== t.x || spider.target.y !== t.y) {
        spider.walkTo(t.x, t.y - 2, () => {
          catchTarget(t);
          if (t === state.answer) { state.answer = null; $r("askState").textContent = "Best match highlighted in green."; }
          state.mode = "bite"; state.wait = t.type === "answer" ? 0.9 : 0.22;
          renderReport(); updateBar();
        });
      }
    }
    if (state.mode === "done" && state.live) {
      const list = readable();
      const at = list.indexOf(state.url);
      if (at >= 0 && at < list.length - 1) {
        // Climb up the silk and drop onto the next page.
        state.mode = "climb";
        spider.thread = {x: spider.x, y: scroll.scrollTop - 400};
        spider.walkTo(spider.x, scroll.scrollTop - 70, () => open(list[at + 1]));
      }
    }
  }

  function follow() {
    // Keep the spider in view by scrolling the page under it.
    if (state.mode === "climb") return;
    const h = scroll.clientHeight, y = spider.y + docOffset().y - (scroll.getBoundingClientRect().top - stage.getBoundingClientRect().top);
    if (y > h * 0.62 || y < h * 0.22) scroll.scrollTop += (y - h * 0.42) * (reduced ? 1 : 0.09);
  }

  function drawSilk(offset) {
    // Silk joins repeated values on this page, once both ends are caught.
    const groups = new Map();
    for (const t of state.targets) {
      if (!t.caught || t.x === undefined || t.type === "excerpt") continue;
      const key = t.type + ":" + t.value.toLowerCase();
      (groups.get(key) || groups.set(key, []).get(key)).push(t);
    }
    ctx.lineWidth = 1.1;
    for (const [key, list] of groups) {
      if (list.length < 2) continue;
      const color = key.startsWith("figure") ? "rgba(250,204,21,.55)" : "rgba(251,146,60,.55)";
      ctx.strokeStyle = color; ctx.shadowColor = color; ctx.shadowBlur = 6;
      for (let i = 1; i < list.length; i++) {
        const a = list[i - 1], b = list[i];
        const ax = a.x + offset.x, ay = a.y + offset.y, bx = b.x + offset.x, by = b.y + offset.y;
        const sag = Math.min(60, Math.hypot(bx - ax, by - ay) * 0.18);
        ctx.beginPath(); ctx.moveTo(ax, ay); ctx.quadraticCurveTo((ax + bx) / 2 + sag, (ay + by) / 2, bx, by); ctx.stroke();
      }
    }
    ctx.shadowBlur = 0;
    // Dragline from the last catch to the spider.
    const last = [...state.targets].reverse().find(t => t.caught && t.x !== undefined);
    if (last && state.mode !== "climb") {
      ctx.strokeStyle = "rgba(220,255,235,.18)"; ctx.lineWidth = 0.8;
      ctx.beginPath(); ctx.moveTo(last.x + offset.x, last.y + offset.y); ctx.lineTo(spider.x + offset.x, spider.y + offset.y); ctx.stroke();
    }
  }

  function frame(time) {
    const dt = Math.min(0.05, (time - (lastTime || time)) / 1000);
    lastTime = time;
    const visible = !$r("view-reader").hidden;
    if (visible && state.url) {
      const scaled = state.paused ? 0 : dt * state.rate;
      step(scaled);
      if (reduced && spider.target) { spider.place(spider.target.x, spider.target.y, spider.heading); const done = spider.onArrive; spider.target = null; spider.onArrive = null; done?.(); }
      else spider.update(scaled);
      if (!state.paused) follow();
      const r = stage.getBoundingClientRect();
      ctx.clearRect(0, 0, r.width, r.height);
      const offset = docOffset();
      drawSilk(offset);
      ctx.save(); ctx.translate(offset.x, offset.y);
      spider.draw(ctx);
      ctx.restore();
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  // ---------- report ----------
  function parseMoney(value) {
    const m = value.replace(/,/g, "").match(/\$\s?(\d+(?:\.\d+)?)\s?(million|billion|trillion|thousand|[MBKT])?/i);
    if (!m) return null;
    const unit = (m[2] || "").toLowerCase();
    const scale = {million: 1e6, m: 1e6, billion: 1e9, b: 1e9, trillion: 1e12, t: 1e12, thousand: 1e3, k: 1e3}[unit] || 1;
    return Number(m[1]) * scale;
  }

  function renderReport() {
    const page = pages.get(state.url);
    const caught = state.targets.filter(t => t.caught).length;
    const panel = $r("readerReport");
    const parts = [];
    const head = el("div", null, "kind"); head.append(dot("keyword"), "Crawler report");
    parts.push(head);
    if (page) {
      parts.push(el("h2", page.title || page.url), el("div", page.url, "sub"));
      const prog = el("div", null, "confidence");
      const row = el("div"); row.append(el("span", "This page"), el("b", `${caught} of ${state.targets.length} caught`));
      const meter = el("div", null, "meter"); const fill = el("i");
      fill.style.width = (state.targets.length ? caught / state.targets.length * 100 : 0) + "%"; meter.append(fill);
      prog.append(row, meter); parts.push(prog);
    } else {
      parts.push(el("p", "Open a fetched page to let the spider read it. With LIVE on, it follows the crawl page by page.", "placeholder"));
    }
    const counts = {};
    for (const f of found) counts[f.type] = (counts[f.type] || 0) + 1;
    const pagesRead = new Set(found.map(f => f.url)).size;
    parts.push(el("h3", "Session"), attrs([["pages read", pagesRead], ["catches", found.length],
      ...Object.entries(counts).map(([type, n]) => [(TYPES[type]?.label || type).toLowerCase(), n])]));
    const money = found.filter(f => f.type === "figure").map(f => ({...f, amount: parseMoney(f.value)})).filter(f => f.amount)
      .sort((a, b) => b.amount - a.amount);
    const seen = new Set(), top = [];
    for (const f of money) { if (!seen.has(f.value)) { seen.add(f.value); top.push(f); } if (top.length >= 5) break; }
    if (top.length) {
      parts.push(el("h3", "Largest figures"));
      const ol = el("ol", null, "figures");
      for (const f of top) {
        const li = el("li"); const b = el("button"); b.append(el("b", f.value), el("span", snippet(f, 56)));
        b.onclick = () => jump(f); li.append(b); ol.append(li);
      }
      parts.push(ol);
    }
    const repeats = new Map();
    for (const t of state.targets) if (t.caught && t.type !== "excerpt") {
      const k = t.value.toLowerCase(); repeats.set(k, (repeats.get(k) || 0) + 1);
    }
    const linked = [...repeats].filter(([, n]) => n > 1).sort((a, b) => b[1] - a[1]).slice(0, 6);
    parts.push(el("h3", "Silk (repeated on this page)"));
    parts.push(linked.length ? attrs(linked.map(([k, n]) => [k, "×" + n])) : el("p", "None yet.", "placeholder"));
    panel.replaceChildren(...parts);
    renderFound();
  }

  function snippet(f, size) {
    const at = f.context.toLowerCase().indexOf(f.value.toLowerCase());
    const start = Math.max(0, at - size / 2);
    return (start > 0 ? "…" : "") + f.context.slice(start, start + size + f.value.length) + "…";
  }

  function renderFound() {
    $r("foundCount").textContent = found.length;
    const list = $r("readerFound");
    list.replaceChildren(...found.slice(-150).reverse().map(f => {
      const b = el("button", null, "catch");
      const head = el("div"); head.append(dot(f.type === "figure" ? "target" : f.type === "answer" ? "keyword" : f.type),
        el("b", f.value), el("small", f.type === "figure" ? "Figure" : TYPES[f.type]?.label || f.type));
      b.append(head, el("p", snippet(f, 90)));
      b.onclick = () => jump(f);
      return b;
    }));
  }

  function jump(f) {
    if (f.url !== state.url) open(f.url, {fromTop: false});
    const t = state.targets.find(x => x.start === f.start);
    if (t) {
      t.el?.scrollIntoView({block: "center", behavior: reduced ? "auto" : "smooth"});
      t.el?.classList.remove("flash"); void t.el?.offsetWidth; t.el?.classList.add("flash");
      state.mode = "jump";
      spider.walkTo(t.x, t.y - 2, () => { state.mode = "bite"; state.wait = 1; });
    }
  }

  function updateBar() {
    const list = readable();
    const at = list.indexOf(state.url);
    $r("readerPage").textContent = state.url ? `Page ${at + 1} / ${list.length}` : `${list.length} pages ready`;
    $r("readerPrev").disabled = at <= 0;
    $r("readerNext").disabled = at < 0 || at >= list.length - 1;
    $r("readerSkip").disabled = !state.url || state.mode === "done";
    $r("readerPlay").textContent = state.paused ? "▶ Play" : "❚❚ Pause";
    $r("readerLive").setAttribute("aria-pressed", String(state.live));
    for (const b of document.querySelectorAll("#readerRates button")) b.setAttribute("aria-pressed", String(Number(b.dataset.rate) === state.rate));
  }

  // ---------- controls ----------
  $r("readerPlay").onclick = () => { state.paused = !state.paused; updateBar(); };
  $r("readerSkip").onclick = skip;
  $r("readerPrev").onclick = () => goPage(-1);
  $r("readerNext").onclick = () => goPage(1);
  $r("readerLive").onclick = () => { state.live = !state.live; updateBar(); };
  for (const b of document.querySelectorAll("#readerRates button")) b.onclick = () => { state.rate = Number(b.dataset.rate); updateBar(); };
  $r("askForm").onsubmit = e => { e.preventDefault(); ask($r("askInput").value); };
  for (const tab of document.querySelectorAll(".report-tabs button")) {
    tab.onclick = () => {
      for (const other of document.querySelectorAll(".report-tabs button")) other.setAttribute("aria-pressed", String(other === tab));
      $r("readerReport").hidden = tab.dataset.tab !== "report";
      $r("readerFound").hidden = tab.dataset.tab !== "found";
    };
  }

  return {
    open,
    get targets() { return state.targets; },
    reset() {
      found.length = 0;
      Object.assign(state, {url: null, targets: [], index: 0, mode: "idle", answer: null});
      doc.replaceChildren(); placed = false;
      $r("readerEmpty").hidden = false;
      renderReport(); updateBar();
    },
    pageFetched(url) {
      // With LIVE on, start reading the first page as soon as it arrives.
      if (!state.url && state.live) open(url);
      updateBar();
    },
    shown() {
      if (!state.url) { const first = readable()[0]; if (first) open(first); }
      resize(); measure(); updateBar(); renderReport();
    },
  };
})();
