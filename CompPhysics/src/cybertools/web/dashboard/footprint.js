"use strict";
// Footprint view: where one of your usernames is registered (WhatsMyName site list), handles that look
// like yours on the major platforms, privacy links for what was found, and breach checks.
const footprintView = (() => {
  const root = document.getElementById("view-footprint");
  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "style") node.style.cssText = value;
      else if (key.startsWith("on")) node[key] = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
    return node;
  }
  const put = (node, ...kids) => node.replaceChildren(...kids.flat(Infinity).filter(k => k !== null && k !== undefined && k !== false));
  const ext = (text, url, cls) => { const a = h("a", {class: cls, href: url, target: "_blank", rel: "noopener noreferrer"}, text); return a; };

  async function stream(body, onEvent, signal) {
    const response = await fetch("/footprint", {method: "POST", body: JSON.stringify(body), signal});
    if (!response.ok) {
      let message = `Scan failed (${response.status}).`;
      try { message = (await response.json()).error || message; } catch { /* not JSON */ }
      throw new Error(message);
    }
    const reader = response.body.getReader(), decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const {value, done} = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, {stream: true});
      let i;
      while ((i = buffer.indexOf("\n")) >= 0) { const line = buffer.slice(0, i); buffer = buffer.slice(i + 1); if (line) onEvent(JSON.parse(line)); }
    }
  }

  // ------------------------------------------------------------ radar
  // While a scan runs a sweep circles the radar and every account found lands as a blip in its category's
  // sector. When the scan ends the sweep fades and the blips stay as a map of where the username lives.
  const CAT_COLORS = {social: "#fb7185", coding: "#38ff95", gaming: "#a78bfa", tech: "#2dd4bf", music: "#fb923c", finance: "#facc15",
    business: "#e5e5e5", images: "#ff4fd8", art: "#ff4fd8", video: "#f472b6", blog: "#93c5fd", hobby: "#fbbf24", news: "#fda4af"};
  const SPARE = ["#60a5fa", "#c084fc", "#34d399", "#f9a8d4", "#fcd34d", "#5eead4", "#fdba74", "#a5b4fc"];
  const hash = text => { let x = 2166136261; for (const ch of text) x = Math.imul(x ^ ch.charCodeAt(0), 16777619); return (x >>> 0) / 4294967296; };
  const catColor = c => CAT_COLORS[c] || SPARE[Math.floor(hash(c) * SPARE.length)];

  function makeRadar() {
    const canvas = h("canvas", {"aria-hidden": "true"});
    const tip = h("div", {class: "fp-radar-tip", hidden: true});
    const node = h("div", {class: "fp-radar", role: "img", "aria-label": "Radar of found accounts by category"}, canvas, tip);
    const ctx = canvas.getContext("2d");
    const blips = new Map();          // site -> blip
    const sectors = [];               // categories in order of first appearance
    let phase = "idle";               // idle | scan | done
    let sweepStart = 0, endedAt = 0, raf = 0, hover = null, size = 0, dpr = 1, foundCount = 0;
    const SPIN = 2600;                // ms per sweep revolution

    const geometry = () => ({c: size / 2, r: size / 2 - 50});   // room for category labels round the rim
    function target(b) {
      const n = Math.max(1, sectors.length), i = sectors.indexOf(b.cat);
      const width = (Math.PI * 2) / n;
      return {angle: -Math.PI / 2 + width * i + width * (0.15 + 0.7 * b.jitter), radius: 0.22 + 0.7 * b.depth};
    }
    function point(b) {
      const {c, r} = geometry();
      return {x: c + Math.cos(b.angle) * b.radius * r, y: c + Math.sin(b.angle) * b.radius * r};
    }

    function add(result) {
      if (blips.has(result.site)) return null;
      if (!sectors.includes(result.category)) sectors.push(result.category);
      const b = {site: result.site, cat: result.category, color: catColor(result.category), jitter: hash(result.site), depth: hash(result.site + "#"),
                 born: performance.now(), major: !!result.privacy};
      Object.assign(b, target(b));
      blips.set(result.site, b);
      wake();
      return b;
    }
    function remove(site) { if (blips.delete(site)) wake(); }
    function reset() { blips.clear(); sectors.length = 0; phase = "idle"; foundCount = 0; hover = null; tip.hidden = true; wake(); }
    function start() { reset(); phase = "scan"; sweepStart = performance.now(); wake(); }
    function finish() { if (phase === "scan") { phase = "done"; endedAt = performance.now(); wake(); } }
    function setCount(n) { foundCount = n; }
    function screenPoint(site) {
      const b = blips.get(site); if (!b) return null;
      const rect = canvas.getBoundingClientRect(), p = point(b);
      return {x: rect.left + p.x * rect.width / size, y: rect.top + p.y * rect.height / size, color: b.color};
    }

    function resize() {
      dpr = Math.min(2, devicePixelRatio || 1);
      size = canvas.clientWidth;
      canvas.width = Math.round(size * dpr); canvas.height = Math.round(size * dpr);
    }
    new ResizeObserver(() => { resize(); wake(); }).observe(canvas);

    function wake() { if (!raf) raf = requestAnimationFrame(frame); }
    function frame(now) {
      raf = 0;
      if (!size || root.hidden) return;          // drawn again when the view is shown
      const busy = draw(now);
      if (busy && !motion.still) wake();
    }

    function draw(now) {
      const {c, r} = geometry();
      const accent = getComputedStyle(document.documentElement).getPropertyValue("--accent").trim() || "#fb7185";
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, size, size);
      let busy = phase === "scan";

      // dish
      const dish = ctx.createRadialGradient(c, c, 0, c, c, r);
      dish.addColorStop(0, "rgba(251,113,133,.07)"); dish.addColorStop(0.7, "rgba(20,10,14,.55)"); dish.addColorStop(1, "rgba(6,6,6,.9)");
      ctx.fillStyle = dish; ctx.beginPath(); ctx.arc(c, c, r, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(251,113,133,.16)"; ctx.lineWidth = 1;
      for (const k of [0.25, 0.5, 0.75]) { ctx.beginPath(); ctx.arc(c, c, r * k, 0, Math.PI * 2); ctx.stroke(); }
      ctx.strokeStyle = "rgba(251,113,133,.45)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(c, c, r, 0, Math.PI * 2); ctx.stroke();
      ctx.strokeStyle = "rgba(251,113,133,.1)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(c - r, c); ctx.lineTo(c + r, c); ctx.moveTo(c, c - r); ctx.lineTo(c, c + r); ctx.stroke();
      for (let d = 0; d < 360; d += 5) {          // rim ticks
        const a = d * Math.PI / 180, long = d % 30 === 0;
        ctx.strokeStyle = long ? "rgba(251,113,133,.6)" : "rgba(251,113,133,.25)";
        ctx.beginPath(); ctx.moveTo(c + Math.cos(a) * (r + 3), c + Math.sin(a) * (r + 3));
        ctx.lineTo(c + Math.cos(a) * (r + (long ? 11 : 7)), c + Math.sin(a) * (r + (long ? 11 : 7))); ctx.stroke();
      }

      // sector dividers and labels, once there is more than one category
      if (sectors.length > 1) {
        const width = Math.PI * 2 / sectors.length;
        sectors.forEach((cat, i) => {
          const a = -Math.PI / 2 + width * i;
          ctx.strokeStyle = "rgba(255,255,255,.05)";
          ctx.beginPath(); ctx.moveTo(c + Math.cos(a) * r * 0.12, c + Math.sin(a) * r * 0.12); ctx.lineTo(c + Math.cos(a) * r, c + Math.sin(a) * r); ctx.stroke();
          if (phase === "done" && sectors.length <= 18) {
            const mid = a + width / 2;
            ctx.fillStyle = catColor(cat); ctx.globalAlpha = 0.85;
            ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
            ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(cat.toUpperCase().slice(0, 9), c + Math.cos(mid) * (r + 22), c + Math.sin(mid) * (r + 22));
            ctx.globalAlpha = 1;
          }
        });
      }

      // sweep
      const sweep = -Math.PI / 2 + ((now - sweepStart) / SPIN) * Math.PI * 2;
      let sweepAlpha = phase === "scan" ? 1 : phase === "done" ? Math.max(0, 1 - (now - endedAt) / 700) : 0;
      if (sweepAlpha > 0) {
        busy = true;
        ctx.save(); ctx.globalAlpha = sweepAlpha;
        if (ctx.createConicGradient) {
          const TRAIL = Math.PI / 2.2, f = TRAIL / (Math.PI * 2);   // a fading wedge behind the line
          const g = ctx.createConicGradient(sweep - TRAIL, c, c);
          g.addColorStop(0, "rgba(251,113,133,0)"); g.addColorStop(f * 0.8, "rgba(251,113,133,.16)"); g.addColorStop(f, "rgba(251,113,133,.42)");
          g.addColorStop(Math.min(1, f + 0.002), "rgba(251,113,133,0)");
          ctx.fillStyle = g;
          ctx.beginPath(); ctx.moveTo(c, c); ctx.arc(c, c, r, sweep - TRAIL, sweep); ctx.closePath(); ctx.fill();
        }
        ctx.strokeStyle = accent; ctx.lineWidth = 2; ctx.shadowColor = accent; ctx.shadowBlur = 14;
        ctx.beginPath(); ctx.moveTo(c, c); ctx.lineTo(c + Math.cos(sweep) * r, c + Math.sin(sweep) * r); ctx.stroke();
        ctx.restore();
      }

      // constellation lines between neighbours in a category, once the scan is done
      if (phase === "done") {
        const fade = Math.min(1, (now - endedAt) / 900);
        if (fade < 1) busy = true;
        const byCat = new Map();
        for (const b of blips.values()) { if (!byCat.has(b.cat)) byCat.set(b.cat, []); byCat.get(b.cat).push(b); }
        ctx.lineWidth = 1;
        for (const [cat, list] of byCat) {
          list.sort((a, b) => a.radius - b.radius);
          ctx.strokeStyle = catColor(cat); ctx.globalAlpha = 0.22 * fade;
          ctx.beginPath();
          list.forEach((b, i) => { const p = point(b); i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); });
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }

      // blips
      for (const b of blips.values()) {
        const goal = target(b);
        // sectors re-divide as new categories appear: glide to the new spot
        let da = goal.angle - b.angle; da = Math.atan2(Math.sin(da), Math.cos(da));
        if (Math.abs(da) > 0.002 || Math.abs(goal.radius - b.radius) > 0.002) {
          b.angle += da * 0.12; b.radius += (goal.radius - b.radius) * 0.12; busy = true;
        }
        const p = point(b);
        const age = Math.max(0, now - b.born);   // the frame's timestamp can predate the blip
        let glow = 0.55;
        if (sweepAlpha > 0) {                       // afterglow behind the sweep line
          let behind = sweep - b.angle; behind = ((behind % (Math.PI * 2)) + Math.PI * 2) % (Math.PI * 2);
          glow = Math.max(glow, 1 - behind / (Math.PI * 0.9));
        }
        if (phase !== "scan") glow = 0.85;
        const grow = age < 450 ? 1 + 0.6 * Math.sin(Math.min(1, age / 450) * Math.PI) : 1;
        const radius = (b.major ? 4.6 : 3.4) * (age < 450 ? Math.min(1, age / 160) : 1) * grow * (hover === b ? 1.5 : 1);
        if (age < 1100) {                           // landing ping
          busy = true;
          const t = age / 1100;
          ctx.strokeStyle = b.color; ctx.globalAlpha = (1 - t) * 0.9; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(p.x, p.y, 4 + t * 22, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.globalAlpha = glow;
        ctx.shadowColor = b.color; ctx.shadowBlur = 8 + glow * 10;
        ctx.fillStyle = b.color;
        ctx.beginPath(); ctx.arc(p.x, p.y, radius, 0, Math.PI * 2); ctx.fill();
        ctx.shadowBlur = 0; ctx.globalAlpha = 1;
      }

      // centre read-out
      ctx.fillStyle = "rgba(5,5,5,.75)";
      ctx.beginPath(); ctx.arc(c, c, r * 0.17, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(251,113,133,.35)"; ctx.stroke();
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = "#fff1f2"; ctx.shadowColor = accent; ctx.shadowBlur = 12;
      ctx.font = `700 ${Math.round(r * 0.13)}px ui-monospace, SFMono-Regular, Menlo, monospace`;
      ctx.fillText(phase === "idle" ? "◎" : String(foundCount), c, c - r * 0.03);
      ctx.shadowBlur = 0;
      ctx.fillStyle = "rgba(251,113,133,.85)";
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(phase === "idle" ? "READY" : phase === "scan" ? "SCANNING" : "FOUND", c, c + r * 0.085);
      return busy;
    }

    // hover a blip for its name, click it to jump to its card
    function nearest(event) {
      const rect = canvas.getBoundingClientRect();
      const x = (event.clientX - rect.left) * size / rect.width, y = (event.clientY - rect.top) * size / rect.height;
      let best = null, bestD = 14;
      for (const b of blips.values()) { const p = point(b); const d = Math.hypot(p.x - x, p.y - y); if (d < bestD) { best = b; bestD = d; } }
      return best;
    }
    canvas.onpointermove = event => {
      const b = nearest(event);
      if (b !== hover) { hover = b; wake(); }
      canvas.style.cursor = b ? "pointer" : "";
      if (!b) { tip.hidden = true; return; }
      const p = point(b);
      tip.hidden = false;
      tip.style.setProperty("--c", b.color);
      tip.replaceChildren(h("b", null, b.site), h("span", null, b.cat));
      tip.style.left = (p.x / size * 100) + "%"; tip.style.top = (p.y / size * 100) + "%";
    };
    canvas.onpointerleave = () => { hover = null; tip.hidden = true; wake(); };
    canvas.onclick = event => { const b = nearest(event); if (b) onPick(b.site); };
    let onPick = () => {};

    return {node, add, remove, reset, start, finish, setCount, screenPoint, wake, set onPick(fn) { onPick = fn; }};
  }
  const radar = makeRadar();

  // A found account flies from its blip to its card, when both are on screen.
  let flying = 0;
  function fly(site, cardNode) {
    if (motion.still || flying > 6 || root.hidden) return;
    const from = radar.screenPoint(site);
    const to = cardNode.getBoundingClientRect();
    if (!from || to.bottom < 0 || to.top > innerHeight || !to.width) return;
    const dot = h("i", {class: "fp-fly"});
    dot.style.setProperty("--c", from.color);
    document.body.append(dot);
    flying++;
    const dx = to.left + 18 - from.x, dy = to.top + 18 - from.y;
    const path = [
      {transform: `translate(${from.x}px, ${from.y}px) scale(.6)`, opacity: 0},
      {transform: `translate(${from.x + dx * 0.35}px, ${from.y + dy * 0.35 - 60}px) scale(1.4)`, opacity: 1, offset: 0.35},
      {transform: `translate(${from.x + dx}px, ${from.y + dy}px) scale(.8)`, opacity: 1},
    ];
    dot.animate(path, {duration: 750, easing: "cubic-bezier(.5,0,.3,1)"}).finished.finally(() => {
      dot.remove(); flying--;
      cardNode.classList.add("fp-land");
      setTimeout(() => cardNode.classList.remove("fp-land"), 700);
    });
  }

  // ------------------------------------------------------------ layout
  const input = h("input", {placeholder: "your username or brand handle", spellcheck: "false", autocapitalize: "none", maxlength: "41", "aria-label": "Username"});
  const own = h("input", {type: "checkbox"});
  const go = h("button", {class: "primary"}, "Scan footprint");
  const stop = h("button", {type: "button", hidden: true}, "Stop");
  const depth = h("select", {"aria-label": "Scan depth", title: "How many site lists to check"},
    h("option", {value: "quick"}, "Quick · ~600 sites"),
    h("option", {value: "standard"}, "Standard · ~850 sites"),
    h("option", {value: "deep", selected: true}, "Deep · ~1,450 sites"));
  const status = h("p", {class: "fp-status"});
  const meter = h("div", {class: "fp-meter"}, h("i"));
  const counts = h("div", {class: "stat-row"});
  const cats = h("div", {class: "ops fp-cats"});
  const found = h("div", {class: "fp-grid"});
  const others = h("div");
  const lookalikePanel = h("div");
  const exportRow = h("div", {class: "row"});
  let total = 0, category = "all", controller = null, username = "", intro = null;
  const latest = new Map();   // site -> its most recent result (a retry replaces the first try)
  const cards = new Map();    // site -> card node, so each found account is drawn once and never redrawn
  const results = () => [...latest.values()];

  const form = h("form", {class: "sec-form", onsubmit: event => { event.preventDefault(); run(); }}, input, depth, go, stop,
    h("label", {class: "consent"}, own, "This is my own username, or a brand or organisation I manage"));

  put(root, h("div", {class: "sec-pane wide fp"},
    h("header", {class: "sec-head"}, h("h1", {"data-text": "Footprint"}, "Footprint"),
      h("p", null, "See where your username is registered across hundreds of sites, spot accounts that imitate it, review the privacy settings of what you find, and check whether your email or passwords have appeared in breaches.")),
    form,
    h("div", {class: "fp-dash"}, radar.node, h("div", {class: "fp-side"}, intro = h("div", {class: "fp-intro"},
      h("div", {class: "fp-card"}, h("b", null, "01 · Username scan"), h("span", null, "One request per site to its public profile URL, using the detection rules of WhatsMyName, Sherlock and Maigret. Each rule is tested against a known account and a random name first. Adult and dating sites are skipped.")),
      h("div", {class: "fp-card"}, h("b", null, "02 · Lookalikes"), h("span", null, "Checks handles one character away from yours (o→0, l→1, extra underscores, “official”) on the major platforms.")),
      h("div", {class: "fp-card"}, h("b", null, "03 · Clean up"), h("span", null, "Privacy and account-deletion links for big platforms, and an export of everything found.")),
      h("div", {class: "fp-card"}, h("b", null, "04 · Breaches"), h("span", null, "Check your email on Have I Been Pwned and your passwords with the toolkit's k-anonymity audit."))),
      status, meter, counts, cats)),
    found, others, lookalikePanel, exportRow, breachPanel(),
    h("p", {class: "muted small fp-credit"}, "Site lists: ", ext("WhatsMyName", "https://github.com/WebBreacher/WhatsMyName"), " (CC BY-SA 4.0), ", ext("Sherlock", "https://github.com/sherlock-project/sherlock"), " (MIT) and ", ext("Maigret", "https://github.com/soxoj/maigret"), " (MIT). “Unknown” means the site blocked or changed its page, so the result could not be confirmed either way.")));
  meter.hidden = true;

  function breachPanel() {
    const email = h("input", {type: "email", placeholder: "you@example.com", spellcheck: "false", "aria-label": "Your email"});
    const open = h("button", {type: "button", class: "mini", onclick: () => {
      window.open("https://haveibeenpwned.com/", "_blank", "noopener");
      if (email.value) navigator.clipboard?.writeText(email.value).catch(() => {});
    }}, "Check on Have I Been Pwned ↗");
    return h("article", {class: "spanel fp-breach"}, h("h3", null, "Breaches"),
      h("p", {class: "muted small"}, "Have I Been Pwned checks your email against known data breaches. Its lookup only runs on its own site, so the button opens it and copies your email to paste in."),
      h("div", {class: "row"}, email, open,
        h("button", {type: "button", class: "mini", onclick: () => security.open("password")}, "Audit a password (k-anonymity)"),
        h("button", {type: "button", class: "mini", onclick: () => security.open("generate")}, "Generate a strong password")));
  }

  // ------------------------------------------------------------ rendering
  // Everything below updates nodes in place: a found account's card is inserted once and never rebuilt,
  // so cards already on screen don't replay their entrance animation while results keep streaming in.
  const tally = {found: 0, free: 0, unknown: 0, error: 0};
  let stats = null;
  function statNode(label, tone = "") {
    const b = h("b", null, "0");
    counts.append(h("div", {class: "stat " + tone}, b, h("span", null, label)));
    return b;
  }
  function resetView() {
    latest.clear(); cards.clear(); chips.clear(); total = 0; category = "all";
    for (const k in tally) tally[k] = 0;
    intro.hidden = true;
    radar.start();
    put(found); put(lookalikePanel); put(exportRow); put(cats); put(counts);
    stats = {found: statNode("accounts found", "fp-found"), free: statNode("not registered"), unverified: statNode("unverified"), done: statNode("sites checked")};
    resetOthers();
  }
  function paintCounts() {
    if (!stats) return;
    motion.count(stats.found, tally.found);
    motion.count(stats.free, tally.free);
    motion.count(stats.unverified, tally.unknown + tally.error);
    motion.count(stats.done, latest.size, n => `${Math.round(n).toLocaleString()}/${total.toLocaleString()}`);
    radar.setCount(tally.found);
    meter.firstChild.style.width = total ? (latest.size / total * 100) + "%" : "0";
  }

  const chips = new Map();    // category -> chip button
  function paintCats() {
    const byCat = {all: 0};
    for (const site of cards.keys()) { const c = latest.get(site).category; byCat[c] = (byCat[c] || 0) + 1; byCat.all++; }
    if (!byCat.all) { put(cats); chips.clear(); return; }
    for (const [c, n] of Object.entries(byCat)) {
      let chip = chips.get(c);
      if (!chip) { chip = h("button", {type: "button", "data-cat": c}); chips.set(c, chip); }
      chip.textContent = `${c} ${n}`;
      chip.setAttribute("aria-pressed", String(category === c));
    }
    for (const [c, chip] of chips) if (!byCat[c]) { chip.remove(); chips.delete(c); }
    const order = ["all", ...Object.keys(byCat).filter(c => c !== "all").sort((a, b) => byCat[b] - byCat[a] || a.localeCompare(b))];
    order.forEach((c, i) => { if (cats.children[i] !== chips.get(c)) cats.insertBefore(chips.get(c), cats.children[i] || null); });
  }
  cats.onclick = event => {
    const b = event.target.closest("button"); if (!b) return;
    category = b.dataset.cat;
    for (const [site, node] of cards) node.hidden = category !== "all" && latest.get(site).category !== category;
    paintCats();
  };

  // Accounts with a privacy link first, then by name.
  const rank = r => (r.privacy ? "0" : "1") + r.site.toLowerCase();
  function card(r) {
    return h("article", {class: "fp-acct", "data-cat": r.category, "data-rank": rank(r)},
      h("div", {class: "fp-top"}, h("b", null, r.site), h("span", {class: "mchip"}, r.category)),
      ext(r.url.replace(/^https?:\/\//, ""), r.url, "fp-url"),
      h("div", {class: "fp-bottom"}, h("small", null, `${r.ms} ms · HTTP ${r.status}`, r.source ? h("span", {class: "fp-src"}, " · " + r.source) : null),
        r.privacy ? ext("Privacy & delete ↗", r.privacy, "fp-priv") : null));
  }
  radar.onPick = site => {
    const node = cards.get(site); if (!node) return;
    if (node.hidden) { category = "all"; for (const n of cards.values()) n.hidden = false; paintCats(); }
    node.scrollIntoView({behavior: motion.still ? "auto" : "smooth", block: "center"});
    node.classList.add("fp-land"); setTimeout(() => node.classList.remove("fp-land"), 1400);
  };
  function placeCard(r) {
    const node = card(r);
    node.hidden = category !== "all" && r.category !== category;
    const key = node.dataset.rank;
    let before = null;
    for (const other of found.children) if (other.dataset.rank > key) { before = other; break; }
    found.insertBefore(node, before);
    cards.set(r.site, node);
  }

  // The unverified and free lists can run to hundreds of links. They start closed, are filled when opened,
  // only gain new links while open, and are sorted once the scan ends, so they don't churn mid-scan.
  const box = () => ({list: h("div", {class: "fp-list"}), summary: h("summary"), node: null, shown: new Set()});
  const unknownBox = box(), freeBox = box();
  unknownBox.node = h("details", null, unknownBox.summary, unknownBox.list, h("p", {class: "muted small"}, "Open any of these to check by hand."));
  freeBox.node = h("details", null, freeBox.summary, freeBox.list);
  const inBox = (b, r) => b === unknownBox ? r.state === "unknown" || r.state === "error" : r.state === "free";
  const label = r => r.state === "free" ? r.site : r.site + (r.error ? " · " + r.error : r.status ? ` · HTTP ${r.status}` : "");
  function fillBox(b, rebuild) {
    if (!b.node.open && !rebuild) return;
    const list = results().filter(r => inBox(b, r));
    if (rebuild) {
      list.sort((x, y) => x.site.localeCompare(y.site));
      b.shown = new Set(list.map(r => r.site));
      put(b.list, list.map(r => ext(label(r), r.url)));
      return;
    }
    for (const r of list) if (!b.shown.has(r.site)) { b.shown.add(r.site); b.list.append(ext(label(r), r.url)); }
  }
  unknownBox.node.ontoggle = () => { if (unknownBox.node.open) fillBox(unknownBox, true); };
  freeBox.node.ontoggle = () => { if (freeBox.node.open) fillBox(freeBox, true); };
  function resetOthers() {
    for (const b of [unknownBox, freeBox]) { b.node.open = false; b.shown.clear(); put(b.list); }
    put(others);
  }
  function paintOthers(final = false) {
    const nUnknown = tally.unknown + tally.error, nFree = tally.free;
    unknownBox.summary.textContent = `Unverified (${nUnknown}): the site blocked automated checks or changed its page`;
    freeBox.summary.textContent = `Not registered (${nFree}): you could claim the name on these`;
    if (nUnknown && !unknownBox.node.isConnected) others.prepend(unknownBox.node);
    if (nFree && !freeBox.node.isConnected) others.append(freeBox.node);
    fillBox(unknownBox, final); fillBox(freeBox, final);
  }

  function take(r) {
    const before = latest.get(r.site);
    if (before) tally[before.state]--;
    latest.set(r.site, r); tally[r.state]++;
    const had = cards.get(r.site);
    if (r.state === "found" && !had) { placeCard(r); radar.add(r); fly(r.site, cards.get(r.site)); }
    if (r.state !== "found" && had) { had.remove(); cards.delete(r.site); radar.remove(r.site); }
    if (before && before.state !== r.state) {
      // A retry moved the site to another list: drop its old link so the lists stay accurate.
      for (const b of [unknownBox, freeBox]) if (b.shown.delete(r.site)) fillBox(b, true);
    }
  }

  let pending = 0;
  const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; paintCounts(); paintCats(); paintOthers(); }); };
  function finish() {
    if (pending) { cancelAnimationFrame(pending); pending = 0; }
    paintCounts(); paintCats(); paintOthers(true);
    radar.finish();
    if (!cards.size && latest.size) put(found, h("p", {class: "muted"}, "No accounts found."));
  }

  // ------------------------------------------------------------ scans
  const HANDLE = /^[A-Za-z0-9._-]{1,40}$/;
  // A full name or a handle with spaces or symbols: offer the usual username forms of it.
  function suggest(raw) {
    const parts = raw.toLowerCase().normalize("NFKD").replace(/[\u0300-\u036f]/g, "").split(/[^a-z0-9]+/).filter(Boolean);
    const options = [];
    const add = v => { if (HANDLE.test(v) && !options.includes(v)) options.push(v); };
    if (parts.length > 1) {
      const [first, last] = [parts[0], parts[parts.length - 1]];
      for (const sep of ["", ".", "_", "-"]) add(parts.join(sep));
      add(first[0] + last); add(first + last[0]); add(last + first); add(last + "." + first);
    } else if (parts.length) add(parts[0]);
    meter.hidden = true; put(counts); put(cats); stats = null;
    status.className = "fp-status";
    put(status, "Usernames can't contain spaces or symbols, so this scan checks one handle at a time. ",
      options.length ? ["Common forms of “" + raw + "”: ", options.slice(0, 8).map(v => h("button", {type: "button", class: "mini fp-suggest", onclick: () => { input.value = v; run(); }}, "@" + v))] : "Enter a handle such as jane_doe.");
  }

  async function run() {
    const raw = input.value.trim().replace(/^@/, "");
    if (!raw) return;
    if (!own.checked) { status.className = "fp-status bad"; status.textContent = "⚠ Confirm that this is your own username, or a brand or organisation you manage."; return; }
    if (/\s/.test(raw) || !HANDLE.test(raw)) { suggest(raw); return; }
    username = raw;
    resetView();
    go.disabled = true; depth.disabled = true; stop.hidden = false; meter.hidden = false;
    status.className = "fp-status"; status.textContent = "Loading the site list…";
    controller = new AbortController();
    let finished = false, failure = null;
    try {
      await stream({username, own: true, depth: depth.value}, event => {
        if (event.kind === "start") {
          total = event.total;
          const lists = Object.entries(event.sources || {}).map(([k, n]) => `${k} ${n}`).join(" · ");
          status.textContent = `Checking @${event.username} on ${total.toLocaleString()} sites${lists ? " (" + lists + ")" : ""}…`;
        }
        if (event.kind === "result") { take(event); schedule(); }
        if (event.kind === "retry") status.textContent = `Retrying ${event.count} sites that timed out or refused the first request…`;
        if (event.kind === "done") finished = true;
        if (event.kind === "done") status.textContent = `Done: @${username} is registered on ${event.found} of ${total.toLocaleString()} sites (${event.unknown + event.error} could not be verified).`;
      }, controller.signal);
    } catch (error) {
      const stopped = error.name === "AbortError";
      status.className = "fp-status" + (stopped ? "" : " bad");
      status.textContent = stopped ? `Stopped after ${latest.size} of ${total} sites.` : "⚠ " + error.message;
      if (!stopped) failure = error.message;
    } finally {
      go.disabled = false; depth.disabled = false; stop.hidden = true; controller = null;
      finish();
      if (latest.size) offerNext();
      if (latest.size && typeof logEvent === "function") logEvent(`Footprint of @${username}: ${tally.found} accounts found`);
      if (finished) motion.notify({title: `Footprint of @${username} done`, body: `Registered on ${tally.found} of ${total.toLocaleString()} sites · ${tally.free} names free to claim`,
        tone: "ok", accent: "#fb7185", action: root.hidden ? {label: "Show results", run: () => showView("footprint")} : null});
      else if (failure) motion.notify({title: "Footprint scan failed", body: failure, tone: "bad"});
      if (!latest.size) { meter.hidden = true; put(counts); put(cats); stats = null; }
    }
  }
  stop.onclick = () => controller?.abort();

  function offerNext() {
    put(exportRow, h("span", {class: "muted small"}, "Export"),
      h("button", {type: "button", class: "mini", onclick: () => download(`orbit-footprint-${username}.csv`, "text/csv",
        "site,category,source,state,url\n" + results().map(r => [r.site, r.category, r.source || "", r.state, r.url].map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n"))}, "CSV"),
      h("button", {type: "button", class: "mini", onclick: () => download(`orbit-footprint-${username}.json`, "application/json", JSON.stringify({username, depth: depth.value, at: new Date().toISOString(), results: results()}, null, 2))}, "JSON"));
    put(lookalikePanel, h("article", {class: "spanel"}, h("h3", null, "Lookalike handles"),
      h("p", {class: "muted small"}, "Impersonators often register a handle one character away from yours. Check variants of @" + username + " on the major platforms."),
      h("button", {type: "button", class: "mini", onclick: lookalikeScan}, "Check lookalikes")));
  }

  async function lookalikeScan() {
    const grid = new Map();   // variant -> site -> result
    let variants = [], sites = [];
    const table = h("div", {class: "scroll-table"});
    const note = h("p", {class: "muted small"}, "Generating variants…");
    put(lookalikePanel, h("article", {class: "spanel"}, h("h3", null, "Lookalike handles"), note, table));
    const paint = () => {
      put(table, h("table", {class: "subs fp-look"},
        h("thead", null, h("tr", null, h("th", null, "Handle"), sites.map(s => h("th", null, s.replace(" (User)", ""))))),
        h("tbody", null, variants.map(v => h("tr", null, h("td", {class: "name"}, "@" + v), sites.map(s => {
          const r = grid.get(v)?.get(s);
          return h("td", {class: "fp-cell " + (r ? r.state : "wait")}, r ? (r.state === "found" ? ext("taken ↗", r.url) : r.state === "free" ? "free" : "?") : "·");
        }))))));
    };
    try {
      await stream({username, own: true, lookalikes: true}, event => {
        if (event.kind === "variants") { variants = event.variants; sites = event.sites; note.textContent = `${variants.length} variants × ${sites.length} platforms. “Taken” may be a real person who simply shares the name; look before reporting.`; }
        if (event.kind === "result") { if (!grid.has(event.username)) grid.set(event.username, new Map()); grid.get(event.username).set(event.site, event); }
        paint();
      });
      let taken = 0;
      for (const row of grid.values()) for (const r of row.values()) if (r.state === "found") taken++;
      motion.notify({title: "Lookalike check done", body: `${taken} of ${variants.length * sites.length} lookalike handles are taken`, tone: taken ? "warn" : "ok", accent: "#fb7185"});
    } catch (error) { note.className = "sec-error"; note.textContent = "⚠ " + error.message; }
  }

  if (!root.hidden) input.focus();   // opened straight at #footprint
  return {
    show() { radar.wake(); input.focus(); },
    fill(name) { if (name) input.value = name.replace(/^@/, ""); (own.checked ? input : own).focus(); },
  };
})();
