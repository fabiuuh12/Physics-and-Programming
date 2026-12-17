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
  let total = 0, category = "all", controller = null, username = "";
  const latest = new Map();   // site -> its most recent result (a retry replaces the first try)
  const cards = new Map();    // site -> card node, so each found account is drawn once and never redrawn
  const results = () => [...latest.values()];

  const form = h("form", {class: "sec-form", onsubmit: event => { event.preventDefault(); run(); }}, input, depth, go, stop,
    h("label", {class: "consent"}, own, "This is my own username, or a brand or organisation I manage"));

  put(root, h("div", {class: "sec-pane wide fp"},
    h("header", {class: "sec-head"}, h("h1", {"data-text": "Footprint"}, "Footprint"),
      h("p", null, "See where your username is registered across hundreds of sites, spot accounts that imitate it, review the privacy settings of what you find, and check whether your email or passwords have appeared in breaches.")),
    form,
    h("div", {class: "fp-intro"},
      h("div", {class: "fp-card"}, h("b", null, "01 · Username scan"), h("span", null, "One request per site to its public profile URL, using the detection rules of WhatsMyName, Sherlock and Maigret. Each rule is tested against a known account and a random name first. Adult and dating sites are skipped.")),
      h("div", {class: "fp-card"}, h("b", null, "02 · Lookalikes"), h("span", null, "Checks handles one character away from yours (o→0, l→1, extra underscores, “official”) on the major platforms.")),
      h("div", {class: "fp-card"}, h("b", null, "03 · Clean up"), h("span", null, "Privacy and account-deletion links for big platforms, and an export of everything found.")),
      h("div", {class: "fp-card"}, h("b", null, "04 · Breaches"), h("span", null, "Check your email on Have I Been Pwned and your passwords with the toolkit's k-anonymity audit."))),
    status, meter, counts, cats, found, others, lookalikePanel, exportRow, breachPanel(),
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
    put(found); put(lookalikePanel); put(exportRow); put(cats); put(counts);
    stats = {found: statNode("accounts found", "fp-found"), free: statNode("not registered"), unverified: statNode("unverified"), done: statNode("sites checked")};
    resetOthers();
  }
  function paintCounts() {
    if (!stats) return;
    stats.found.textContent = tally.found.toLocaleString();
    stats.free.textContent = tally.free.toLocaleString();
    stats.unverified.textContent = (tally.unknown + tally.error).toLocaleString();
    stats.done.textContent = `${latest.size.toLocaleString()}/${total.toLocaleString()}`;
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
    if (r.state === "found" && !had) placeCard(r);
    if (r.state !== "found" && had) { had.remove(); cards.delete(r.site); }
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
    try {
      await stream({username, own: true, depth: depth.value}, event => {
        if (event.kind === "start") {
          total = event.total;
          const lists = Object.entries(event.sources || {}).map(([k, n]) => `${k} ${n}`).join(" · ");
          status.textContent = `Checking @${event.username} on ${total.toLocaleString()} sites${lists ? " (" + lists + ")" : ""}…`;
        }
        if (event.kind === "result") { take(event); schedule(); }
        if (event.kind === "retry") status.textContent = `Retrying ${event.count} sites that timed out or refused the first request…`;
        if (event.kind === "done") status.textContent = `Done: @${username} is registered on ${event.found} of ${total.toLocaleString()} sites (${event.unknown + event.error} could not be verified).`;
      }, controller.signal);
    } catch (error) {
      const stopped = error.name === "AbortError";
      status.className = "fp-status" + (stopped ? "" : " bad");
      status.textContent = stopped ? `Stopped after ${latest.size} of ${total} sites.` : "⚠ " + error.message;
    } finally {
      go.disabled = false; depth.disabled = false; stop.hidden = true; controller = null;
      finish();
      if (latest.size) offerNext();
      if (latest.size && typeof logEvent === "function") logEvent(`Footprint of @${username}: ${tally.found} accounts found`);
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
    } catch (error) { note.className = "sec-error"; note.textContent = "⚠ " + error.message; }
  }

  if (!root.hidden) input.focus();   // opened straight at #footprint
  return {show() { input.focus(); }};
})();
