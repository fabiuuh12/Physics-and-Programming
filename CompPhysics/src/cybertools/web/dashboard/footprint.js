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
  const status = h("p", {class: "fp-status"});
  const meter = h("div", {class: "fp-meter"}, h("i"));
  const counts = h("div", {class: "stat-row"});
  const cats = h("div", {class: "ops fp-cats"});
  const found = h("div", {class: "fp-grid"});
  const others = h("div");
  const lookalikePanel = h("div");
  const exportRow = h("div", {class: "row"});
  let results = [], total = 0, category = "all", controller = null, username = "";

  const form = h("form", {class: "sec-form", onsubmit: event => { event.preventDefault(); run(); }}, input, go, stop,
    h("label", {class: "consent"}, own, "This is my own username, or a brand or organisation I manage"));

  put(root, h("div", {class: "sec-pane wide fp"},
    h("header", {class: "sec-head"}, h("h1", {"data-text": "Footprint"}, "Footprint"),
      h("p", null, "See where your username is registered across hundreds of sites, spot accounts that imitate it, review the privacy settings of what you find, and check whether your email or passwords have appeared in breaches.")),
    form,
    h("div", {class: "fp-intro"},
      h("div", {class: "fp-card"}, h("b", null, "01 · Username scan"), h("span", null, "One request per site to its public profile URL, judged with the WhatsMyName detection rules. Adult and dating sites are skipped.")),
      h("div", {class: "fp-card"}, h("b", null, "02 · Lookalikes"), h("span", null, "Checks handles one character away from yours (o→0, l→1, extra underscores, “official”) on the major platforms.")),
      h("div", {class: "fp-card"}, h("b", null, "03 · Clean up"), h("span", null, "Privacy and account-deletion links for big platforms, and an export of everything found.")),
      h("div", {class: "fp-card"}, h("b", null, "04 · Breaches"), h("span", null, "Check your email on Have I Been Pwned and your passwords with the toolkit's k-anonymity audit."))),
    status, meter, counts, cats, found, others, lookalikePanel, exportRow, breachPanel(),
    h("p", {class: "muted small fp-credit"}, "Site list: ", ext("WhatsMyName", "https://github.com/WebBreacher/WhatsMyName"), " by Micah Hoffman and contributors, CC BY-SA 4.0. “Unknown” means the site blocked or changed its page, so the result could not be confirmed either way.")));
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
  const stat = (value, label, tone = "") => h("div", {class: "stat " + tone}, h("b", null, value.toLocaleString()), h("span", null, label));
  const by = state => results.filter(r => r.state === state);
  function paintCounts() {
    const done = results.length;
    put(counts, stat(by("found").length, "accounts found", "fp-found"), stat(by("free").length, "not registered"),
      stat(by("unknown").length + by("error").length, "unverified"), stat(`${done}/${total}`, "sites checked"));
    meter.firstChild.style.width = total ? (done / total * 100) + "%" : "0";
  }
  function paintCats() {
    const list = by("found");
    const tally = {};
    for (const r of list) tally[r.category] = (tally[r.category] || 0) + 1;
    put(cats, h("button", {type: "button", "aria-pressed": String(category === "all"), "data-cat": "all"}, `all ${list.length}`),
      Object.entries(tally).sort((a, b) => b[1] - a[1]).map(([c, n]) => h("button", {type: "button", "aria-pressed": String(category === c), "data-cat": c}, `${c} ${n}`)));
  }
  cats.onclick = event => { const b = event.target.closest("button"); if (b) { category = b.dataset.cat; paintCats(); paintFound(); } };
  function card(r) {
    return h("article", {class: "fp-acct", "data-cat": r.category},
      h("div", {class: "fp-top"}, h("b", null, r.site), h("span", {class: "mchip"}, r.category)),
      ext(r.url.replace(/^https?:\/\//, ""), r.url, "fp-url"),
      h("div", {class: "fp-bottom"}, h("small", null, `${r.ms} ms · HTTP ${r.status}`),
        r.privacy ? ext("Privacy & delete ↗", r.privacy, "fp-priv") : null));
  }
  function paintFound() {
    const list = by("found").filter(r => category === "all" || r.category === category).sort((a, b) => (b.privacy ? 1 : 0) - (a.privacy ? 1 : 0) || a.site.localeCompare(b.site));
    put(found, list.length ? list.map(card) : (results.length ? h("p", {class: "muted"}, "No accounts found yet.") : null));
  }
  function paintOthers() {
    const unknown = [...by("unknown"), ...by("error")].sort((a, b) => a.site.localeCompare(b.site));
    const free = by("free").sort((a, b) => a.site.localeCompare(b.site));
    put(others,
      unknown.length ? h("details", null, h("summary", null, `Unverified (${unknown.length}): the site blocked automated checks or changed its page`),
        h("div", {class: "fp-list"}, unknown.map(r => ext(r.site + (r.error ? " · " + r.error : r.status ? ` · HTTP ${r.status}` : ""), r.url))),
        h("p", {class: "muted small"}, "Open any of these to check by hand.")) : null,
      free.length ? h("details", null, h("summary", null, `Not registered (${free.length}): you could claim the name on these`),
        h("div", {class: "fp-list"}, free.map(r => ext(r.site, r.url)))) : null);
  }
  let pending = 0;
  const schedule = () => { if (!pending) pending = requestAnimationFrame(() => { pending = 0; paintCounts(); paintCats(); paintFound(); paintOthers(); }); };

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
    meter.hidden = true; put(counts); put(cats);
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
    results = []; total = 0; category = "all";
    put(found); put(others); put(lookalikePanel); put(exportRow); put(cats); put(counts);
    go.disabled = true; stop.hidden = false; meter.hidden = false;
    status.className = "fp-status"; status.textContent = "Loading the site list…";
    controller = new AbortController();
    try {
      await stream({username, own: true}, event => {
        if (event.kind === "start") { total = event.total; status.textContent = `Checking @${event.username} on ${total} sites…`; }
        if (event.kind === "result") { results.push(event); schedule(); }
        if (event.kind === "done") status.textContent = `Done: @${username} is registered on ${event.found} of ${total} sites (${event.unknown + event.error} could not be verified).`;
      }, controller.signal);
    } catch (error) {
      const stopped = error.name === "AbortError";
      status.className = "fp-status" + (stopped ? "" : " bad");
      status.textContent = stopped ? `Stopped after ${results.length} of ${total} sites.` : "⚠ " + error.message;
    } finally {
      go.disabled = false; stop.hidden = true; controller = null;
      schedule();
      if (results.length) offerNext();
      if (results.length && typeof logEvent === "function") logEvent(`Footprint of @${username}: ${by("found").length} accounts found`);
      if (!results.length) { meter.hidden = true; put(counts); put(cats); }
    }
  }
  stop.onclick = () => controller?.abort();

  function offerNext() {
    put(exportRow, h("span", {class: "muted small"}, "Export"),
      h("button", {type: "button", class: "mini", onclick: () => download(`orbit-footprint-${username}.csv`, "text/csv",
        "site,category,state,url\n" + results.map(r => [r.site, r.category, r.state, r.url].map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n"))}, "CSV"),
      h("button", {type: "button", class: "mini", onclick: () => download(`orbit-footprint-${username}.json`, "application/json", JSON.stringify({username, at: new Date().toISOString(), results}, null, 2))}, "JSON"));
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

  return {show() { input.focus(); }};
})();
