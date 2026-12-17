"use strict";
// Hunt: organise authorised testing. Bug bounty programs with a scope guard that every network tool obeys,
// passive recon of in-scope assets, a tracker for lab machines (Hack The Box and similar) with nmap import and
// CVE lookups, and findings with a CVSS 3.1 calculator and report export.
// Everything is stored in this browser (localStorage) and can be exported or imported as JSON.
const hunt = (() => {
  const root = document.getElementById("view-hunt");
  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "style") node.style.cssText = value;
      else if (key.startsWith("on")) node[key] = value;
      else if (key === "value") node.value = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
    return node;
  }
  const put = (node, ...kids) => node.replaceChildren(...kids.flat(Infinity).filter(k => k !== null && k !== undefined && k !== false));
  const ext = (text, url) => h("a", {href: url, target: "_blank", rel: "noopener noreferrer"}, text);
  const fmtDate = t => t ? new Date(t).toLocaleString(undefined, {dateStyle: "medium", timeStyle: "short"}) : "—";
  const save = (name, mime, text) => {
    const a = h("a", {href: URL.createObjectURL(new Blob([text], {type: mime})), download: name});
    document.body.append(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const copy = (text, what = "Copied") => navigator.clipboard?.writeText(text).then(() => motion.notify({title: what, tone: "ok", timeout: 2200, accent: "#a3e635"}), () => {});

  // ------------------------------------------------------------ storage
  const KEY = "orbit.hunt.v1";
  const blank = () => ({programs: [], active: null, guard: true, boxes: [], findings: [], recon: {}});
  let db = (() => { try { return {...blank(), ...JSON.parse(localStorage.getItem(KEY) || "{}")}; } catch { return blank(); } })();
  let timer = 0;
  const store = () => { clearTimeout(timer); timer = setTimeout(() => localStorage.setItem(KEY, JSON.stringify(db)), 150); };
  const uid = () => Math.random().toString(36).slice(2, 9) + Date.now().toString(36).slice(-4);
  const program = id => db.programs.find(p => p.id === id);
  const activeProgram = () => program(db.active);

  // ------------------------------------------------------------ scope
  // Rules, one per line: example.com (that host only), *.example.com (its subdomains), an IPv4 address,
  // a CIDR range such as 10.0.0.0/24, or a URL (its host is used). Out-of-scope rules always win.
  const IPV4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;
  const ipInt = ip => { const m = IPV4.exec(ip); return m && m.slice(1).every(n => +n < 256) ? m.slice(1).reduce((a, n) => a * 256 + +n, 0) : null; };
  function hostOf(target) {
    let t = String(target || "").trim();
    if (/^[a-z][a-z0-9+.-]*:\/\//i.test(t)) { try { return new URL(t).hostname.toLowerCase(); } catch { return ""; } }
    return t.replace(/[/?#].*$/, "").replace(/:\d+$/, "").replace(/\.$/, "").toLowerCase();
  }
  function parseRule(line) {
    const raw = line.replace(/#.*$/, "").trim();
    if (!raw) return null;
    const cidr = /^(\d+\.\d+\.\d+\.\d+)\/(\d{1,2})$/.exec(raw);
    if (cidr && ipInt(cidr[1]) !== null && +cidr[2] <= 32) return {raw, kind: "range", base: ipInt(cidr[1]), bits: +cidr[2]};
    if (ipInt(raw) !== null) return {raw, kind: "ip", value: raw};
    if (raw.startsWith("*.")) { const base = hostOf(raw.slice(2)); return base ? {raw, kind: "wildcard", value: base} : {raw, kind: "bad"}; }
    const host = hostOf(raw);
    return /^[a-z0-9.-]+\.[a-z]{2,}$/.test(host) || host === "localhost" ? {raw, kind: "host", value: host} : {raw, kind: "bad"};
  }
  function matches(rule, host) {
    if (!rule || rule.kind === "bad") return false;
    if (rule.kind === "host" || rule.kind === "ip") return host === rule.value;
    if (rule.kind === "wildcard") return host.endsWith("." + rule.value);
    const ip = ipInt(host);
    if (ip === null) return false;
    const mask = rule.bits === 0 ? 0 : (0xffffffff << (32 - rule.bits)) >>> 0;
    return ((ip & mask) >>> 0) === ((rule.base & mask) >>> 0);
  }
  const rules = text => String(text || "").split(/\n/).map(parseRule).filter(Boolean);
  function scopeOf(p, target) {
    const host = hostOf(target);
    const out = rules(p.outScope).find(r => matches(r, host));
    if (out) return {state: "out", host, rule: out.raw};
    const inside = rules(p.inScope).find(r => matches(r, host));
    if (inside) return {state: "in", host, rule: inside.raw};
    return {state: "unlisted", host};
  }
  // Tools that send traffic to the target's own servers. Lookups in third-party sources (certificate logs,
  // public DNS, the Internet Archive, registries, the NVD) don't touch the target, so the guard lets them through.
  const TOUCHES = new Set(["headers", "tls", "fingerprint", "ports", "crawl"]);
  let lastWarning = "", lastWarningAt = 0;
  const LOCAL = /^(localhost|127\.\d+\.\d+\.\d+|::1|0\.0\.0\.0)$/;
  // guard(target) returns null when the request may go ahead, or the reason it was stopped.
  function guard(target, tool = "crawl") {
    if (!db.guard || !target || !TOUCHES.has(tool)) return null;
    const p = activeProgram();
    if (!p) return null;
    const host = hostOf(target);
    if (!host || LOCAL.test(host) || host.endsWith(".localhost")) return null;
    if (db.boxes.some(b => b.ip === host || (b.hostname && hostOf(b.hostname) === host))) return null;   // your lab machines
    const s = scopeOf(p, host);
    if (s.state === "in") return null;
    const why = s.state === "out" ? `${host} is out of scope for ${p.name} (rule: ${s.rule}).` : `${host} is not listed in ${p.name}'s scope.`;
    if (why !== lastWarning || Date.now() - lastWarningAt > 4000)   // an audit trips it twice (headers and TLS): warn once
      motion.notify({title: "Scope guard stopped a request", body: why, tone: "warn", action: {label: "Open scope", run: () => show("programs")}});
    lastWarning = why; lastWarningAt = Date.now();
    return why + " The scope guard stopped the request; edit the scope or switch the guard off in Hunt.";
  }

  async function call(tool, params = {}) {
    const stop = guard(params.target, tool);
    if (stop) throw new Error(stop);
    const response = await fetch("/security", {method: "POST", body: JSON.stringify({tool, ...params})});
    let data = null;
    try { data = await response.json(); } catch { /* not JSON */ }
    if (!response.ok || !data || data.error) throw new Error(data?.error || `Request failed (${response.status}).`);
    return data;
  }

  // ------------------------------------------------------------ CVSS 3.1
  const CVSS = {
    AV: ["Attack vector", {N: ["Network", .85], A: ["Adjacent", .62], L: ["Local", .55], P: ["Physical", .2]}],
    AC: ["Attack complexity", {L: ["Low", .77], H: ["High", .44]}],
    PR: ["Privileges required", {N: ["None", .85], L: ["Low", .62], H: ["High", .27]}],
    UI: ["User interaction", {N: ["None", .85], R: ["Required", .62]}],
    S: ["Scope", {U: ["Unchanged", 0], C: ["Changed", 0]}],
    C: ["Confidentiality", {H: ["High", .56], L: ["Low", .22], N: ["None", 0]}],
    I: ["Integrity", {H: ["High", .56], L: ["Low", .22], N: ["None", 0]}],
    A: ["Availability", {H: ["High", .56], L: ["Low", .22], N: ["None", 0]}],
  };
  const DEFAULT_VECTOR = {AV: "N", AC: "L", PR: "N", UI: "N", S: "U", C: "N", I: "N", A: "N"};
  const roundUp = x => { const n = Math.round(x * 100000); return n % 10000 === 0 ? n / 100000 : (Math.floor(n / 10000) + 1) / 10; };
  function cvssScore(v) {
    const w = (m, k) => CVSS[m][1][k][1];
    const changed = v.S === "C";
    const pr = v.PR === "L" ? (changed ? .68 : .62) : v.PR === "H" ? (changed ? .5 : .27) : .85;
    const iss = 1 - (1 - w("C", v.C)) * (1 - w("I", v.I)) * (1 - w("A", v.A));
    const impact = changed ? 7.52 * (iss - .029) - 3.25 * (iss - .02) ** 15 : 6.42 * iss;
    const exploitability = 8.22 * w("AV", v.AV) * w("AC", v.AC) * pr * w("UI", v.UI);
    if (impact <= 0) return 0;
    return roundUp(Math.min(changed ? 1.08 * (impact + exploitability) : impact + exploitability, 10));
  }
  const severityOf = s => s === 0 ? "none" : s < 4 ? "low" : s < 7 ? "medium" : s < 9 ? "high" : "critical";
  const vectorString = v => "CVSS:3.1/" + Object.keys(CVSS).map(k => `${k}:${v[k]}`).join("/");

  // ------------------------------------------------------------ nmap import
  // Accepts XML (-oX), normal (-oN) or grepable (-oG) output that you ran yourself.
  function parseNmap(text) {
    const out = {ip: null, hostname: null, os: null, services: []};
    const add = s => { if (!out.services.some(x => x.port === s.port && x.proto === s.proto)) out.services.push(s); };
    if (/^\s*<\?xml|<nmaprun/.test(text)) {
      const xml = new DOMParser().parseFromString(text, "application/xml");
      if (xml.querySelector("parsererror")) throw new Error("That XML could not be read.");
      const host = xml.querySelector("host");
      if (!host) throw new Error("No host in this scan.");
      out.ip = host.querySelector("address[addrtype=ipv4]")?.getAttribute("addr") || host.querySelector("address")?.getAttribute("addr") || null;
      out.hostname = host.querySelector("hostnames hostname")?.getAttribute("name") || null;
      out.os = host.querySelector("os osmatch")?.getAttribute("name") || null;
      for (const port of host.querySelectorAll("ports port")) {
        const service = port.querySelector("service");
        add({port: +port.getAttribute("portid"), proto: port.getAttribute("protocol"), state: port.querySelector("state")?.getAttribute("state") || "",
             name: service?.getAttribute("name") || "", product: service?.getAttribute("product") || "",
             version: [service?.getAttribute("version"), service?.getAttribute("extrainfo") && `(${service.getAttribute("extrainfo")})`].filter(Boolean).join(" "),
             tls: service?.getAttribute("tunnel") === "ssl"});
      }
    } else {
      const report = /Nmap scan report for (\S+)(?: \((\d+\.\d+\.\d+\.\d+)\))?/.exec(text);
      if (report) { out.ip = report[2] || (ipInt(report[1]) !== null ? report[1] : null); if (report[2]) out.hostname = report[1]; }
      const grep = /Host: (\d+\.\d+\.\d+\.\d+) \(([^)]*)\).*?Ports: (.*?)(?:\t|$)/m.exec(text);
      if (grep) {
        out.ip = grep[1]; out.hostname = grep[2] || out.hostname;
        for (const entry of grep[3].split(/,\s*/)) {
          const [port, state, proto, , name, , product] = entry.split("/");
          if (+port) add({port: +port, proto, state, name, product: product || "", version: "", tls: false});
        }
      }
      for (const line of text.split(/\n/)) {
        const m = /^(\d+)\/(tcp|udp)\s+(open|closed|filtered|open\|filtered|unfiltered)\s+(\S+)(?:\s+(.*))?$/.exec(line.trim());
        if (m) {
          const detail = (m[5] || "").trim();
          const [product, ...rest] = detail.split(/\s+(?=\d)/);
          add({port: +m[1], proto: m[2], state: m[3], name: m[4].replace(/^ssl\//, ""), product: product || "", version: rest.join(" "), tls: m[4].startsWith("ssl/")});
        }
      }
      const os = /OS details: (.+)|Service Info: .*OS: ([^;]+)/.exec(text);
      if (os) out.os = (os[1] || os[2]).trim();
    }
    if (!out.services.length) throw new Error("No ports found. Paste the output of an nmap scan (normal, grepable or XML).");
    out.services.sort((a, b) => a.port - b.port);
    return out;
  }
  // "OpenSSH" + "8.2p1 Ubuntu 4ubuntu0.5" -> "OpenSSH 8.2"
  const cveQuery = s => {
    const product = (s.product || s.name || "").replace(/\b(httpd|daemon|server)\b/gi, "").trim();
    const version = (/\d+(?:\.\d+){0,2}/.exec(s.version || "") || [""])[0];
    return product ? (product + " " + version).trim() : "";
  };

  // ------------------------------------------------------------ layout
  const TABS = [["programs", "Programs & scope"], ["recon", "Recon"], ["boxes", "Boxes"], ["findings", "Findings"]];
  let tab = "programs", editing = null, openBox = null, editingFinding = null, reconRun = null;
  let repaintList = () => {};   // the left-hand list of the open tab, redrawn as its item is edited
  const tabBar = h("nav", {class: "hunt-tabs", role: "tablist"});
  const activeSelect = h("select", {"aria-label": "Active program", onchange: () => { db.active = activeSelect.value || null; store(); paintHeader(); render(); }});
  const guardToggle = h("input", {type: "checkbox", onchange: () => { db.guard = guardToggle.checked; store(); paintHeader(); }});
  const guardLabel = h("label", {class: "hunt-guard"}, guardToggle, h("span", null, "Scope guard"));
  const tester = h("input", {placeholder: "Check a target against scope…", spellcheck: "false", "aria-label": "Check a target against scope"});
  const testerOut = h("span", {class: "hunt-verdict"});
  tester.oninput = () => paintVerdict(tester.value, testerOut);
  const body = h("div", {class: "hunt-body"});
  put(root, h("div", {class: "sec-pane wide hunt"},
    h("header", {class: "sec-head"}, h("h1", {"data-text": "Hunt"}, "Hunt"),
      h("p", null, "Organise authorised testing: bug bounty programs and their scope, passive recon of in-scope assets, lab machines you are working on, and the findings you report.")),
    h("div", {class: "hunt-bar"}, h("label", {class: "hunt-active"}, h("span", null, "Active program"), activeSelect), guardLabel,
      h("div", {class: "hunt-test"}, tester, testerOut)),
    tabBar, body));

  function paintVerdict(value, node) {
    const p = activeProgram();
    if (!value.trim()) { put(node); node.className = "hunt-verdict"; return; }
    if (!p) { node.className = "hunt-verdict"; node.textContent = "Choose an active program first."; return; }
    const s = scopeOf(p, value);
    node.className = "hunt-verdict " + s.state;
    node.textContent = s.state === "in" ? `✓ in scope · ${s.rule}` : s.state === "out" ? `✕ out of scope · ${s.rule}` : "? not listed: treat as out of scope";
  }
  function paintHeader() {
    put(activeSelect, h("option", {value: ""}, db.programs.length ? "None" : "No programs yet"),
      db.programs.map(p => h("option", {value: p.id, selected: p.id === db.active}, p.name)));
    guardToggle.checked = db.guard;
    guardLabel.classList.toggle("on", db.guard && !!activeProgram());
    guardLabel.title = db.guard ? (activeProgram() ? `Every network tool refuses targets outside ${activeProgram().name}'s scope.` : "Pick an active program to enforce its scope.") : "The guard is off: tools accept any target.";
    paintVerdict(tester.value, testerOut);
    put(tabBar, TABS.map(([id, label]) => {
      const n = id === "programs" ? db.programs.length : id === "boxes" ? db.boxes.length : id === "findings" ? db.findings.length : null;
      return h("button", {type: "button", role: "tab", "aria-selected": String(tab === id), onclick: () => show(id)}, label, n ? h("b", null, n) : null);
    }));
  }
  function render() {
    paintHeader();
    const views = {programs: renderPrograms, recon: renderRecon, boxes: renderBoxes, findings: renderFindings};
    put(body, views[tab]());
    motion.enter(body);
  }
  function show(id) {
    if (id) tab = id;
    if (typeof showView === "function" && root.hidden) showView("hunt");
    render();
  }

  // ------------------------------------------------------------ programs
  const PLATFORMS = ["HackerOne", "Bugcrowd", "Intigriti", "YesWeHack", "Synack", "Private / VDP", "Other"];
  function renderPrograms() {
    const list = h("div", {class: "hunt-list"});
    repaintList = () => put(list,
      h("button", {type: "button", class: "primary", onclick: () => { const p = {id: uid(), name: "New program", platform: "HackerOne", url: "", inScope: "", outScope: "", rules: "", automation: false, created: Date.now()};
        db.programs.push(p); editing = p.id; if (!db.active) db.active = p.id; store(); render(); }}, "+ New program"),
      db.programs.map(p => {
        const inN = rules(p.inScope).filter(r => r.kind !== "bad").length, outN = rules(p.outScope).filter(r => r.kind !== "bad").length;
        const found = db.findings.filter(f => f.program === p.id).length;
        return h("button", {type: "button", class: "hunt-item" + (p.id === editing ? " sel" : ""), onclick: () => { editing = p.id; render(); }},
          h("b", null, p.name, p.id === db.active ? h("span", {class: "hunt-pill live"}, "active") : null),
          h("small", null, `${p.platform} · ${inN} in · ${outN} out${found ? ` · ${found} findings` : ""}`));
      }));
    const p = program(editing) || db.programs[0];
    if (p) editing = p.id;
    repaintList();
    if (p) editing = p.id;
    const editor = p ? programEditor(p) : h("div", {class: "spanel hunt-empty"}, h("h3", null, "Start with a program"),
      h("p", null, "Add a bug bounty program and paste its scope. With the scope guard on, every network tool in ORBIT checks the target first and refuses anything that isn't in scope, so a typo never sends traffic somewhere you aren't allowed to test."));
    const io = h("div", {class: "row hunt-io"},
      h("button", {type: "button", class: "mini", onclick: () => save(`orbit-hunt-${new Date().toISOString().slice(0, 10)}.json`, "application/json", JSON.stringify(db, null, 2))}, "Export everything (JSON)"),
      h("label", {class: "mini hunt-import"}, "Import JSON", h("input", {type: "file", accept: ".json,application/json", onchange: async event => {
        try {
          const data = JSON.parse(await event.target.files[0].text());
          if (!Array.isArray(data.programs) || !Array.isArray(data.boxes) || !Array.isArray(data.findings)) throw new Error("Not an ORBIT Hunt export.");
          db = {...blank(), ...data}; store(); render();
          motion.notify({title: "Hunt data imported", body: `${db.programs.length} programs · ${db.boxes.length} boxes · ${db.findings.length} findings`, tone: "ok", accent: "#a3e635"});
        } catch (error) { motion.notify({title: "Import failed", body: error.message, tone: "bad"}); }
      }})),
      h("span", {class: "muted small"}, "Stored only in this browser. Export to back it up."));
    return h("div", null, h("div", {class: "hunt-split"}, list, editor), io);
  }
  function programEditor(p) {
    const field = (label, input) => h("label", {class: "hunt-field"}, h("span", null, label), input);
    const set = key => event => { p[key] = event.target.type === "checkbox" ? event.target.checked : event.target.value; store(); repaintList(); if (key === "name" || key === "platform") paintHeader(); if (key === "inScope" || key === "outScope") paintRules(); };
    const preview = h("div", {class: "hunt-rules"});
    const paintRules = () => put(preview,
      [["in", p.inScope], ["out", p.outScope]].map(([kind, text]) => rules(text).map(r =>
        h("span", {class: `hunt-rule ${kind} ${r.kind}`, title: r.kind === "bad" ? "Not understood: use a host, *.domain, an IP or a CIDR range" : r.kind}, (kind === "in" ? "✓ " : "✕ ") + r.raw))));
    paintRules();
    const test = h("input", {placeholder: "app.example.com", spellcheck: "false"}), verdict = h("span", {class: "hunt-verdict"});
    test.oninput = () => {
      const s = scopeOf(p, test.value);
      verdict.className = "hunt-verdict " + (test.value.trim() ? s.state : "");
      verdict.textContent = !test.value.trim() ? "" : s.state === "in" ? `✓ in scope · ${s.rule}` : s.state === "out" ? `✕ out of scope · ${s.rule}` : "? not listed: treat as out of scope";
    };
    return h("article", {class: "spanel hunt-editor"},
      h("div", {class: "hunt-grid2"},
        field("Name", h("input", {value: p.name, oninput: set("name")})),
        field("Platform", h("select", {onchange: set("platform")}, PLATFORMS.map(x => h("option", {selected: x === p.platform}, x)))),
        field("Program page", h("input", {value: p.url, placeholder: "https://hackerone.com/…", oninput: set("url")}))),
      h("div", {class: "hunt-grid2"},
        field("In scope · one per line", h("textarea", {rows: 7, spellcheck: "false", placeholder: "*.example.com\napi.example.com\n203.0.113.0/24", value: p.inScope, oninput: set("inScope")})),
        field("Out of scope · always wins", h("textarea", {rows: 7, spellcheck: "false", placeholder: "status.example.com\n*.corp.example.com", value: p.outScope, oninput: set("outScope")}))),
      preview,
      h("p", {class: "muted small"}, "example.com matches that host only; *.example.com matches its subdomains (add example.com too if the apex is in scope). IPs, CIDR ranges and URLs work as well. Anything not listed is treated as out of scope."),
      field("Program rules to remember", h("textarea", {rows: 3, placeholder: "Rate limits, required headers, banned test types, safe-harbour notes…", value: p.rules, oninput: set("rules")})),
      h("label", {class: "consent"}, h("input", {type: "checkbox", checked: p.automation, onchange: set("automation")}), "This program allows automated requests (Recon may send one HTTPS request to each in-scope host)"),
      h("div", {class: "row"}, h("span", {class: "muted small"}, "Test a target"), test, verdict),
      h("div", {class: "row"},
        p.id === db.active ? h("span", {class: "hunt-pill live"}, "Active program") : h("button", {type: "button", class: "mini", onclick: () => { db.active = p.id; store(); render(); }}, "Make active"),
        p.url ? ext("Open program page ↗", p.url) : null, h("span", {class: "spacer"}),
        h("button", {type: "button", class: "mini danger", onclick: () => {
          if (!confirm(`Delete ${p.name}? Its findings are kept.`)) return;
          db.programs = db.programs.filter(x => x.id !== p.id); if (db.active === p.id) db.active = null; editing = null; store(); render();
        }}, "Delete program")));
  }

  // ------------------------------------------------------------ recon
  const RISKY = /(^|[.-])(dev|test|stag(e|ing)|uat|qa|admin|vpn|jenkins|git(lab)?|internal|old|backup|beta|preprod|sandbox)([.-]|$)/;
  function renderRecon() {
    const p = activeProgram();
    if (!p) return h("article", {class: "spanel hunt-empty"}, h("h3", null, "Recon needs an active program"),
      h("p", null, "Recon only looks at hosts inside a program's scope. Add a program and make it active first."), h("button", {type: "button", class: "mini", onclick: () => show("programs")}, "Go to programs"));
    const wild = rules(p.inScope).find(r => r.kind === "wildcard") || rules(p.inScope).find(r => r.kind === "host");
    const saved = db.recon[p.id];
    const domain = h("input", {value: saved?.domain || wild?.value || "", placeholder: "example.com", spellcheck: "false", "aria-label": "Root domain"});
    const limit = h("select", {"aria-label": "Hosts to probe"}, [10, 25, 50, 100].map(n => h("option", {value: n, selected: n === 25}, `${n} hosts`)));
    const touch = h("input", {type: "checkbox", checked: !!p.automation, disabled: !p.automation});
    const go = h("button", {class: "primary"}, "Run recon");
    const stopButton = h("button", {type: "button", hidden: true}, "Stop");
    const status = h("p", {class: "fp-status"});
    const stats = h("div", {class: "stat-row"});
    const table = h("tbody");
    const extra = h("div", {class: "hunt-recon-extra"});
    const statNodes = {};
    const stat = (key, label, tone = "") => { const b = h("b", null, "0"); statNodes[key] = b; return h("div", {class: "stat " + tone}, b, h("span", null, label)); };
    put(stats, stat("names", "names in cert logs"), stat("in", "in scope", "fp-found"), stat("out", "out or unlisted"), stat("live", "resolving"), stat("web", "answered HTTPS/HTTP"));
    const rowsByHost = new Map();
    function row(r) {
      const tr = rowsByHost.get(r.host) || h("tr");
      rowsByHost.set(r.host, tr);
      put(tr,
        h("td", {class: "mono"}, r.host, r.risky ? h("span", {class: "hunt-pill warn"}, "staging-like") : null),
        h("td", null, h("span", {class: "hunt-pill " + r.scope}, r.scope === "in" ? "in scope" : r.scope === "out" ? "out" : "unlisted")),
        h("td", {class: "mono"}, r.ip || (r.state === "dns" ? "…" : r.scope === "in" && r.state === "done" ? "no A record" : "—")),
        h("td", null, r.org || ""),
        h("td", null, r.status ? `${r.status}${r.title ? " · " + r.title : ""}` : r.state === "web" ? "…" : ""),
        h("td", {class: "hunt-tech"}, (r.tech || []).slice(0, 5).map(t => h("span", {class: "mchip"}, t))),
        h("td", {class: "hunt-actions"}, r.scope === "in" ? [
          h("button", {type: "button", class: "mini", title: "Site audit", onclick: () => security.open("audit", {target: r.host, run: true})}, "Audit"),
          h("button", {type: "button", class: "mini", title: "Archived URLs", onclick: () => security.open("wayback", {target: r.host, run: true})}, "Wayback"),
          h("button", {type: "button", class: "mini", title: "Log a finding on this host", onclick: () => newFinding({asset: r.host, program: p.id})}, "+ Finding")] : null));
      if (!tr.isConnected) table.append(tr);
      return tr;
    }
    function paintStats(rows) {
      motion.count(statNodes.names, rows.length);
      motion.count(statNodes.in, rows.filter(r => r.scope === "in").length);
      motion.count(statNodes.out, rows.filter(r => r.scope !== "in").length);
      motion.count(statNodes.live, rows.filter(r => r.ip).length);
      motion.count(statNodes.web, rows.filter(r => r.status).length);
    }
    function paintExtra(run) {
      put(extra,
        run.wayback ? h("article", {class: "spanel"}, h("h3", null, "Archive history ", h("small", null, run.domain)),
          h("p", {class: "muted"}, `Captured on ${run.wayback.captures} days since ${run.wayback.first || "never"}. Archived URLs by type: `,
            Object.entries(run.wayback.kinds || {}).map(([k, n]) => `${k} ${n}`).join(" · ") || "none"),
          h("button", {type: "button", class: "mini", onclick: () => security.open("wayback", {target: run.domain, run: true})}, "Open in Wayback history")) : null,
        h("div", {class: "row"}, h("span", {class: "muted small"}, run.at ? "Last run " + fmtDate(run.at) : ""), h("span", {class: "spacer"}),
          h("button", {type: "button", class: "mini", onclick: () => save(`orbit-recon-${run.domain}.csv`, "text/csv",
            "host,scope,ip,network,status,title,technologies\n" + run.rows.map(r => [r.host, r.scope, r.ip || "", r.org || "", r.status || "", r.title || "", (r.tech || []).join(" ")]
              .map(v => `"${String(v).replace(/"/g, '""')}"`).join(",")).join("\n"))}, "Export CSV")));
    }
    if (saved) { saved.rows.forEach(row); paintStats(saved.rows); paintExtra(saved); status.textContent = `${saved.rows.length} names for ${saved.domain}.`; }

    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const base = hostOf(domain.value);
      if (!base) return;
      if (scopeOf(p, "x." + base).state !== "in" && scopeOf(p, base).state !== "in") { status.className = "fp-status bad"; status.textContent = `⚠ Neither ${base} nor its subdomains are in ${p.name}'s scope.`; return; }
      status.className = "fp-status";
      reconRun = {stopped: false};
      const mine = reconRun;
      go.disabled = true; stopButton.hidden = false;
      put(table); rowsByHost.clear();
      const run = {domain: base, at: Date.now(), rows: [], wayback: null};
      try {
        status.textContent = `Reading certificate-transparency logs for ${base}…`;
        // crt.sh and the archive are third-party sources: asking them about the domain sends nothing to its hosts.
        const names = await fetch("/security", {method: "POST", body: JSON.stringify({tool: "subdomains", target: base})}).then(r => r.json());
        if (names.error) throw new Error(names.error);
        const hosts = [...new Set([base, ...names.names.map(n => n.name.replace(/^\*\./, ""))])];
        run.rows = hosts.map(host => ({host, scope: scopeOf(p, host).state, risky: RISKY.test(host), state: "listed"}));
        run.rows.sort((a, b) => (a.scope === "in" ? 0 : 1) - (b.scope === "in" ? 0 : 1) || b.risky - a.risky || a.host.localeCompare(b.host));
        run.rows.forEach(row); paintStats(run.rows);
        const targets = run.rows.filter(r => r.scope === "in").slice(0, +limit.value);
        status.textContent = `${hosts.length} names, ${run.rows.filter(r => r.scope === "in").length} in scope. Resolving ${targets.length}${touch.checked ? " and checking which answer on the web" : ""}…`;
        let next = 0;
        const worker = async () => {
          while (next < targets.length && !mine.stopped) {
            const r = targets[next++];
            r.state = "dns"; row(r);
            try {
              const dns = await call("lookup", {target: r.host});
              r.ip = dns.address || null; r.org = dns.network?.org || dns.network?.isp || "";
            } catch { r.ip = null; }
            if (r.ip && touch.checked && !mine.stopped) {
              r.state = "web"; row(r);
              try { const web = await call("fingerprint", {target: r.host}); r.status = web.status; r.title = web.title; r.tech = web.technologies.map(t => t.name + (t.version ? " " + t.version : "")); }
              catch { /* no web server */ }
            }
            r.state = "done"; row(r); paintStats(run.rows);
          }
        };
        await Promise.all([worker(), worker(), worker()]);
        try {
          const w = await fetch("/security", {method: "POST", body: JSON.stringify({tool: "wayback", target: base})}).then(r => r.json());
          if (!w.error) run.wayback = {captures: w.captures, first: w.first, kinds: w.kinds || {}};
        } catch { /* archive busy */ }
        db.recon[p.id] = run; store();
        paintExtra(run);
        const live = run.rows.filter(r => r.ip).length;
        status.textContent = mine.stopped ? `Stopped. ${live} in-scope hosts resolved.` : `Done: ${hosts.length} names, ${run.rows.filter(r => r.scope === "in").length} in scope, ${live} resolving, ${run.rows.filter(r => r.status).length} answering on the web.`;
        motion.notify({title: `Recon of ${base} done`, body: `${live} in-scope hosts resolve · ${run.rows.filter(r => r.risky && r.scope === "in").length} look like staging or admin`, tone: "ok", accent: "#a3e635",
          action: root.hidden ? {label: "Show results", run: () => show("recon")} : null});
      } catch (error) {
        status.className = "fp-status bad"; status.textContent = "⚠ " + error.message;
      } finally { go.disabled = false; stopButton.hidden = true; }
    }}, domain, limit, go, stopButton,
      h("label", {class: "consent", title: p.automation ? "" : "Turn on 'allows automated requests' in the program to enable this"}, touch, "Send one HTTPS request to each in-scope host to read its title and technologies"));
    stopButton.onclick = () => { if (reconRun) reconRun.stopped = true; };
    return h("div", {class: "hunt-recon"},
      h("p", {class: "muted"}, "Finds names in certificate-transparency logs, keeps the ones inside ", h("b", null, p.name), "'s scope, resolves them, and (if the program allows automation) checks which answer on the web. Out-of-scope names are listed but never contacted."),
      form, status, stats,
      h("div", {class: "table-wrap hunt-table"}, h("table", null, h("thead", null, h("tr", null, ["Host", "Scope", "Address", "Network", "Web", "Technologies", ""].map(t => h("th", null, t)))), table)),
      extra);
  }

  // ------------------------------------------------------------ boxes
  const PHASES = [["recon", "Recon"], ["foothold", "Foothold"], ["user", "User"], ["root", "Root"]];
  function progress(b) { return (b.phase ? PHASES.findIndex(([id]) => id === b.phase) + 1 : 0) / PHASES.length; }
  function renderBoxes() {
    const b = db.boxes.find(x => x.id === openBox);
    return b ? boxDetail(b) : boxGrid();
  }
  function boxGrid() {
    const name = h("input", {placeholder: "Box name", spellcheck: "false", required: true});
    const ip = h("input", {placeholder: "10.10.11.x", spellcheck: "false"});
    const os = h("select", null, ["Linux", "Windows", "Other"].map(x => h("option", null, x)));
    const diff = h("select", null, ["Easy", "Medium", "Hard", "Insane"].map(x => h("option", null, x)));
    const platform = h("select", null, ["Hack The Box", "TryHackMe", "Proving Grounds", "VulnHub", "Other lab"].map(x => h("option", null, x)));
    const form = h("form", {class: "sec-form hunt-newbox", onsubmit: event => {
      event.preventDefault();
      const box = {id: uid(), name: name.value.trim(), ip: ip.value.trim(), hostname: name.value.trim().toLowerCase().replace(/\s+/g, "") + (platform.value === "Hack The Box" ? ".htb" : ""),
                   os: os.value, difficulty: diff.value, platform: platform.value, phase: null, services: [], notes: "", creds: [], created: Date.now(), owned: {}};
      if (!box.name) return;
      db.boxes.unshift(box); store(); openBox = box.id; render();
    }}, name, ip, os, diff, platform, h("button", {class: "primary"}, "+ Add box"));
    return h("div", null,
      h("p", {class: "muted"}, "Track lab machines you are working on: their services (import your nmap output), known CVEs for the versions you found, credentials and notes, and your progress to root. Lab IPs are always allowed by the scope guard."),
      form,
      db.boxes.length ? h("div", {class: "hunt-boxes"}, db.boxes.map(boxCard)) : h("p", {class: "muted"}, "No boxes yet."));
  }
  function boxCard(b) {
    const pct = Math.round(progress(b) * 100);
    return h("button", {type: "button", class: "hunt-box" + (b.owned.root ? " pwned" : ""), "data-os": b.os, onclick: () => { openBox = b.id; render(); }},
      h("div", {class: "hunt-box-top"}, h("b", null, b.name), h("span", {class: "hunt-pill diff-" + b.difficulty.toLowerCase()}, b.difficulty)),
      h("small", {class: "mono"}, (b.ip || "no IP yet") + " · " + b.os + " · " + b.platform),
      h("div", {class: "hunt-meter"}, h("i", {style: `width:${pct}%`})),
      h("div", {class: "hunt-box-foot"}, h("span", {class: "hunt-flag" + (b.owned.user ? " got" : "")}, "user"), h("span", {class: "hunt-flag" + (b.owned.root ? " got" : "")}, "root"),
        h("small", null, `${b.services.length} services`)));
  }
  function boxDetail(b) {
    const touchBox = () => { b.updated = Date.now(); store(); };
    const field = (label, input) => h("label", {class: "hunt-field"}, h("span", null, label), input);
    const set = key => event => { b[key] = event.target.value.trim(); touchBox(); };
    // progress
    const steps = h("div", {class: "hunt-phases"});
    const paintPhases = () => put(steps, PHASES.map(([id, label], i) => h("button", {type: "button", class: "hunt-phase" + (progress(b) * PHASES.length > i ? " done" : ""),
      onclick: () => { b.phase = b.phase === id ? (PHASES[i - 1]?.[0] || null) : id; touchBox(); paintPhases(); }}, h("i", null, i + 1), label)));
    paintPhases();
    const flag = which => h("button", {type: "button", class: "hunt-flagbtn" + (b.owned[which] ? " got" : ""), onclick: event => {
      b.owned[which] = b.owned[which] ? null : Date.now();
      if (b.owned[which]) {
        b.phase = which;
        burst(event.currentTarget, which === "root" ? "#a3e635" : "#38ff95");
        const took = Math.round((b.owned[which] - b.created) / 60000);
        motion.notify({title: `${which === "root" ? "Root" : "User"} owned on ${b.name}!`, body: `${took >= 60 ? Math.floor(took / 60) + " h " : ""}${took % 60} min since you added the box`, tone: "ok", accent: "#a3e635"});
      }
      touchBox(); render();
    }}, h("b", null, which === "root" ? "Root flag" : "User flag"), h("small", null, b.owned[which] ? "owned " + fmtDate(b.owned[which]) : "not yet"));

    // services
    const svcBody = h("tbody");
    const paintServices = () => put(svcBody, b.services.length ? b.services.map(s => {
      const cves = h("td", {class: "hunt-cves"}, s.cves ? cveChips(s.cves) : null);
      return h("tr", null,
        h("td", {class: "mono"}, `${s.port}/${s.proto}`), h("td", null, h("span", {class: "hunt-pill " + (s.state === "open" ? "in" : "unlisted")}, s.state)),
        h("td", null, s.name + (s.tls ? " (TLS)" : "")), h("td", null, [s.product, s.version].filter(Boolean).join(" ") || h("span", {class: "muted"}, "unknown version")),
        cves,
        h("td", {class: "hunt-actions"}, cveQuery(s) ? h("button", {type: "button", class: "mini", onclick: async event => {
          const button = event.currentTarget; button.disabled = true; button.textContent = "Searching…";
          try {
            const data = await call("cve", {query: cveQuery(s)});
            s.cves = data.items.slice().sort((x, y) => (y.exploited - x.exploited) || ((y.score || 0) - (x.score || 0))).slice(0, 6)
              .map(c => ({id: c.id, score: c.score, severity: c.severity, exploited: c.exploited, summary: c.description.slice(0, 220)}));
            s.cveQuery = data.query; s.cveTotal = data.total; touchBox();
            put(cves, cveChips(s.cves, data.total));
            button.textContent = "Search again";
          } catch (error) { button.textContent = "Retry"; put(cves, h("span", {class: "sec-error"}, error.message)); }
          finally { button.disabled = false; }
        }}, s.cves ? "Search again" : "Known CVEs") : null));
    }) : h("tr", {class: "empty-row"}, h("td", {colspan: 6}, "Import an nmap scan to list services.")));
    paintServices();
    const scanText = h("textarea", {rows: 5, spellcheck: "false", placeholder: "Paste nmap output here (normal, grepable or XML), or choose a file"});
    const scanFile = h("input", {type: "file", accept: ".xml,.nmap,.gnmap,.txt"});
    scanFile.onchange = async () => { scanText.value = await scanFile.files[0].text(); importScan(); };
    const importScan = () => {
      try {
        const scan = parseNmap(scanText.value);
        if (scan.ip && !b.ip) b.ip = scan.ip;
        if (scan.hostname && scan.hostname !== scan.ip) b.hostname = scan.hostname;
        if (scan.os && !b.osDetail) b.osDetail = scan.os;
        for (const s of scan.services) {
          const old = b.services.find(x => x.port === s.port && x.proto === s.proto);
          if (old) Object.assign(old, {...s, cves: old.product === s.product && old.version === s.version ? old.cves : null}); else b.services.push(s);
        }
        b.services.sort((x, y) => x.port - y.port);
        if (!b.phase) b.phase = "recon";
        touchBox(); scanText.value = "";
        motion.notify({title: `Imported ${scan.services.length} services`, body: b.name + (scan.os ? " · " + scan.os : ""), tone: "ok", accent: "#a3e635"});
        render();
      } catch (error) { motion.notify({title: "Couldn't read that scan", body: error.message, tone: "bad"}); }
    };

    // credentials
    const credBody = h("tbody");
    const paintCreds = () => put(credBody, b.creds.map((c, i) => h("tr", null,
      h("td", null, c.where), h("td", {class: "mono"}, c.user), h("td", {class: "mono"}, h("span", {class: "hunt-secret", tabindex: 0, title: "Click to copy"}, "••••••••", ) ),
      h("td", {class: "hunt-actions"}, h("button", {type: "button", class: "mini", onclick: () => copy(c.secret, "Secret copied")}, "Copy"),
        h("button", {type: "button", class: "mini danger", onclick: () => { b.creds.splice(i, 1); touchBox(); paintCreds(); }}, "Remove")))));
    paintCreds();
    const cWhere = h("input", {placeholder: "Where (service, file…)"}), cUser = h("input", {placeholder: "User"}), cSecret = h("input", {placeholder: "Password or hash", type: "password"});
    const credForm = h("form", {class: "row", onsubmit: event => {
      event.preventDefault();
      if (!cUser.value && !cSecret.value) return;
      b.creds.push({where: cWhere.value, user: cUser.value, secret: cSecret.value}); cWhere.value = cUser.value = cSecret.value = "";
      touchBox(); paintCreds();
    }}, cWhere, cUser, cSecret, h("button", {class: "mini"}, "Add"));

    const notes = h("textarea", {rows: 12, class: "hunt-notes", spellcheck: "false", placeholder: "Notes: what you tried, what worked, paths, hostnames…", value: b.notes,
      oninput: event => { b.notes = event.target.value; touchBox(); }});

    return h("div", {class: "hunt-detail"},
      h("div", {class: "row"}, h("button", {type: "button", class: "mini", onclick: () => { openBox = null; render(); }}, "← All boxes"), h("span", {class: "spacer"}),
        h("button", {type: "button", class: "mini", onclick: () => save(`${b.name}-writeup.md`, "text/markdown", writeup(b))}, "Export write-up (Markdown)"),
        h("button", {type: "button", class: "mini danger", onclick: () => { if (confirm(`Delete ${b.name}?`)) { db.boxes = db.boxes.filter(x => x.id !== b.id); openBox = null; store(); render(); } }}, "Delete box")),
      h("article", {class: "spanel hunt-boxhead" + (b.owned.root ? " pwned" : "")},
        h("div", {class: "hunt-boxtitle"}, h("h2", null, b.name), h("span", {class: "hunt-pill diff-" + b.difficulty.toLowerCase()}, b.difficulty), h("span", {class: "mchip"}, b.os), h("span", {class: "mchip"}, b.platform)),
        h("div", {class: "hunt-grid3"},
          field("IP address", h("input", {value: b.ip, spellcheck: "false", onchange: set("ip")})),
          field("Hostname", h("input", {value: b.hostname || "", spellcheck: "false", onchange: set("hostname")})),
          field("OS detail", h("input", {value: b.osDetail || "", onchange: set("osDetail")}))),
        h("div", {class: "row"},
          b.ip ? h("button", {type: "button", class: "mini", onclick: () => copy(b.ip, "IP copied")}, "Copy IP") : null,
          b.ip && b.hostname ? h("button", {type: "button", class: "mini", onclick: () => copy(`${b.ip}\t${b.hostname}`, "/etc/hosts line copied")}, "Copy /etc/hosts line") : null,
          b.ip ? h("button", {type: "button", class: "mini", onclick: () => security.open("ports", {target: b.ip})}, "Port check") : null),
        steps, h("div", {class: "hunt-flags"}, flag("user"), flag("root"))),
      h("article", {class: "spanel"}, h("h3", null, "Services ", h("small", null, b.services.length ? `${b.services.filter(s => s.state === "open").length} open` : "")),
        h("div", {class: "table-wrap"}, h("table", null, h("thead", null, h("tr", null, ["Port", "State", "Service", "Version", "Known CVEs", ""].map(t => h("th", null, t)))), svcBody)),
        h("p", {class: "muted small"}, "Known CVEs come from the NVD for the product and version nmap reported, newest and actively exploited first. Version strings are often approximate, so check each advisory's affected versions."),
        h("div", {class: "hunt-import"}, scanText, h("div", {class: "row"}, h("button", {type: "button", class: "mini", onclick: importScan}, "Import scan"), h("label", {class: "mini hunt-import"}, "Choose file", scanFile)))),
      h("div", {class: "hunt-grid2"},
        h("article", {class: "spanel"}, h("h3", null, "Notes"), notes),
        h("article", {class: "spanel"}, h("h3", null, "Credentials ", h("small", null, "stored only in this browser")),
          h("div", {class: "table-wrap"}, h("table", null, h("thead", null, h("tr", null, ["Where", "User", "Secret", ""].map(t => h("th", null, t)))), credBody)), credForm)));
  }
  function cveChips(list, total) {
    if (!list.length) return h("span", {class: "muted small"}, "none found");
    return [list.map(c => h("a", {class: "hunt-cve sev-" + (c.severity || "none") + (c.exploited ? " kev" : ""), href: "https://nvd.nist.gov/vuln/detail/" + c.id, target: "_blank", rel: "noopener noreferrer",
      title: (c.exploited ? "Actively exploited (CISA KEV). " : "") + c.summary}, c.id, c.score ? h("b", null, c.score) : null)),
      total > list.length ? h("small", {class: "muted"}, ` +${total - list.length} more`) : null];
  }
  function burst(node, color) {
    if (motion.still) return;
    const r = node.getBoundingClientRect();
    for (let i = 0; i < 28; i++) {
      const dot = h("i", {class: "hunt-spark"});
      dot.style.setProperty("--c", i % 3 ? color : "#ffffff");
      document.body.append(dot);
      const a = Math.random() * Math.PI * 2, d = 60 + Math.random() * 110;
      const x = r.left + r.width / 2, y = r.top + r.height / 2;
      dot.animate([{transform: `translate(${x}px, ${y}px) scale(1)`, opacity: 1},
                   {transform: `translate(${x + Math.cos(a) * d}px, ${y + Math.sin(a) * d - 30}px) scale(.2)`, opacity: 0}],
                  {duration: 700 + Math.random() * 500, easing: "cubic-bezier(.2,.8,.3,1)"}).finished.then(() => dot.remove());
    }
  }
  function writeup(b) {
    const lines = [`# ${b.name}`, "", `- Platform: ${b.platform}`, `- Difficulty: ${b.difficulty}`, `- OS: ${b.os}${b.osDetail ? " (" + b.osDetail + ")" : ""}`, `- IP: ${b.ip || "—"}`,
      b.owned.user ? `- User owned: ${new Date(b.owned.user).toISOString().slice(0, 16).replace("T", " ")}` : null,
      b.owned.root ? `- Root owned: ${new Date(b.owned.root).toISOString().slice(0, 16).replace("T", " ")}` : null, "",
      "## Services", "", "| Port | Service | Version |", "| --- | --- | --- |",
      ...b.services.filter(s => s.state === "open").map(s => `| ${s.port}/${s.proto} | ${s.name} | ${[s.product, s.version].filter(Boolean).join(" ")} |`), ""];
    const cves = b.services.flatMap(s => (s.cves || []).map(c => `- ${c.id} (${s.port}/${s.proto}, CVSS ${c.score ?? "?"}${c.exploited ? ", known exploited" : ""})`));
    if (cves.length) lines.push("## Candidate CVEs", "", ...cves, "");
    lines.push("## Notes", "", b.notes || "_No notes._", "");
    return lines.filter(l => l !== null).join("\n");
  }

  // ------------------------------------------------------------ findings
  const STATUSES = ["Draft", "Reported", "Triaged", "Resolved", "Duplicate", "Informative", "Not applicable"];
  const CWES = ["CWE-79 Cross-site scripting", "CWE-89 SQL injection", "CWE-639 Authorization bypass through user-controlled key (IDOR)", "CWE-918 Server-side request forgery",
    "CWE-352 Cross-site request forgery", "CWE-287 Improper authentication", "CWE-284 Improper access control", "CWE-200 Exposure of sensitive information", "CWE-601 Open redirect",
    "CWE-22 Path traversal", "CWE-78 OS command injection", "CWE-94 Code injection", "CWE-611 XML external entities", "CWE-1021 Clickjacking", "CWE-434 Unrestricted file upload",
    "CWE-307 Missing brute-force protection", "CWE-640 Weak password recovery", "CWE-523 Unprotected transport of credentials", "CWE-16 Configuration", "CWE-1104 Unmaintained third-party components"];
  function newFinding(prefill = {}) {
    const f = {id: uid(), title: "", program: prefill.program || db.active || null, box: prefill.box || null, asset: prefill.asset || "", weakness: "", vector: {...DEFAULT_VECTOR},
               summary: "", steps: "", impact: "", fix: "", refs: "", status: "Draft", bounty: "", created: Date.now()};
    db.findings.unshift(f); store();
    editingFinding = f.id; show("findings");
  }
  function renderFindings() {
    const f = db.findings.find(x => x.id === editingFinding);
    const list = h("div", {class: "hunt-list"});
    repaintList = () => put(list,
      h("button", {type: "button", class: "primary", onclick: () => newFinding()}, "+ New finding"),
      db.findings.map(x => {
        const score = cvssScore(x.vector);
        return h("button", {type: "button", class: "hunt-item" + (x.id === editingFinding ? " sel" : ""), onclick: () => { editingFinding = x.id; render(); }},
          h("b", null, h("span", {class: "hunt-score sev-" + severityOf(score)}, score.toFixed(1)), x.title || "Untitled finding"),
          h("small", null, [x.status, program(x.program)?.name || db.boxes.find(b => b.id === x.box)?.name, x.asset].filter(Boolean).join(" · ")));
      }));
    repaintList();
    return h("div", {class: "hunt-split"}, list, f ? findingEditor(f) : h("article", {class: "spanel hunt-empty"}, h("h3", null, "Findings"),
      h("p", null, "Write up each issue as you find it: a CVSS 3.1 score, steps to reproduce, impact and fix. Export it as a Markdown report ready to paste into HackerOne, Bugcrowd or Intigriti.")));
  }
  function findingEditor(f) {
    const update = () => { store(); paintScore(); repaintList(); };
    const field = (label, input, cls = "") => h("label", {class: "hunt-field " + cls}, h("span", null, label), input);
    const text = (key, rows, placeholder) => h("textarea", {rows, placeholder, value: f[key], oninput: event => { f[key] = event.target.value; store(); repaintList(); }});
    const scoreBox = h("div", {class: "hunt-cvss-score"});
    const paintScore = () => {
      const s = cvssScore(f.vector), sev = severityOf(s);
      put(scoreBox, h("b", {class: "sev-" + sev}, s.toFixed(1)), h("span", {class: "sev-" + sev}, sev), h("code", null, vectorString(f.vector)));
    };
    const metrics = h("div", {class: "hunt-cvss"}, Object.entries(CVSS).map(([key, [label, options]]) => h("div", {class: "hunt-metric"}, h("span", null, label),
      h("div", {class: "segmented"}, Object.entries(options).map(([value, [name]]) => {
        const b = h("button", {type: "button", "aria-pressed": String(f.vector[key] === value), onclick: () => {
          f.vector[key] = value; for (const x of b.parentNode.children) x.setAttribute("aria-pressed", String(x === b)); update();
        }}, name);
        return b;
      })))));
    paintScore();
    const owner = h("select", {onchange: event => { const [kind, id] = event.target.value.split(":"); f.program = kind === "p" ? id : null; f.box = kind === "b" ? id : null; store(); repaintList(); checkAsset(); }},
      h("option", {value: ""}, "—"),
      db.programs.length ? h("optgroup", {label: "Programs"}, db.programs.map(p => h("option", {value: "p:" + p.id, selected: f.program === p.id}, p.name))) : null,
      db.boxes.length ? h("optgroup", {label: "Boxes"}, db.boxes.map(b => h("option", {value: "b:" + b.id, selected: f.box === b.id}, b.name))) : null);
    const cweList = h("datalist", {id: "huntCwes"}, CWES.map(c => h("option", {value: c})));
    const assetInput = h("input", {value: f.asset, placeholder: "https://app.example.com/api/orders", spellcheck: "false"});
    const assetNote = h("span", {class: "hunt-verdict"});
    const checkAsset = () => {
      const p = program(f.program);
      if (!p || !f.asset.trim()) { put(assetNote); assetNote.className = "hunt-verdict"; return; }
      const s = scopeOf(p, f.asset);
      assetNote.className = "hunt-verdict " + s.state;
      assetNote.textContent = s.state === "in" ? "✓ in scope" : s.state === "out" ? `✕ out of scope (${s.rule})` : "? not listed in scope";
    };
    assetInput.oninput = () => { f.asset = assetInput.value; store(); checkAsset(); repaintList(); };
    checkAsset();
    return h("article", {class: "spanel hunt-editor"},
      field("Title", h("input", {value: f.title, placeholder: "IDOR on /api/orders lets any user read other users' orders", oninput: event => { f.title = event.target.value; store(); repaintList(); }})),
      h("div", {class: "hunt-grid3"}, field("Program or box", owner), field("Status", h("select", {onchange: event => { f.status = event.target.value; store(); repaintList(); }}, STATUSES.map(s => h("option", {selected: s === f.status}, s)))),
        field("Bounty", h("input", {value: f.bounty, placeholder: "$", oninput: event => { f.bounty = event.target.value; store(); }}))),
      h("div", {class: "hunt-grid2"}, field("Asset", h("div", {class: "row"}, assetInput, assetNote)),
        field("Weakness", h("input", {value: f.weakness, list: "huntCwes", placeholder: "CWE-…", oninput: event => { f.weakness = event.target.value; store(); }}))), cweList,
      h("div", {class: "hunt-cvss-wrap"}, h("h3", null, "CVSS 3.1"), scoreBox, metrics),
      field("Summary", text("summary", 3, "One or two sentences: what is wrong and where.")),
      field("Steps to reproduce", text("steps", 6, "1. Log in as user A\n2. …")),
      field("Impact", text("impact", 3, "What an attacker gains, and who is affected.")),
      field("Suggested fix", text("fix", 3, "")),
      field("Supporting material / references", text("refs", 2, "Screenshots, request IDs, links")),
      h("div", {class: "row"},
        h("button", {type: "button", class: "primary", onclick: () => copy(report(f), "Report copied")}, "Copy report"),
        h("button", {type: "button", class: "mini", onclick: () => save(`${(f.title || "finding").replace(/[^\w-]+/g, "-").slice(0, 60)}.md`, "text/markdown", report(f))}, "Download Markdown"),
        h("span", {class: "spacer"}),
        h("button", {type: "button", class: "mini danger", onclick: () => { if (confirm("Delete this finding?")) { db.findings = db.findings.filter(x => x.id !== f.id); editingFinding = null; store(); render(); } }}, "Delete")));
  }
  function report(f) {
    const s = cvssScore(f.vector);
    const where = program(f.program)?.name || db.boxes.find(b => b.id === f.box)?.name;
    return [`# ${f.title || "Untitled finding"}`, "",
      `**Severity:** ${severityOf(s)} (CVSS ${s.toFixed(1)}, \`${vectorString(f.vector)}\`)`,
      f.weakness ? `**Weakness:** ${f.weakness}` : null, f.asset ? `**Asset:** ${f.asset}` : null, where ? `**Program:** ${where}` : null, "",
      "## Summary", "", f.summary || "_—_", "", "## Steps to reproduce", "", f.steps || "_—_", "", "## Impact", "", f.impact || "_—_", "",
      f.fix ? "## Suggested fix\n\n" + f.fix + "\n" : null, f.refs ? "## Supporting material\n\n" + f.refs + "\n" : null].filter(x => x !== null).join("\n");
  }

  paintHeader();
  return {
    guard, scopeOf: target => activeProgram() ? scopeOf(activeProgram(), target) : null,
    show, newFinding,
    openBoxNamed(name) {
      const b = db.boxes.find(x => x.name.toLowerCase() === String(name).toLowerCase());
      openBox = b ? b.id : null; show("boxes");
    },
    shown() { render(); },
    get programs() { return db.programs; }, get boxes() { return db.boxes; },
  };
})();
