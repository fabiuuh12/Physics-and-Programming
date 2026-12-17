"use strict";
// Security toolkit for the ORBIT console: recon, threat intelligence and a crypto lab.
// Network checks run on the local server (security.py); the crypto lab and packet viewer run entirely in the browser.
const security = (() => {
  const SEV = ["critical", "high", "medium", "low", "info"];
  const TOOLS = [
    ["Recon", [
      ["audit", "AUD", "Site audit", "Headers, TLS, DNS, email, registration"],
      ["lookup", "DIG", "Host lookup", "DNS, reverse DNS, network owner"],
      ["fingerprint", "WEB", "Tech fingerprint", "Servers, frameworks, CMS, analytics"],
      ["ports", "PRT", "Port check", "Common services on a host you own"],
    ]],
    ["OSINT", [
      ["subdomains", "SUB", "Subdomains", "Certificate-transparency logs"],
      ["wayback", "WBK", "Wayback history", "Archived snapshots, URLs, hosts"],
    ]],
    ["Traffic", [
      ["pcap", "PCP", "Packet viewer", "Wireshark-style pcap analysis"],
    ]],
    ["Threat intel", [
      ["kev", "KEV", "Exploited now", "CISA known-exploited catalog"],
      ["cve", "CVE", "CVE search", "NVD vulnerabilities and CVSS"],
      ["ioc", "IOC", "IOC extractor", "Indicators from logs or reports"],
    ]],
    ["Crypto lab", [
      ["password", "PWD", "Password audit", "Strength and breach check"],
      ["generate", "GEN", "Generator", "Passwords and passphrases"],
      ["hash", "HSH", "Hash lab", "MD5 to SHA-512, text or files"],
      ["jwt", "JWT", "JWT decoder", "Claims, expiry, HMAC check"],
      ["encode", "ENC", "Encoder", "Base64, hex, URL, ROT13 and more"],
    ]],
  ];
  const panes = {};
  let current = null;

  // ---------------------------------------------------------------- small DOM kit
  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key === "style") node.style.cssText = value;
      else if (key.startsWith("on")) node[key] = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid === null || kid === undefined || kid === false) continue;
      node.append(kid instanceof Node ? kid : String(kid));
    }
    return node;
  }
  // replaceChildren() would print null as text; drop empty slots first.
  const put = (node, ...kids) => node.replaceChildren(...kids.flat(Infinity).filter(k => k !== null && k !== undefined && k !== false));
  const chip = (text, tone = "") => h("span", {class: "mchip " + tone}, text);
  const sevChip = severity => h("span", {class: "sev sev-" + severity}, severity);
  const scanning = text => h("div", {class: "scanning"}, h("i"), h("span", null, text));
  const failure = message => h("p", {class: "sec-error"}, "⚠ " + message);
  const panel = (title, cls, ...kids) => h("article", {class: "spanel " + (cls || "")}, h("h3", null, title), ...kids);
  function kv(pairs) {
    return h("dl", {class: "kv"}, pairs.filter(([, v]) => v !== undefined && v !== null && v !== "")
      .map(([k, v]) => [h("dt", null, k), h("dd", null, v)]));
  }
  function emptyState(title, text, note) {
    return h("div", {class: "sec-empty"}, h("div", {class: "radar"}, h("i"), h("i"), h("i")), h("h2", null, title),
             h("p", null, text), note ? h("small", null, note) : null);
  }
  function copyButton(get, label = "Copy") {
    const button = h("button", {class: "mini", type: "button"}, label);
    button.onclick = async () => {
      try { await navigator.clipboard.writeText(get()); button.textContent = "Copied ✓"; }
      catch { button.textContent = "Copy failed"; }
      setTimeout(() => { button.textContent = label; }, 1300);
    };
    return button;
  }
  function findingsList(findings, empty) {
    if (!findings?.length) return h("p", {class: "sec-ok"}, "✓ " + empty);
    return h("ul", {class: "findings"}, findings.map((f, i) =>
      h("li", {class: "sev-" + f.severity, style: `animation-delay:${Math.min(i, 20) * 35}ms`}, sevChip(f.severity),
        h("div", null, h("b", null, f.title), f.detail ? h("p", null, f.detail) : null))));
  }
  function gradeOf(score) {
    return score >= 95 ? "A+" : score >= 85 ? "A" : score >= 70 ? "B" : score >= 55 ? "C" : score >= 40 ? "D" : "F";
  }
  function ageText(days) {
    if (days === null || days === undefined) return "";
    if (days < 60) return days + " days old";
    if (days < 730) return Math.round(days / 30.4) + " months old";
    return (days / 365.25).toFixed(1) + " years old";
  }
  function duration(seconds) {
    if (seconds < 1) return "instantly";
    const units = [["century", 3.156e9], ["year", 3.156e7], ["month", 2.63e6], ["day", 86400], ["hour", 3600], ["minute", 60], ["second", 1]];
    for (const [name, size] of units) {
      if (seconds >= size) {
        const n = seconds / size;
        if (name === "century" && n > 1e6) return "longer than the universe has existed";
        const shown = n >= 100 ? Intl.NumberFormat(undefined, {notation: "compact"}).format(n) : Math.round(n);
        return `${shown} ${name === "century" ? (n >= 2 ? "centuries" : "century") : name + (Math.round(n) === 1 ? "" : "s")}`;
      }
    }
    return "instantly";
  }
  const hostOf = value => { try { return new URL(value).hostname; } catch { return value; } };

  async function call(tool, params = {}) {
    // The active bug bounty program's scope guard (Hunt) vets targets before anything is sent.
    const stop = params.target && typeof hunt !== "undefined" ? hunt.guard(params.target, tool) : null;
    if (stop) throw new Error(stop);
    const response = await fetch("/security", {method: "POST", body: JSON.stringify({tool, ...params})});
    let data = null;
    try { data = await response.json(); } catch { /* not JSON */ }
    if (!response.ok || !data || data.error) throw new Error(data?.error || `Request failed (${response.status}).`);
    return data;
  }
  // note(text, toast): log a finished check; with toast, also pop a notification that links back to the tool.
  function note(text, toast) {
    logEvent(text);
    if (typeof mission !== "undefined") mission.event(text);
    if (toast) {
      const id = toast.tool;
      const away = $("view-security").hidden || current !== id;
      motion.notify({title: toast.title, body: toast.body || text, tone: toast.tone || "ok", accent: "#ff4fd8",
                     action: away ? {label: "Show result", run: () => open(id)} : null});
    }
  }

  // ---------------------------------------------------------------- site audit
  const AUDIT_PARTS = [["headers", "Headers", 0.4], ["tls", "TLS", 0.3], ["dns", "DNS & email", 0.2], ["rdap", "Registration", 0.1]];

  function scoreRing() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 140 140");
    svg.classList.add("ring");
    svg.innerHTML = '<circle class="ring-ticks" cx="70" cy="70" r="66"/><circle class="ring-bg" cx="70" cy="70" r="56"/>' +
                    '<circle class="ring-fg" cx="70" cy="70" r="56" transform="rotate(-90 70 70)"/>' +
                    '<path class="ring-sweep" d="M70 70 L70 14 A56 56 0 0 1 118.5 42 Z"/>';
    const fg = svg.querySelector(".ring-fg");
    const length = 2 * Math.PI * 56;
    fg.style.strokeDasharray = `0 ${length}`;
    const label = h("div", {class: "ring-label"}, h("b", null, "··"), h("span", null, "scanning"));
    const node = h("div", {class: "ring-wrap busy"}, svg, label);
    return {node, set(score, done) {
      node.classList.toggle("busy", !done);
      fg.style.strokeDasharray = `${length * score / 100} ${length}`;
      node.dataset.grade = gradeOf(score)[0];
      label.firstChild.textContent = gradeOf(score);
      motion.count(label.lastChild, score, n => Math.round(n) + " / 100", 900);
      if (done && !node.classList.contains("stamped")) node.classList.add("stamped");   // the final grade slams down
    }};
  }
  function subScore(label) {
    const fill = h("i");
    const value = h("b", null, "…");
    const node = h("div", {class: "subscore"}, h("span", null, label), h("div", {class: "sbar"}, fill), value);
    return {node,
      set(score) { fill.style.width = score + "%"; fill.dataset.grade = gradeOf(score)[0]; value.textContent = gradeOf(score); },
      fail() { value.textContent = "n/a"; node.classList.add("failed"); }};
  }

  const RENDER = {
    headers: r => [
      h("div", {class: "meta-row"},
        chip(r.https ? "HTTPS" : "HTTP only", r.https ? "ok" : "bad"), chip("HTTP " + r.status), chip(r.ms + " ms"),
        r.redirects_to_https === true ? chip("HTTP → HTTPS", "ok") : r.redirects_to_https === false ? chip("No HTTPS redirect", "bad") : null,
        chip(r.security_txt ? "security.txt" : "No security.txt", r.security_txt ? "ok" : "")),
      h("table", {class: "checks"}, h("tbody", null, r.checks.map(c =>
        h("tr", {class: "st-" + c.status, title: c.why + "\nSuggested: " + c.fix},
          h("td", {class: "st"}, c.status === "pass" ? "✓" : c.status === "weak" ? "!" : "✕"),
          h("td", null, h("b", null, c.header), h("small", null, c.note || c.why)),
          h("td", {class: "val"}, c.value || h("span", {class: "muted"}, "not set")))))),
      r.disclosure.length ? h("p", {class: "small"}, h("span", {class: "muted"}, "Disclosed  "),
        r.disclosure.map(d => h("code", null, `${d.header}: ${d.value}`))) : null,
      r.cookies.length ? h("div", {class: "cookies"}, h("span", {class: "muted small"}, `Cookies (${r.cookies.length})`),
        r.cookies.slice(0, 12).map(c => h("div", {class: "cookie"}, h("code", null, c.name),
          chip("Secure", c.secure ? "ok" : "bad"), chip("HttpOnly", c.httponly ? "ok" : "warn"),
          chip("SameSite " + (c.samesite || "—"), c.samesite ? "ok" : "warn")))) : null,
      r.chain.length ? h("p", {class: "small chain"}, h("span", {class: "muted"}, "Redirects  "),
        r.chain.map(step => h("code", null, `${step.status} → ${step.url}`))) : null,
      h("details", null, h("summary", null, `Raw response headers (${r.raw.length})`),
        h("pre", null, r.raw.map(x => `${x.name}: ${x.value}`).join("\n"))),
    ],
    tls: r => {
      const start = Date.parse(r.not_before), end = Date.parse(r.not_after);
      const pct = start && end ? Math.max(0, Math.min(100, (Date.now() - start) / (end - start) * 100)) : 0;
      const tone = r.days_left < 0 ? " expired" : r.days_left < 30 ? " soon" : "";
      return [
        h("div", {class: "meta-row"}, chip(r.verified ? "Trusted chain" : "Untrusted", r.verified ? "ok" : "bad"),
          r.version ? chip(r.version, r.version === "TLSv1.3" ? "ok" : r.version === "TLSv1.2" ? "" : "bad") : null,
          r.cipher ? chip(r.cipher + (r.bits ? ` · ${r.bits} bit` : "")) : null),
        kv([["Subject", r.subject], ["Organisation", r.organization],
            ["Issuer", [r.issuer, r.issuer_org].filter(Boolean).join(" · ")], ["Lifetime", r.lifetime_days ? r.lifetime_days + " days" : null],
            ["Serial", r.serial]]),
        start && end ? h("div", {class: "validity" + tone},
          h("div", {class: "vlabels"}, h("span", null, r.not_before.slice(0, 10)),
            h("b", null, r.days_left < 0 ? `expired ${-r.days_left} days ago` : `${r.days_left} days left`),
            h("span", null, r.not_after.slice(0, 10))),
          h("div", {class: "vbar"}, h("i", {style: `width:${pct}%`}), h("em", {style: `left:${pct}%`}))) : null,
        h("div", {class: "sans"}, h("span", {class: "muted small"}, `${r.name_count} name${r.name_count === 1 ? "" : "s"} on the certificate`),
          r.names.slice(0, 24).map(n => h("code", null, n)),
          r.name_count > 24 ? h("span", {class: "muted small"}, ` +${r.name_count - 24} more`) : null),
      ];
    },
    dns: r => {
      const spf = r.spf, dmarc = r.dmarc;
      const strictSpf = spf.policy?.startsWith("fail") || spf.policy === "softfail";
      const goodDmarc = dmarc.policy === "reject" || dmarc.policy === "quarantine";
      return [
        h("div", {class: "meta-row"}, chip("DNSSEC " + (r.dnssec ? "on" : "off"), r.dnssec ? "ok" : "warn"),
          chip(r.records.CAA ? "CAA set" : "No CAA", r.records.CAA ? "ok" : "warn"),
          chip("SPF " + (spf.policy || "missing"), spf.record ? (strictSpf ? "ok" : "warn") : "bad"),
          chip("DMARC " + (dmarc.policy ? "p=" + dmarc.policy : "missing"), goodDmarc ? "ok" : dmarc.policy ? "warn" : "bad")),
        h("table", {class: "records"}, h("tbody", null, ["A", "AAAA", "CNAME", "MX", "NS", "CAA", "TXT", "SOA"]
          .filter(type => r.records[type]).flatMap(type => r.records[type].slice(0, 8).map((value, i) =>
            h("tr", null, h("td", {class: "rtype"}, i ? "" : type), h("td", null, value)))))),
        dmarc.record ? h("p", {class: "small"}, h("span", {class: "muted"}, "DMARC  "), h("code", null, dmarc.record)) : null,
        h("p", {class: "muted small"}, "Resolver: " + r.resolver),
      ];
    },
    rdap: r => [
      kv([["Domain", r.domain], ["Registrar", r.registrar],
          ["Created", r.created ? `${r.created} · ${ageText(r.age_days)}` : null],
          ["Expires", r.expires ? `${r.expires} · in ${r.expires_in} days` : null], ["Updated", r.updated],
          ["Abuse contact", r.abuse], ["DNSSEC", r.dnssec === true ? "signed" : r.dnssec === false ? "unsigned" : null]]),
      r.status.length ? h("div", {class: "meta-row"}, r.status.slice(0, 8).map(s => chip(s, /prohibited/.test(s) ? "ok" : ""))) : null,
      r.nameservers.length ? h("div", {class: "sans"}, h("span", {class: "muted small"}, "Name servers"), r.nameservers.map(n => h("code", null, n))) : null,
    ],
  };

  function markdownReport(report) {
    const lines = [`# Security audit: ${report.target}`, "", `Run ${report.at}. Score ${report.score ?? "n/a"} / 100 (${report.score === null ? "n/a" : gradeOf(report.score)}).`, ""];
    for (const [key, label] of AUDIT_PARTS) {
      const part = report.parts[key];
      lines.push(`- **${label}:** ${part?.error ? "unavailable (" + part.error + ")" : part ? gradeOf(part.score) + " (" + part.score + ")" : "not run"}`);
    }
    lines.push("", "## Findings", "");
    for (const f of report.findings || []) lines.push(`- **${f.severity.toUpperCase()}** ${f.title}${f.detail ? ": " + f.detail : ""}`);
    if (!report.findings?.length) lines.push("No issues found.");
    return lines.join("\n");
  }

  function buildAudit() {
    const input = h("input", {placeholder: "example.com or https://example.com", spellcheck: "false", "aria-label": "Domain to audit"});
    const go = h("button", {class: "primary"}, "Run audit");
    const out = h("div", {class: "audit-grid"});
    out.append(emptyState("Audit a website's defences",
      "Enter a domain. Orbit grades its security headers, TLS certificate, DNS and email records and registration, then lists what to fix.",
      "Passive: it sends only what a normal browser visit sends. DNS queries go to Cloudflare DNS over HTTPS and registration data comes from the registry's RDAP server."));
    let run = 0;
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      const id = ++run;
      go.disabled = true;
      const report = {target, at: new Date().toISOString(), parts: {}, score: null, findings: []};
      const ring = scoreRing();
      const subs = Object.fromEntries(AUDIT_PARTS.map(([key, label]) => [key, subScore(label)]));
      const exportRow = h("div", {class: "row"},
        h("button", {class: "mini", type: "button", onclick: () => download(`orbit-audit-${target}.json`, "application/json", JSON.stringify(report, null, 2))}, "Export JSON"),
        h("button", {class: "mini", type: "button", onclick: () => download(`orbit-audit-${target}.md`, "text/markdown", markdownReport(report))}, "Export report"));
      const scorePanel = panel("Security score", "audit-score", h("div", {class: "score-body"}, ring.node,
        h("div", {class: "subscores"}, AUDIT_PARTS.map(([key]) => subs[key].node))),
        h("p", {class: "target-line"}, h("span", {class: "muted"}, "TARGET  "), target), exportRow);
      const findingsPanel = panel("Findings", "audit-findings", scanning("Collecting findings…"));
      const bodies = {headers: panel("HTTP security headers", "audit-headers", scanning("Requesting response headers…")),
                      tls: panel("TLS certificate", "audit-tls", scanning("Performing TLS handshake…")),
                      dns: panel("DNS & email security", "audit-dns", scanning("Querying DNS records…")),
                      rdap: panel("Registration", "audit-rdap", scanning("Querying registry RDAP…"))};
      put(out, scorePanel, findingsPanel, bodies.headers, bodies.tls, bodies.dns, bodies.rdap);
      const update = () => {
        let total = 0, weight = 0;
        const all = [];
        for (const [key, , w] of AUDIT_PARTS) {
          const part = report.parts[key];
          if (part && !part.error) { total += part.score * w; weight += w; all.push(...part.findings); }
        }
        const done = AUDIT_PARTS.every(([key]) => report.parts[key]);
        report.score = weight ? Math.round(total / weight) : null;
        if (weight) ring.set(report.score, done);
        all.sort((a, b) => SEV.indexOf(a.severity) - SEV.indexOf(b.severity));
        report.findings = all;
        const counts = SEV.map(s => [s, all.filter(f => f.severity === s).length]).filter(([, n]) => n);
        put(findingsPanel, h("h3", null, "Findings ", h("small", null, all.length + (done ? "" : " so far"))),
          counts.length ? h("div", {class: "meta-row"}, counts.map(([s, n]) => h("span", {class: "sev sev-" + s}, `${n} ${s}`))) : null,
          done || all.length ? findingsList(all, "No issues found.") : scanning("Collecting findings…"));
      };
      await Promise.all(AUDIT_PARTS.map(async ([key]) => {
        const title = bodies[key].firstChild;
        try {
          const result = await call(key, {target});
          if (id !== run) return;
          report.parts[key] = result;
          subs[key].set(result.score);
          put(bodies[key], title, ...RENDER[key](result));
        } catch (error) {
          if (id !== run) return;
          report.parts[key] = {error: error.message};
          subs[key].fail();
          put(bodies[key], title, failure(error.message));
        }
        update();
      }));
      if (id === run) {
        go.disabled = false;
        if (report.score === null) ring.node.classList.remove("busy");
        note(`Security audit of ${target}: ${report.score === null ? "no score" : gradeOf(report.score) + " (" + report.score + ")"}, ${report.findings.length} findings`,
             {tool: "audit", title: `Audit of ${target}: ${report.score === null ? "no score" : "grade " + gradeOf(report.score)}`,
              body: `${report.findings.length} findings`, tone: report.score === null ? "warn" : report.score >= 80 ? "ok" : report.score >= 60 ? "warn" : "bad"});
      }
    }}, input, go);
    const node = h("div", {class: "sec-pane"}, head("Site audit", "Grades a website's public security posture: response headers, TLS, DNS and email authentication, and domain registration."), form, out);
    return {node, show(params) {
      if (params?.target) input.value = params.target;
      else if (!input.value) {
        const seed = hostOf(rootUrl || $("url").value || "");
        if (seed && !/^(127\.|localhost)/.test(seed)) input.value = seed;
      }
      if (params?.run && input.value) form.requestSubmit();
      else input.focus();
    }};
  }

  function head(title, text) {
    return h("header", {class: "sec-head"}, h("h1", {"data-text": title}, title), h("p", null, text));
  }

  // ---------------------------------------------------------------- subdomains
  function buildSubdomains() {
    const input = h("input", {placeholder: "example.com", spellcheck: "false", "aria-label": "Domain"});
    const go = h("button", {class: "primary"}, "Search logs");
    const out = h("div", {class: "sec-results"});
    out.append(emptyState("Map a domain's attack surface",
      "Every public TLS certificate is written to certificate-transparency logs. Searching them lists subdomains the owner has issued certificates for, including forgotten staging and admin hosts.",
      "Source: crt.sh (Cert Spotter as a fallback). Large domains can take up to a minute."));
    let data = null;
    const geo = new Map();
    const filterBox = h("input", {type: "search", placeholder: "Filter names", spellcheck: "false"});
    const resolve = h("button", {class: "mini", type: "button"}, "Resolve top 40");
    const tableHost = h("div");
    const visible = () => data.names.filter(n => !filterBox.value.trim() || n.name.includes(filterBox.value.trim().toLowerCase()));
    const renderTable = () => {
      const rows = visible();
      const today = new Date().toISOString().slice(0, 10);
      resolve.textContent = geo.size ? "Resolve next 40" : "Resolve top 40";
      put(tableHost, rows.length ? h("table", {class: "subs"},
        h("thead", null, h("tr", null, ["Name", "Certs", "First seen", "Cert valid to", "IP", "Location / network"].map(t => h("th", null, t)))),
        h("tbody", null, rows.slice(0, 600).map((n, i) => {
          const g = geo.get(n.name);
          return h("tr", {style: `animation-delay:${Math.min(i, 30) * 18}ms`},
            h("td", {class: "name"}, n.wildcard ? h("span", {class: "wild", title: "Covered by a wildcard certificate"}, "*.") : null, n.name),
            h("td", {class: "num"}, n.certs), h("td", null, n.first || "—"),
            h("td", {class: (n.last || "") >= today ? "up" : "muted"}, n.last || "—"),
            h("td", {class: "mono"}, g ? (g.ip || g.error || "—") : ""),
            h("td", {class: "muted"}, g?.country ? `${g.city ? g.city + ", " : ""}${g.country_code} · ${g.org || ""}` : g?.ip ? g.error || "" : ""));
        }))) : h("p", {class: "muted"}, data.total ? "No names match the filter." : "No certificates were found for this domain."),
        rows.length > 600 ? h("p", {class: "muted small"}, `Showing 600 of ${rows.length}. Filter to narrow the list.`) : null);
    };
    filterBox.oninput = renderTable;
    resolve.onclick = async () => {
      const hosts = visible().map(r => r.name).filter(n => !geo.has(n)).slice(0, 40);
      if (!hosts.length) return;
      resolve.disabled = true; resolve.textContent = "Resolving…";
      try {
        const response = await fetch("/geo", {method: "POST", body: JSON.stringify({hosts})});
        if (!response.ok) throw new Error("Resolve failed (" + response.status + ")");
        for (const record of await response.json()) geo.set(record.host, record);
      } catch (error) { note(error.message); }
      resolve.disabled = false;
      renderTable();
    };
    const render = () => {
      filterBox.value = "";
      put(out, 
        h("div", {class: "stat-row"}, stat(data.total, "names"), stat(data.active, "with valid certs"), stat(data.certificates, "certificates"), stat(data.source, "source")),
        data.findings.length ? findingsList(data.findings) : null,
        h("div", {class: "row"}, filterBox, resolve, h("span", {class: "spacer"}),
          copyButton(() => visible().map(r => r.name).join("\n"), "Copy names"),
          h("button", {class: "mini", type: "button", onclick: () => download(`orbit-subdomains-${data.host}.txt`, "text/plain", data.names.map(r => r.name).join("\n"))}, "Export")),
        tableHost);
      renderTable();
    };
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      go.disabled = true; geo.clear(); data = null;
      put(out, scanning(`Searching certificate-transparency logs for *.${target}…`));
      try {
        data = await call("subdomains", {target});
        render();
        note(`Found ${data.total} subdomains of ${data.host} in certificate logs`, {tool: "subdomains", title: `${data.total} subdomains of ${data.host}`, body: "From certificate-transparency logs"});
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go);
    return {node: h("div", {class: "sec-pane"}, head("Subdomains", "Passive subdomain discovery from certificate-transparency logs, with optional DNS resolution and server location."), form, out),
            show(params) { if (params?.target) input.value = params.target; if (params?.run) form.requestSubmit(); else input.focus(); }};
  }
  const stat = (value, label) => h("div", {class: "stat"}, h("b", null, typeof value === "number" ? value.toLocaleString() : value), h("span", null, label));

  // ---------------------------------------------------------------- port check
  const PORTS = {21: "FTP", 22: "SSH", 23: "Telnet", 25: "SMTP", 53: "DNS", 80: "HTTP", 110: "POP3", 143: "IMAP", 443: "HTTPS",
                 445: "SMB", 465: "SMTPS", 587: "Submission", 993: "IMAPS", 995: "POP3S", 1433: "MS SQL", 3306: "MySQL",
                 3389: "RDP", 5432: "PostgreSQL", 5900: "VNC", 6379: "Redis", 8080: "HTTP alt", 8443: "HTTPS alt",
                 9200: "Elasticsearch", 27017: "MongoDB"};
  // Sonar for the port check: pings ripple out from the host while it is probed, then each port lights up
  // where it sits on the ring (open green with a beam, filtered amber, closed dim).
  function sonar(target) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "-30 -30 480 480");
    svg.classList.add("sonar", "probing");
    const entries = Object.entries(PORTS);
    const at = (i, r) => { const a = -Math.PI / 2 + i / entries.length * Math.PI * 2; return [210 + Math.cos(a) * r, 210 + Math.sin(a) * r]; };
    const host = target.length > 20 ? target.slice(0, 19) + "…" : target;
    svg.innerHTML =
      '<circle class="sn-ring" cx="210" cy="210" r="70"/><circle class="sn-ring" cx="210" cy="210" r="125"/><circle class="sn-ring rim" cx="210" cy="210" r="170"/>' +
      '<circle class="sn-ping" cx="210" cy="210" r="170"/><circle class="sn-ping p2" cx="210" cy="210" r="170"/><circle class="sn-ping p3" cx="210" cy="210" r="170"/>' +
      '<g class="sn-beams"></g>' +
      entries.map(([port, name], i) => { const [x, y] = at(i, 170), [tx, ty] = at(i, 202);
        return `<g class="sn-port" data-port="${port}" style="--i:${i}"><title>${port} ${name}</title><circle cx="${x}" cy="${y}" r="8"/>` +
               `<text x="${tx}" y="${ty}" text-anchor="middle" dominant-baseline="middle">${port}</text></g>`; }).join("") +
      '<circle class="sn-core" cx="210" cy="210" r="44"/><text class="sn-host" x="210" y="206" text-anchor="middle"></text>' +
      '<text class="sn-sub" x="210" y="226" text-anchor="middle">PROBING</text>';
    svg.querySelector(".sn-host").textContent = host;
    return {node: h("div", {class: "sonar-wrap"}, svg), set(state) {
      svg.classList.remove("probing");
      svg.querySelector(".sn-sub").textContent = Object.values(state).filter(p => p.state === "open").length + " OPEN";
      const beams = svg.querySelector(".sn-beams");
      entries.forEach(([port], i) => {
        const result = state[port]?.state || "closed";
        const g = svg.querySelector(`.sn-port[data-port="${port}"]`);
        g.classList.add(result);
        if (result === "open") {
          const [x, y] = at(i, 162);
          const line = document.createElementNS(ns, "line");
          line.setAttribute("x1", 210); line.setAttribute("y1", 210); line.setAttribute("x2", x); line.setAttribute("y2", y);
          line.setAttribute("pathLength", "1"); line.style.setProperty("--i", i);
          beams.append(line);
        }
      });
    }};
  }

  function buildPorts() {
    const input = h("input", {placeholder: "Host or IP you control, e.g. 192.168.1.1", spellcheck: "false", "aria-label": "Host"});
    const consent = h("input", {type: "checkbox"});
    const go = h("button", {class: "primary"}, "Check ports");
    const out = h("div", {class: "sec-results"});
    const grid = state => h("div", {class: "ports"}, Object.entries(PORTS).map(([port, name], i) =>
      h("div", {class: "port " + (state?.[port]?.state || "probing"), style: `animation-delay:${i * 45}ms`, "data-port": port},
        h("b", null, port), h("span", null, name), h("small", null, state?.[port] ? state[port].state + (state[port].state === "open" ? ` · ${state[port].ms} ms` : "") : "probing"))));
    out.append(emptyState("Check exposed services",
      "Tests whether 24 common service ports accept connections, and flags risky ones such as RDP, SMB, Telnet and unauthenticated databases.",
      "Active check: only test hosts you own or have written permission to test. Probing other people's systems can be illegal."));
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      if (!consent.checked) { put(out, failure("Confirm that you own this host or have permission to test it.")); return; }
      go.disabled = true;
      const radar = sonar(target);
      put(out, h("div", {class: "sonar-row"}, radar.node, h("div", {class: "sonar-side"}, h("p", {class: "muted"}, `Probing ${target}: one TCP connection to each of ${Object.keys(PORTS).length} ports…`))), grid(null));
      try {
        const result = await call("ports", {target, authorized: true});
        const state = Object.fromEntries(result.ports.map(p => [p.port, p]));
        radar.set(state);
        put(out, h("div", {class: "sonar-row"}, radar.node, h("div", {class: "sonar-side"},
            h("div", {class: "stat-row"}, stat(result.open, "open"), stat(result.ports.filter(p => p.state === "closed").length, "closed"),
              stat(result.ports.filter(p => p.state === "filtered").length, "filtered"), stat(result.ip, result.host === result.ip ? "address" : result.host)),
            findingsList(result.findings, result.open ? "No high-risk services are open." : "No common ports are open."))),
          grid(state));
        note(`Port check of ${result.host}: ${result.open} open`, {tool: "ports", title: `Port check of ${result.host}`, body: `${result.open} open port${result.open === 1 ? "" : "s"}`, tone: result.open ? "warn" : "ok"});
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go, h("label", {class: "consent"}, consent, "I own this host or have written permission to test it"));
    return {node: h("div", {class: "sec-pane"}, head("Port check", "A TCP connect test of common service ports, one connection each, for hosts you are authorised to test."), form, out),
            show(params) { if (params?.target) input.value = params.target; input.focus(); }};
  }

  // ---------------------------------------------------------------- vulnerabilities
  function cvssTone(severity) { return {critical: "critical", high: "high", medium: "medium", low: "low"}[severity] || "info"; }
  function cveCard(c, i) {
    return h("article", {class: "cve sev-" + cvssTone(c.severity), style: `animation-delay:${Math.min(i, 20) * 40}ms`},
      h("div", {class: "cve-score"}, h("b", null, c.score ?? "—"), h("span", null, c.severity || "unscored"), c.version ? h("small", null, "CVSS " + c.version) : null),
      h("div", {class: "cve-body"},
        h("div", {class: "cve-top"}, link(c.id, "https://nvd.nist.gov/vuln/detail/" + c.id, "cve-id"),
          c.exploited ? h("span", {class: "sev sev-critical pulse"}, "exploited in the wild") : null,
          h("span", {class: "muted small"}, "published " + c.published), c.cwe.map(w => chip(w))),
        h("p", null, c.description),
        c.vector ? h("code", {class: "vector"}, c.vector) : null,
        c.references.length ? h("div", {class: "refs"}, c.references.slice(0, 4).map(url => link(hostOf(url) + " ↗", url))) : null));
  }
  function buildCve() {
    const input = h("input", {placeholder: "CVE-2021-44228, or a product such as openssh", spellcheck: "false", "aria-label": "CVE ID or keyword"});
    const go = h("button", {class: "primary"}, "Search NVD");
    const out = h("div", {class: "sec-results"});
    const search = value => { input.value = value; form.requestSubmit(); };
    out.append(emptyState("Search known vulnerabilities",
      "Look up a CVE ID or search by product. Results come from the US National Vulnerability Database with CVSS scores, and are marked when CISA has seen them exploited.",
      null), h("div", {class: "suggest"}, h("span", {class: "muted small"}, "Try  "),
      ["log4j", "openssh", "fortinet", "ivanti", "wordpress", "chrome", "CVE-2024-3400"].map(q => h("button", {class: "mini", type: "button", onclick: () => search(q)}, q))));
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const query = input.value.trim();
      if (!query) return;
      go.disabled = true;
      put(out, scanning(`Querying the NVD for “${query}”…`));
      try {
        const result = await call("cve", {query});
        put(out, 
          h("div", {class: "stat-row"}, stat(result.total, "matching CVEs"), stat(result.items.filter(c => c.exploited).length, "exploited (of shown)"),
            stat(result.items.filter(c => c.severity === "critical").length, "critical (of shown)")),
          result.items.length ? h("p", {class: "muted small"}, `Newest ${result.items.length} shown.`) : h("p", {class: "muted"}, "No CVEs match."),
          h("div", {class: "cves"}, result.items.map(cveCard)));
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go);
    return {node: h("div", {class: "sec-pane"}, head("CVE search", "Vulnerabilities from the NIST National Vulnerability Database, newest first."), form, out),
            show(params) { if (params?.query) search(params.query); else input.focus(); }};
  }

  let kevSummary = null;
  function buildKev() {
    const input = h("input", {type: "search", placeholder: "Filter by vendor, product or CVE (e.g. microsoft)", spellcheck: "false", "aria-label": "Filter"});
    const go = h("button", {class: "primary"}, "Filter");
    const stats = h("div", {class: "stat-row"});
    const out = h("div", {class: "kev-list"}, scanning("Loading the CISA catalog…"));
    const load = async query => {
      go.disabled = true;
      try {
        const result = await call("kev", {query});
        if (!query) setThreat(result);
        put(stats, stat(result.total, "exploited CVEs in catalog"), stat(result.added_7d, "added in 7 days"),
          stat(result.added_30d, "added in 30 days"), stat(result.released, "catalog date"));
        put(out, 
          query ? h("p", {class: "muted small"}, `${result.matches} entries match “${query}”${result.matches > result.items.length ? `; newest ${result.items.length} shown` : ""}.`) : null,
          ...result.items.map((v, i) => h("article", {class: "kev", style: `animation-delay:${Math.min(i, 20) * 30}ms`},
            h("div", {class: "kev-date"}, h("b", null, v.dateAdded.slice(5)), h("span", null, v.dateAdded.slice(0, 4))),
            h("div", null,
              h("div", {class: "cve-top"}, h("button", {class: "linkish", type: "button", onclick: () => open("cve", {query: v.cveID})}, v.cveID),
                h("b", null, `${v.vendorProject} ${v.product}`),
                v.knownRansomwareCampaignUse === "Known" ? h("span", {class: "sev sev-critical"}, "ransomware") : null,
                h("span", {class: "muted small"}, "fix by " + v.dueDate)),
              h("p", {class: "kev-name"}, v.vulnerabilityName), h("p", {class: "muted small"}, v.shortDescription)))));
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    };
    const form = h("form", {class: "sec-form", onsubmit: event => { event.preventDefault(); load(input.value.trim()); }}, input, go);
    let loaded = false;
    return {node: h("div", {class: "sec-pane"}, head("Exploited now", "CISA's Known Exploited Vulnerabilities catalog: flaws attackers are using in the wild, newest first. US federal agencies must patch these by the due date."), stats, form, out),
            show() { if (!loaded) { loaded = true; load(""); } }};
  }

  // ---------------------------------------------------------------- IOC extractor
  const BAD_TLDS = new Set("exe dll txt js py php html htm zip rar pdf doc docx xls xlsx png jpg jpeg gif json log sh bat ps1 tmp ini cfg dat bin sys msi jar csv xml md yml yaml css map lnk vbs".split(" "));
  const IOC_TYPES = [
    ["url", "URLs", /\bhttps?:\/\/[^\s"'<>`)\]]+/gi],
    ["ipv4", "IPv4", /\b(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\b/g],
    ["domain", "Domains", /\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}\b/gi],
    ["email", "Emails", /\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b/gi],
    ["sha256", "SHA-256", /\b[a-f0-9]{64}\b/gi],
    ["sha1", "SHA-1", /\b[a-f0-9]{40}\b/gi],
    ["md5", "MD5", /\b[a-f0-9]{32}\b/gi],
    ["cve", "CVEs", /\bCVE-\d{4}-\d{4,7}\b/gi],
    ["attack", "ATT&CK", /\bT1\d{3}(?:\.\d{3})?\b/g],
    ["btc", "Bitcoin", /\b(?:bc1[ac-hj-np-z02-9]{11,71}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b/g],
    ["eth", "Ethereum", /\b0x[a-fA-F0-9]{40}\b/g],
  ];
  const refang = text => text.replace(/hxxp/gi, "http").replace(/\[\.\]|\(\.\)|\{\.\}|\[dot\]/gi, ".").replace(/\[:\]/g, ":").replace(/\[@\]|\[at\]/gi, "@");
  const defang = value => value.replace(/^http/i, "hxxp").replace(/\./g, "[.]");
  function extractIocs(text) {
    const clean = refang(text);
    const found = {};
    for (const [type, , pattern] of IOC_TYPES) {
      const values = new Set();
      for (const match of clean.matchAll(pattern)) {
        let value = match[0].replace(/[.,;:]+$/, "");
        if (type === "domain") {
          value = value.toLowerCase();
          if (BAD_TLDS.has(value.split(".").pop())) continue;
        }
        if (type === "cve") value = value.toUpperCase();
        if (type === "md5" || type === "sha1" || type === "sha256") value = value.toLowerCase();
        values.add(value);
      }
      if (values.size) found[type] = [...values];
    }
    if (found.email && found.domain) found.domain = found.domain.filter(d => !found.email.some(e => e.toLowerCase().endsWith("@" + d)));
    for (const key of Object.keys(found)) if (!found[key].length) delete found[key];
    return found;
  }
  function buildIoc() {
    const area = h("textarea", {rows: "9", spellcheck: "false", placeholder: "Paste a log, phishing email, threat report or alert. Defanged indicators like hxxp://evil[.]com are understood."});
    const defangBox = h("input", {type: "checkbox"});
    const out = h("div", {class: "ioc-out"});
    let found = {};
    const render = () => {
      found = extractIocs(area.value);
      const show = v => defangBox.checked && /url|domain|ipv4|email/.test(v[1]) ? defang(v[0]) : v[0];
      const total = Object.values(found).reduce((n, list) => n + list.length, 0);
      put(out, h("div", {class: "row"}, h("b", null, total + " indicators"), h("span", {class: "spacer"}),
          h("label", {class: "toggle"}, defangBox, "Defang output"),
          copyButton(() => Object.entries(found).map(([type, list]) => list.map(v => `${type},${show([v, type])}`).join("\n")).join("\n"), "Copy all"),
          h("button", {class: "mini", type: "button", onclick: () => download("orbit-iocs.csv", "text/csv",
            "type,value\n" + Object.entries(found).flatMap(([type, list]) => list.map(v => `${type},"${v.replace(/"/g, '""')}"`)).join("\n"))}, "Export CSV")),
        ...IOC_TYPES.filter(([type]) => found[type]).map(([type, label]) => h("section", {class: "ioc-group"},
          h("h4", null, label, h("small", null, found[type].length)),
          h("div", {class: "ioc-vals"}, found[type].slice(0, 300).map(v => {
            const action = type === "domain" ? () => open("audit", {target: v, run: true}) : type === "cve" ? () => open("cve", {query: v})
                         : type === "url" ? () => open("audit", {target: hostOf(v), run: true}) : null;
            return h(action ? "button" : "code", {class: "ioc " + type, type: action ? "button" : null, title: action ? (type === "cve" ? "Look up in the NVD" : "Run a site audit") : null, onclick: action},
              show([v, type]));
          })))));
      if (!total) out.append(h("p", {class: "muted"}, area.value.trim() ? "No indicators found." : "Indicators appear here as you paste."));
    };
    area.oninput = render;
    defangBox.onchange = render;
    render();
    const sample = h("button", {class: "mini", type: "button", onclick: () => {
      area.value = "ALERT 2026-12-14 03:12Z beacon from 10.0.4.17 to hxxps://update-check[.]example-cdn[.]net/gate.php\n" +
        "Dropped payload sha256 9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08 (T1059.001 PowerShell, T1105)\n" +
        "Exploit attempt CVE-2024-3400 from 203.0.113.77; ransom note asks for BTC to bc1qar0srrr7xfkvy5l643lydnw9re59gtzzwf5mdq\n" +
        "Phish sent from billing@paypa1-support.example to finance@yourcompany.example";
      render();
    }}, "Load sample");
    return {node: h("div", {class: "sec-pane"}, head("IOC extractor", "Pulls indicators of compromise out of free text: URLs, IPs, domains, emails, file hashes, CVEs, MITRE ATT&CK techniques and crypto wallets. Runs in your browser."),
      h("div", {class: "row"}, h("span", {class: "muted small"}, "Nothing leaves this page unless you click an indicator to audit it."), h("span", {class: "spacer"}), sample), area, out),
      show() { area.focus(); }};
  }

  // ---------------------------------------------------------------- crypto lab helpers
  const encoder = new TextEncoder();
  const toHex = bytes => [...new Uint8Array(bytes)].map(b => b.toString(16).padStart(2, "0")).join("");
  function md5(bytes) {
    const K = new Uint32Array(64);
    for (let i = 0; i < 64; i++) K[i] = Math.floor(Math.abs(Math.sin(i + 1)) * 2 ** 32) >>> 0;
    const S = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
    const length = bytes.length, total = (((length + 8) >> 6) + 1) << 6;
    const buffer = new Uint8Array(total);
    buffer.set(bytes);
    buffer[length] = 0x80;
    const view = new DataView(buffer.buffer);
    view.setUint32(total - 8, (length * 8) >>> 0, true);
    view.setUint32(total - 4, Math.floor(length / 2 ** 29), true);
    let a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    const M = new Uint32Array(16);
    for (let offset = 0; offset < total; offset += 64) {
      for (let j = 0; j < 16; j++) M[j] = view.getUint32(offset + j * 4, true);
      let A = a0, B = b0, C = c0, D = d0;
      for (let i = 0; i < 64; i++) {
        let F, g;
        if (i < 16) { F = (B & C) | (~B & D); g = i; }
        else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) % 16; }
        else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) % 16; }
        else { F = C ^ (B | ~D); g = (7 * i) % 16; }
        F = (F + A + K[i] + M[g]) >>> 0;
        const s = S[(i >> 4) * 4 + (i % 4)];
        A = D; D = C; C = B;
        B = (B + ((F << s) | (F >>> (32 - s)))) >>> 0;
      }
      a0 = (a0 + A) >>> 0; b0 = (b0 + B) >>> 0; c0 = (c0 + C) >>> 0; d0 = (d0 + D) >>> 0;
    }
    const out = new DataView(new ArrayBuffer(16));
    [a0, b0, c0, d0].forEach((v, i) => out.setUint32(i * 4, v, true));
    return toHex(out.buffer);
  }
  async function digest(algorithm, bytes) {
    return algorithm === "MD5" ? md5(bytes) : toHex(await crypto.subtle.digest(algorithm, bytes));
  }
  function randomInt(n) {
    const limit = Math.floor(2 ** 32 / n) * n;
    const buffer = new Uint32Array(1);
    do crypto.getRandomValues(buffer); while (buffer[0] >= limit);
    return buffer[0] % n;
  }

  // ---------------------------------------------------------------- password audit
  const COMMON = ("123456 password 123456789 12345678 12345 qwerty abc123 password1 111111 123123 1234567 1234567890 000000 iloveyou admin " +
    "welcome monkey dragon letmein football baseball sunshine princess master shadow superman qwertyuiop trustno1 starwars whatever passw0rd " +
    "hello freedom login michael charlie jordan hunter ninja mustang access batman 1q2w3e4r zaq12wsx qazwsx asdfgh asdfghjkl zxcvbnm p@ssw0rd " +
    "changeme secret computer internet summer winter spring autumn flower soccer killer pokemon cheese google samsung apple orange banana " +
    "chocolate love lovely family america london toronto canada liverpool chelsea arsenal hockey tigger cookie pepper ginger maggie buster " +
    "jessica ashley daniel thomas andrew matthew joshua robert william secure administrator root guest test default").split(" ");
  const SEQUENCES = ["abcdefghijklmnopqrstuvwxyz", "0123456789", "qwertyuiop", "asdfghjkl", "zxcvbnm"];
  function hasSequence(text) {
    for (let i = 0; i + 4 <= text.length; i++) {
      const part = text.slice(i, i + 4);
      if (SEQUENCES.some(s => s.includes(part) || [...s].reverse().join("").includes(part))) return true;
    }
    return false;
  }
  function analyzePassword(password) {
    let pool = 0;
    if (/[a-z]/.test(password)) pool += 26;
    if (/[A-Z]/.test(password)) pool += 26;
    if (/\d/.test(password)) pool += 10;
    if (/[^A-Za-z0-9]/.test(password)) pool += 33;
    let bits = [...password].length * Math.log2(pool || 1);
    const issues = [];
    const lower = password.toLowerCase();
    const plain = lower.replace(/[@4]/g, "a").replace(/3/g, "e").replace(/[1!|]/g, "i").replace(/0/g, "o").replace(/[$5]/g, "s").replace(/7/g, "t");
    const core = plain.replace(/^[^a-z]+|[^a-z]+$/g, "");
    if (COMMON.includes(lower) || COMMON.includes(plain)) {
      bits = Math.min(bits, 6); issues.push("It is one of the most common passwords");
    } else if (COMMON.some(w => w.length >= 4 && core.includes(w))) {
      bits = Math.min(bits, 18 + (password.length - core.length) * 3.3); issues.push("It is built around a common word or name");
    }
    if (/(.)\1{2,}/.test(password)) { bits -= 8; issues.push("Repeated characters (aaa)"); }
    if (hasSequence(lower)) { bits -= 10; issues.push("Keyboard or alphabet sequence (abcd, 1234, qwer)"); }
    if (/(19|20)\d\d/.test(password)) { bits -= 6; issues.push("Contains a year, which attackers try early"); }
    if (password.length < 12) issues.push("Shorter than 12 characters");
    if (pool <= 36 && password.length < 16) issues.push("Add upper case, digits or symbols, or make it longer");
    bits = Math.max(0, bits);
    const level = bits < 28 ? 0 : bits < 40 ? 1 : bits < 60 ? 2 : bits < 80 ? 3 : 4;
    return {bits, level, issues, pool};
  }
  const LEVELS = ["Very weak", "Weak", "Fair", "Strong", "Very strong"];
  function buildPassword() {
    const input = h("input", {type: "password", placeholder: "Type a password to test", autocomplete: "off", spellcheck: "false", "aria-label": "Password"});
    const reveal = h("button", {class: "mini", type: "button", onclick: () => { input.type = input.type === "password" ? "text" : "password"; reveal.textContent = input.type === "password" ? "Show" : "Hide"; }}, "Show");
    const meter = h("div", {class: "meter"}, [0, 1, 2, 3, 4].map(() => h("i")));
    const verdict = h("div", {class: "verdict"});
    const times = h("div", {class: "crack"});
    const issues = h("div");
    const breach = h("div", {class: "breach"});
    const check = h("button", {class: "primary", type: "button"}, "Check breach corpus");
    const update = () => {
      const pw = input.value;
      put(breach, );
      if (!pw) { meter.dataset.level = ""; put(verdict, h("span", {class: "muted"}, "Nothing typed yet.")); put(times, ); put(issues, ); return; }
      const r = analyzePassword(pw);
      meter.dataset.level = r.level;
      put(verdict, h("b", null, LEVELS[r.level]), h("span", null, `≈ ${Math.round(r.bits)} bits of entropy · ${[...pw].length} characters · alphabet of ${r.pool}`));
      const guesses = 2 ** Math.max(0, r.bits - 1);
      put(times, ...[["Online, rate-limited", "10 guesses / s", guesses / 10], ["Offline, slow hash (bcrypt)", "10 thousand / s", guesses / 1e4],
                                ["Offline, fast hash (GPU rig)", "100 billion / s", guesses / 1e11]].map(([label, rate, s]) =>
        h("div", null, h("span", null, label), h("small", null, rate), h("b", null, duration(s)))));
      put(issues, r.issues.length ? h("ul", {class: "issues"}, r.issues.map(i => h("li", null, i))) : h("p", {class: "sec-ok"}, "✓ No common patterns found."));
    };
    input.oninput = update;
    check.onclick = async () => {
      if (!input.value) return;
      check.disabled = true;
      put(breach, scanning("Checking Have I Been Pwned…"));
      try {
        const hash = (await digest("SHA-1", encoder.encode(input.value))).toUpperCase();
        const result = await call("pwned", {prefix: hash.slice(0, 5)});
        const count = result.suffixes[hash.slice(5)] || 0;
        put(breach, count
          ? h("div", {class: "breach-hit"}, h("b", null, `Found in ${count.toLocaleString()} breach record${count === 1 ? "" : "s"}`), h("p", null, "Attackers try these first. Do not use this password anywhere."))
          : h("div", {class: "breach-ok"}, h("b", null, "Not found in known breaches"), h("p", null, `Checked against ${Object.keys(result.suffixes).length.toLocaleString()} hashes sharing its prefix. That is not a guarantee of strength.`)));
      } catch (error) { put(breach, failure(error.message)); }
      finally { check.disabled = false; }
    };
    update();
    return {node: h("div", {class: "sec-pane"}, head("Password audit", "Estimates how long a password would survive a guessing attack and checks it against billions of breached passwords."),
      h("div", {class: "sec-form"}, input, reveal), meter, verdict, times, issues, h("div", {class: "row"}, check,
        h("span", {class: "muted small"}, "k-anonymity: only the first 5 characters of the password's SHA-1 hash leave this page.")), breach),
      show() { input.focus(); }};
  }

  // ---------------------------------------------------------------- generator
  const WORDS = ("acid acorn agent alarm album alpha amber anchor angle apple apron arrow aspen atlas atom autumn badge bagel baker bamboo banjo " +
    "barn basil beacon beach bear beaver bell berry bison blade blaze blimp bloom board boat bolt bonus boot bottle brass bread brick bridge " +
    "brook brush bucket buffalo bugle cabin cactus camel candle canyon captain carbon cargo carrot castle cedar cello chalk charm cherry chess " +
    "chimney cider cinema circle citrus clay cliff cloud clover cobalt cocoa comet compass copper coral cotton cougar crane crater crayon " +
    "cricket crystal cube cupcake cycle dagger daisy delta denim desert diesel dingo dolphin domino donut dragon drum dune eagle echo eclipse " +
    "elbow ember emerald engine falcon feather fern ferry fiddle flame flint fossil fox frost galaxy garden garlic gazelle gecko geyser ginger " +
    "glacier globe goblet gopher granite grape gravel guitar hammer harbor harvest hazel helmet heron hickory honey hornet husky iceberg igloo " +
    "indigo iris island ivory jacket jaguar jasmine jelly jigsaw jungle kayak kernel kettle kiwi koala ladder lagoon lantern laser lemon " +
    "lilac lime linen lizard lobster locket lotus lunar magnet mango maple marble meadow melon meteor mint mirror mosaic moss motor muffin " +
    "nectar needle nickel noodle nutmeg oasis ocean olive onion opal orbit orchid otter oyster paddle panda papaya parrot pebble pecan " +
    "pelican pepper piano pickle pigeon pilot pine pixel planet plasma plum pocket polar poppy prairie prism pulsar pumpkin puzzle quartz " +
    "quill rabbit radar radish raven reef ribbon river robin rocket rover ruby saddle saffron salmon sapphire satin saturn scarf sequoia " +
    "shadow shark shell signal silver sketch sled sloth socket solar sonic spark sphinx spider spiral sprout squid stamp starling stone " +
    "sugar summit sunset swan tango thistle thunder tiger timber toast topaz torch tractor trumpet tulip tundra turtle tuxedo umbrella " +
    "valley velvet violin viper vortex waffle walnut walrus wasabi willow window wizard wombat yacht yogurt zebra zephyr zinc").split(" ");
  function buildGenerator() {
    const mode = h("div", {class: "segmented"}, h("button", {type: "button", "aria-pressed": "true", "data-mode": "random"}, "Random"),
                   h("button", {type: "button", "aria-pressed": "false", "data-mode": "phrase"}, "Passphrase"));
    const length = h("input", {type: "range", min: "8", max: "64", value: "20"});
    const lengthOut = h("output", null, "20");
    const sets = {upper: ["A–Z", "ABCDEFGHIJKLMNOPQRSTUVWXYZ"], lower: ["a–z", "abcdefghijklmnopqrstuvwxyz"], digits: ["0–9", "0123456789"], symbols: ["!@#", "!@#$%^&*()-_=+[]{};:,.?/"]};
    const boxes = Object.fromEntries(Object.keys(sets).map(k => [k, h("input", {type: "checkbox", checked: true})]));
    const ambiguous = h("input", {type: "checkbox"});
    const words = h("input", {type: "range", min: "3", max: "10", value: "5"});
    const wordsOut = h("output", null, "5");
    const separator = h("input", {value: "-", maxlength: "3", class: "sep", "aria-label": "Separator"});
    const capital = h("input", {type: "checkbox", checked: true});
    const number = h("input", {type: "checkbox", checked: true});
    const randomOpts = h("div", {class: "gen-opts"}, h("label", null, "Length ", length, lengthOut),
      Object.entries(sets).map(([k, [label]]) => h("label", {class: "toggle"}, boxes[k], label)), h("label", {class: "toggle"}, ambiguous, "No look-alikes (Il1O0)"));
    const phraseOpts = h("div", {class: "gen-opts", hidden: true}, h("label", null, "Words ", words, wordsOut),
      h("label", null, "Separator ", separator), h("label", {class: "toggle"}, capital, "Capitalise"), h("label", {class: "toggle"}, number, "Add a number"));
    const list = h("div", {class: "gen-list"});
    const info = h("p", {class: "muted small"});
    let phrase = false;
    const generate = () => {
      lengthOut.value = length.value; wordsOut.value = words.value;
      const out = [];
      let bits;
      if (phrase) {
        const n = Number(words.value);
        bits = n * Math.log2(WORDS.length) + (number.checked ? Math.log2(100) : 0);
        for (let k = 0; k < 6; k++) {
          const picked = Array.from({length: n}, () => WORDS[randomInt(WORDS.length)]).map(w => capital.checked ? w[0].toUpperCase() + w.slice(1) : w);
          if (number.checked) picked.splice(randomInt(n + 1), 0, String(randomInt(100)));
          out.push(picked.join(separator.value));
        }
      } else {
        const chosen = Object.keys(sets).filter(k => boxes[k].checked).map(k => ambiguous.checked ? [...sets[k][1]].filter(c => !"Il1O0o".includes(c)).join("") : sets[k][1]);
        if (!chosen.length) { put(list, failure("Pick at least one character set.")); info.textContent = ""; return; }
        const alphabet = chosen.join("");
        const n = Number(length.value);
        bits = n * Math.log2(alphabet.length);
        for (let k = 0; k < 6; k++) {
          let pw;
          do pw = Array.from({length: n}, () => alphabet[randomInt(alphabet.length)]).join("");
          while (n >= chosen.length && !chosen.every(set => [...pw].some(c => set.includes(c))));
          out.push(pw);
        }
      }
      info.textContent = `≈ ${Math.round(bits)} bits each · generated in your browser with crypto.getRandomValues`;
      put(list, ...out.map((pw, i) => h("div", {class: "gen-row", style: `animation-delay:${i * 40}ms`}, h("code", null, pw), copyButton(() => pw))));
    };
    mode.onclick = event => {
      const button = event.target.closest("button");
      if (!button) return;
      phrase = button.dataset.mode === "phrase";
      for (const b of mode.children) b.setAttribute("aria-pressed", String(b === button));
      randomOpts.hidden = phrase; phraseOpts.hidden = !phrase;
      generate();
    };
    for (const control of [length, words, separator, capital, number, ambiguous, ...Object.values(boxes)]) control.oninput = generate;
    generate();
    return {node: h("div", {class: "sec-pane"}, head("Generator", "Strong random passwords and memorable passphrases."),
      h("div", {class: "row"}, mode, h("span", {class: "spacer"}), h("button", {class: "primary", type: "button", onclick: generate}, "Regenerate")),
      randomOpts, phraseOpts, info, list), show() {}};
  }

  // ---------------------------------------------------------------- hash lab
  const ALGORITHMS = ["MD5", "SHA-1", "SHA-256", "SHA-384", "SHA-512"];
  const HASH_IDS = [
    [/^\$2[abxy]?\$\d\d\$[./A-Za-z0-9]{53}$/, "bcrypt"], [/^\$argon2(id|i|d)\$/, "Argon2"], [/^\$y\$/, "yescrypt (Linux shadow)"],
    [/^\$6\$/, "SHA-512 crypt (Linux shadow)"], [/^\$5\$/, "SHA-256 crypt"], [/^\$1\$/, "MD5 crypt"], [/^\$(P|H)\$/, "phpass (WordPress, phpBB)"],
    [/^pbkdf2_sha256\$/, "Django PBKDF2-SHA256"], [/^\{SSHA\}/i, "LDAP salted SHA-1"], [/^\*[A-F0-9]{40}$/i, "MySQL 4.1+ password"],
    [/^[a-f0-9]{8}$/i, "CRC-32 or Adler-32"], [/^[a-f0-9]{16}$/i, "MySQL 3, half MD5 or CRC-64"], [/^[a-f0-9]{32}$/i, "MD5, NTLM or MD4"],
    [/^[a-f0-9]{40}$/i, "SHA-1 or RIPEMD-160"], [/^[a-f0-9]{56}$/i, "SHA-224 or SHA3-224"], [/^[a-f0-9]{64}$/i, "SHA-256, SHA3-256 or BLAKE2s"],
    [/^[a-f0-9]{96}$/i, "SHA-384 or SHA3-384"], [/^[a-f0-9]{128}$/i, "SHA-512, SHA3-512 or BLAKE2b"],
    [/^[A-Za-z0-9+/]{22}==$/, "Base64 MD5"], [/^[A-Za-z0-9+/]{27}=$/, "Base64 SHA-1"], [/^[A-Za-z0-9+/]{43}=$/, "Base64 SHA-256"],
  ];
  function buildHash() {
    const area = h("textarea", {rows: "4", spellcheck: "false", placeholder: "Text to hash (UTF-8)"});
    const file = h("input", {type: "file"});
    const expected = h("input", {placeholder: "Paste an expected hash to verify a download", spellcheck: "false"});
    const rows = h("div", {class: "hashes"});
    const source = h("p", {class: "muted small"});
    let values = {}, job = 0;
    const paint = () => {
      const want = expected.value.trim().toLowerCase();
      put(rows, ...ALGORITHMS.map(name => h("div", {class: "hash-row" + (want && values[name] === want ? " match" : "")},
        h("span", null, name), h("code", null, values[name] || "…"), values[name] ? copyButton(() => values[name]) : null)));
      if (want) rows.append(h("p", {class: Object.values(values).includes(want) ? "sec-ok" : "sec-error"},
        Object.values(values).includes(want) ? "✓ Matches " + ALGORITHMS.find(n => values[n] === want) : "✕ No algorithm matches the expected hash"));
    };
    const hashBytes = async (bytes, label) => {
      const id = ++job;
      source.textContent = label;
      const out = {};
      for (const name of ALGORITHMS) out[name] = await digest(name, bytes);
      if (id === job) { values = out; paint(); }
    };
    area.oninput = () => hashBytes(encoder.encode(area.value), `Text · ${encoder.encode(area.value).length} bytes`);
    file.onchange = async () => {
      const f = file.files[0];
      if (!f) return;
      if (f.size > 512 * 1024 * 1024) { source.textContent = "Files over 512 MB are not supported in the browser."; return; }
      source.textContent = `Reading ${f.name}…`;
      hashBytes(new Uint8Array(await f.arrayBuffer()), `File ${f.name} · ${f.size.toLocaleString()} bytes`);
    };
    expected.oninput = paint;
    const idInput = h("input", {placeholder: "Paste a hash to identify its type", spellcheck: "false"});
    const idOut = h("div", {class: "meta-row"});
    idInput.oninput = () => {
      const value = idInput.value.trim();
      const matches = HASH_IDS.filter(([pattern]) => pattern.test(value)).map(([, name]) => name);
      put(idOut, ...(value ? (matches.length ? matches.map(m => chip(m, "ok")) : [chip("Unknown format", "warn")]) : []));
    };
    hashBytes(encoder.encode(""), "Empty input");
    return {node: h("div", {class: "sec-pane"}, head("Hash lab", "Hash text or files with MD5, SHA-1 and the SHA-2 family, verify downloads against a published checksum, and identify unknown hash formats. Files never leave your machine."),
      area, h("div", {class: "row"}, h("label", {class: "file"}, file, "Hash a file…"), source), rows, expected,
      panel("Identify a hash", "", idInput, idOut)), show() { area.focus(); }};
  }

  // ---------------------------------------------------------------- JWT decoder
  function base64UrlBytes(segment) {
    const text = atob(segment.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - segment.length % 4) % 4));
    return Uint8Array.from(text, c => c.charCodeAt(0));
  }
  const base64Url = bytes => btoa(String.fromCharCode(...new Uint8Array(bytes))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  function buildJwt() {
    const area = h("textarea", {rows: "4", spellcheck: "false", placeholder: "Paste a JSON Web Token (eyJ…)"});
    const out = h("div", {class: "jwt-out"});
    const secret = h("input", {type: "password", placeholder: "Shared secret (HS256 / HS384 / HS512)", autocomplete: "off"});
    const verifyOut = h("span");
    let parts = null, header = null;
    const verify = h("button", {class: "mini", type: "button", onclick: async () => {
      if (!parts || !/^HS(256|384|512)$/.test(header?.alg)) { put(verifyOut, chip("Only HMAC tokens can be checked here", "warn")); return; }
      const key = await crypto.subtle.importKey("raw", encoder.encode(secret.value), {name: "HMAC", hash: "SHA-" + header.alg.slice(2)}, false, ["sign"]);
      const signature = base64Url(await crypto.subtle.sign("HMAC", key, encoder.encode(parts[0] + "." + parts[1])));
      put(verifyOut, signature === parts[2] ? chip("Signature valid", "ok") : chip("Signature does not match", "bad"));
    }}, "Verify signature");
    const render = () => {
      const token = area.value.trim().replace(/^Bearer\s+/i, "");
      put(verifyOut, );
      if (!token) { put(out, h("p", {class: "muted"}, "Decoded header and claims appear here. Decoding happens in your browser.")); parts = null; return; }
      parts = token.split(".");
      try {
        if (parts.length !== 3) throw new Error("A JWT has three dot-separated parts.");
        const decode = s => JSON.parse(new TextDecoder().decode(base64UrlBytes(s)));
        header = decode(parts[0]);
        const payload = decode(parts[1]);
        const warnings = [];
        const now = Date.now() / 1000;
        if (!header.alg || header.alg.toLowerCase() === "none") warnings.push(["critical", "Unsigned token (alg none)", "Anyone can forge it. Servers must reject alg none."]);
        if (/^HS/.test(header.alg)) warnings.push(["info", "Symmetric HMAC signature", "Security depends on a long random secret; weak secrets can be cracked offline."]);
        if (payload.exp === undefined) warnings.push(["medium", "No expiry (exp)", "The token stays valid until the key changes."]);
        else if (payload.exp < now) warnings.push(["low", "Token has expired", `Expired ${duration(now - payload.exp)} ago.`]);
        if (payload.nbf && payload.nbf > now) warnings.push(["low", "Not valid yet (nbf)", ""]);
        if (header.jku || header.x5u) warnings.push(["high", "Header points to a remote key (jku/x5u)", "Servers that follow it can be tricked into trusting an attacker's key."]);
        const sensitive = Object.keys(payload).filter(k => /pass|secret|ssn|card|cvv|token/i.test(k));
        if (sensitive.length) warnings.push(["high", "Sensitive-looking claims", sensitive.join(", ") + ". JWT payloads are readable by anyone."]);
        const time = v => typeof v === "number" ? `${new Date(v * 1000).toISOString().replace("T", " ").slice(0, 19)} UTC (${v < now ? duration(now - v) + " ago" : "in " + duration(v - now)})` : String(v);
        const claims = Object.entries(payload).filter(([k]) => ["iss", "sub", "aud", "exp", "nbf", "iat", "jti", "scope", "role", "roles"].includes(k));
        put(out, 
          h("div", {class: "meta-row"}, chip("alg " + (header.alg || "none"), header.alg && header.alg !== "none" ? "" : "bad"), header.typ ? chip(header.typ) : null, header.kid ? chip("kid " + header.kid) : null),
          findingsList(warnings.map(([severity, title, detail]) => ({severity, title, detail})), "No structural issues."),
          claims.length ? kv(claims.map(([k, v]) => [k, ["exp", "nbf", "iat"].includes(k) ? time(v) : Array.isArray(v) ? v.join(", ") : typeof v === "object" ? JSON.stringify(v) : String(v)])) : null,
          h("div", {class: "jwt-cols"}, h("div", null, h("h4", null, "Header"), h("pre", {class: "json"}, JSON.stringify(header, null, 2))),
            h("div", null, h("h4", null, "Payload"), h("pre", {class: "json"}, JSON.stringify(payload, null, 2)))),
          h("div", {class: "row"}, secret, verify, verifyOut));
      } catch (error) { put(out, failure("Not a decodable JWT: " + error.message)); parts = null; }
    };
    area.oninput = render;
    render();
    return {node: h("div", {class: "sec-pane"}, head("JWT decoder", "Decode a JSON Web Token, check its claims and expiry, spot risky headers, and verify HMAC signatures locally."), area, out),
            show() { area.focus(); }};
  }

  // ---------------------------------------------------------------- encoder
  const utf8ToBase64 = s => btoa(String.fromCharCode(...encoder.encode(s)));
  const base64ToUtf8 = s => new TextDecoder("utf-8", {fatal: true}).decode(Uint8Array.from(atob(s.replace(/\s+/g, "").replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - s.replace(/\s+/g, "").length % 4) % 4)), c => c.charCodeAt(0)));
  const OPERATIONS = {
    "Base64 encode": utf8ToBase64,
    "Base64 decode": base64ToUtf8,
    "URL encode": encodeURIComponent,
    "URL decode": s => decodeURIComponent(s.replace(/\+/g, " ")),
    "Hex encode": s => toHex(encoder.encode(s)),
    "Hex decode": s => new TextDecoder("utf-8", {fatal: true}).decode(Uint8Array.from(s.replace(/^0x|[\s:]/gi, "").match(/../g) || [], b => { const n = parseInt(b, 16); if (Number.isNaN(n)) throw new Error("invalid hex"); return n; })),
    "HTML escape": s => s.replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c])),
    "HTML unescape": s => new DOMParser().parseFromString(`<!doctype html><body>${s.replace(/</g, "&lt;")}`, "text/html").body.textContent,
    "ROT13": s => s.replace(/[a-z]/gi, c => String.fromCharCode((c <= "Z" ? 90 : 122) >= (c = c.charCodeAt(0) + 13) ? c : c - 26)),
    "Binary": s => [...encoder.encode(s)].map(b => b.toString(2).padStart(8, "0")).join(" "),
    "Reverse": s => [...s].reverse().join(""),
    "Defang": s => s.replace(/http/gi, m => m.slice(0, 1) + "xx" + m.slice(3)).replace(/\.(?=[a-z0-9])/gi, "[.]"),
    "Refang": refang,
    "JSON pretty": s => JSON.stringify(JSON.parse(s), null, 2),
    "Unix time": s => s.trim().split(/\s+/).map(t => { const n = Number(t); if (!Number.isFinite(n)) throw new Error("not a number"); return new Date(n > 1e12 ? n : n * 1000).toISOString(); }).join("\n"),
  };
  function buildEncoder() {
    const input = h("textarea", {rows: "6", spellcheck: "false", placeholder: "Input"});
    const output = h("textarea", {rows: "6", spellcheck: "false", readonly: true, placeholder: "Output"});
    let op = "Base64 encode";
    const ops = h("div", {class: "ops"}, Object.keys(OPERATIONS).map(name => h("button", {type: "button", "aria-pressed": String(name === op), "data-op": name}, name)));
    const status = h("span", {class: "muted small"});
    const run = () => {
      try { output.value = input.value ? OPERATIONS[op](input.value) : ""; status.textContent = input.value ? `${op} · ${output.value.length} chars` : ""; output.classList.remove("bad"); }
      catch (error) { output.value = ""; status.textContent = `${op} failed: ${error.message}`; output.classList.add("bad"); }
    };
    ops.onclick = event => {
      const button = event.target.closest("button");
      if (!button) return;
      op = button.dataset.op;
      for (const b of ops.children) b.setAttribute("aria-pressed", String(b === button));
      run();
    };
    input.oninput = run;
    return {node: h("div", {class: "sec-pane"}, head("Encoder", "Convert text between common encodings. Chain steps with “Use output as input”."), ops,
      h("div", {class: "enc-cols"}, input, output),
      h("div", {class: "row"}, status, h("span", {class: "spacer"}),
        h("button", {class: "mini", type: "button", onclick: () => { input.value = output.value; run(); }}, "Use output as input ↺"), copyButton(() => output.value))),
      show() { input.focus(); }};
  }

  // ---------------------------------------------------------------- host lookup (dig / host / whois)
  const fmtBytes = n => n < 1024 ? n + " B" : n < 1048576 ? (n / 1024).toFixed(1) + " KB" : n < 1073741824 ? (n / 1048576).toFixed(1) + " MB" : (n / 1073741824).toFixed(2) + " GB";
  const pivot = (label, tool, target) => h("button", {class: "mini", type: "button", onclick: () => open(tool, {target, run: true})}, label);
  function networkPanel(info, address) {
    if (!info) return panel("Network owner", "", h("p", {class: "muted small"}, address ? "No registry data for this address." : "No address to look up."));
    return panel("Network owner", "", kv([["Address", address], ["ASN", info.asn ? "AS" + info.asn : ""], ["Organisation", info.org], ["ISP", info.isp],
      ["Domain", info.domain], ["Location", [info.city, info.region, info.country].filter(Boolean).join(", ")]]));
  }
  function buildLookup() {
    const input = h("input", {placeholder: "example.com or 8.8.8.8", spellcheck: "false", "aria-label": "Domain or IP address"});
    const go = h("button", {class: "primary"}, "Look up");
    const out = h("div", {class: "sec-results"});
    out.append(emptyState("Resolve a domain or an IP address",
      "Like dig, host and whois: every common DNS record for a domain, or the reverse-DNS name, network owner (ASN) and location of an IP address.",
      "Sources: Cloudflare DNS over HTTPS and ipwho.is. Passive: nothing is sent to the target."));
    const lookup = value => { input.value = value; form.requestSubmit(); };
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      go.disabled = true;
      put(out, scanning(`Resolving ${target}…`));
      try {
        const r = await call("lookup", {target});
        if (r.kind === "ip") {
          put(out, h("div", {class: "stat-row"}, stat(r.query, "IPv" + r.version), stat(r.scope, "scope"), stat(r.ptr.length, "PTR names")),
            h("div", {class: "audit-grid"},
              panel("Reverse DNS", "", r.ptr.length ? h("div", {class: "pivots"}, r.ptr.map(name => h("button", {class: "linkish", type: "button", onclick: () => lookup(name)}, name)))
                : h("p", {class: "muted small"}, "No PTR record for this address.")),
              networkPanel(r.network, r.query)));
        } else {
          const rows = Object.entries(r.records).flatMap(([type, list]) => list.map(entry => ({type, ...entry})));
          const value = row => ["A", "AAAA"].includes(row.type) ? h("button", {class: "linkish", type: "button", onclick: () => lookup(row.value)}, row.value) : row.value;
          put(out, h("div", {class: "stat-row"}, stat(r.address || "—", "address"), stat(rows.length, "records"), stat(r.dnssec ? "signed" : "unsigned", "DNSSEC")),
            h("div", {class: "row"}, h("span", {class: "muted small"}, "Pivot:"), pivot("Tech fingerprint", "fingerprint", r.query), pivot("Wayback history", "wayback", r.query),
              pivot("Subdomains", "subdomains", r.query), pivot("Site audit", "audit", r.query), h("span", {class: "spacer"}),
              copyButton(() => rows.map(x => `${x.name}\t${x.ttl ?? ""}\tIN\t${x.type}\t${x.value}`).join("\n"), "Copy as zone file")),
            h("div", {class: "audit-grid"},
              panel("DNS records", "", rows.length ? h("table", {class: "records"}, h("tbody", null, rows.map(x =>
                h("tr", null, h("td", {class: "rtype"}, x.type), h("td", null, value(x)), h("td", {class: "muted ttl"}, x.ttl != null ? x.ttl + "s" : ""))))) : h("p", {class: "muted"}, "No records.")),
              networkPanel(r.network, r.address)));
        }
        note(`Looked up ${r.query}`);
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go);
    return {node: h("div", {class: "sec-pane"}, head("Host lookup", "DNS records, reverse DNS and network ownership, in the spirit of dig, host and whois."), form, out),
            show(params) { if (params?.target) input.value = params.target; if (params?.run) form.requestSubmit(); else input.focus(); }};
  }

  // ---------------------------------------------------------------- technology fingerprint (WhatWeb)
  function buildFingerprint() {
    const input = h("input", {placeholder: "example.com", spellcheck: "false", "aria-label": "Website"});
    const go = h("button", {class: "primary"}, "Fingerprint");
    const out = h("div", {class: "sec-results"});
    out.append(emptyState("Identify a website's technology stack",
      "Like WhatWeb: recognises web servers, CDNs and firewalls, languages, frameworks, CMSs, JavaScript libraries and analytics from one ordinary page request, and flags disclosed or outdated versions.",
      "Reads the home page's response headers, cookie names and HTML, the same as a browser visit."));
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      go.disabled = true;
      put(out, scanning(`Requesting https://${target}/ and matching signatures…`));
      try {
        const r = await call("fingerprint", {target});
        const groups = new Map();
        for (const t of r.technologies) groups.set(t.category, [...(groups.get(t.category) || []), t]);
        put(out, h("div", {class: "stat-row"}, stat(r.technologies.length, "technologies"), stat(r.status, "HTTP status"), stat(r.ms + " ms", "response"), stat(fmtBytes(r.bytes), "read")),
          r.title ? h("p", {class: "target-line"}, h("span", {class: "muted"}, "Title  "), r.title, h("span", {class: "muted"}, "  ·  "), link(r.url, r.url)) : null,
          h("div", {class: "techs"}, [...groups].map(([category, list], i) => h("article", {class: "tech-group", style: `animation-delay:${i * 50}ms`}, h("h3", null, category),
            list.map(t => h("div", {class: "tech"}, h("b", null, t.name), t.version ? chip("v" + t.version, "ok") : null, h("small", null, t.evidence)))))),
          panel("Findings", "", findingsList(r.findings, "No disclosed or outdated versions found.")),
          h("details", null, h("summary", null, `Response headers (${r.headers.length})`), h("pre", null, r.headers.map(x => `${x.name}: ${x.value}`).join("\n"))));
        note(`Fingerprinted ${r.host}: ${r.technologies.map(t => t.name).slice(0, 4).join(", ") || "nothing recognised"}`, {tool: "fingerprint", title: `Fingerprinted ${r.host}`, body: `${r.technologies.length} technologies recognised`});
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go);
    return {node: h("div", {class: "sec-pane"}, head("Tech fingerprint", "What a website runs on, from its headers, cookies and page source."), form, out),
            show(params) { if (params?.target) input.value = params.target; if (params?.run) form.requestSubmit(); else input.focus(); }};
  }

  // ---------------------------------------------------------------- Wayback Machine (OSINT)
  function buildWayback() {
    const input = h("input", {placeholder: "example.com", spellcheck: "false", "aria-label": "Domain"});
    const go = h("button", {class: "primary"}, "Search archive");
    const out = h("div", {class: "sec-results"});
    out.append(emptyState("Look into a domain's past",
      "The Internet Archive has crawled the web since 1996. See when a site was captured, browse old versions, and list the URLs and subdomains the archive has seen, including pages that no longer exist.",
      "Source: the Wayback Machine's public CDX index. Large domains can take up to a minute."));
    let data = null, kind = "all";
    const filterBox = h("input", {type: "search", placeholder: "Filter URLs", spellcheck: "false"});
    const kinds = h("div", {class: "ops"});
    const tableHost = h("div", {class: "scroll-table"});
    const visible = () => (data.urls || []).filter(u => (kind === "all" || u.kind === kind) && (!filterBox.value.trim() || u.url.toLowerCase().includes(filterBox.value.trim().toLowerCase())));
    const renderTable = () => {
      const rows = visible();
      for (const b of kinds.children) b.setAttribute("aria-pressed", String(b.dataset.kind === kind));
      put(tableHost, rows.length ? h("table", {class: "subs"}, h("thead", null, h("tr", null, ["First archived", "Type", "Status", "URL"].map(t => h("th", null, t)))),
        h("tbody", null, rows.slice(0, 800).map(u => h("tr", null, h("td", {class: "mono"}, u.first), h("td", null, chip(u.kind)), h("td", {class: "num"}, u.status),
          h("td", {class: "name wide"}, link(u.url, u.link)))))) : h("p", {class: "muted"}, "No archived URLs match."),
        rows.length > 800 ? h("p", {class: "muted small"}, `Showing 800 of ${rows.length}.`) : null);
    };
    filterBox.oninput = renderTable;
    kinds.onclick = event => { const b = event.target.closest("button"); if (b) { kind = b.dataset.kind; renderTable(); } };
    const form = h("form", {class: "sec-form", onsubmit: async event => {
      event.preventDefault();
      const target = hostOf(input.value.trim());
      if (!target) return;
      go.disabled = true; kind = "all"; filterBox.value = "";
      put(out, scanning(`Querying the Wayback Machine for ${target}…`));
      try {
        data = await call("wayback", {target});
        const peak = Math.max(1, ...data.years.map(y => y.days));
        put(kinds, h("button", {type: "button", "data-kind": "all"}, `all ${data.urls?.length ?? 0}`),
          Object.entries(data.kinds).map(([k, n]) => h("button", {type: "button", "data-kind": k}, `${k} ${n}`)));
        put(out, h("div", {class: "stat-row"}, stat(data.captures, "days captured"), stat(data.first || "—", "first capture"), stat(data.last || "—", "latest capture"),
            stat(data.urls ? data.urls.length : "—", "archived URLs"), stat(data.hosts.length, "hosts seen")),
          data.partial ? h("p", {class: "sec-error"}, "⚠ " + data.partial) : null,
          h("div", {class: "row"}, data.first_link ? link("Oldest snapshot ↗", data.first_link) : null, data.last_link ? link("Latest snapshot ↗", data.last_link) : null,
            pivot("Host lookup", "lookup", data.host), pivot("Tech fingerprint", "fingerprint", data.host)),
          data.years.length ? panel("Home page captures per year", "", h("div", {class: "years"}, data.years.map((y, i) =>
            h("div", {class: "year", title: `${y.year}: captured on ${y.days} days`, style: `--h:${Math.max(3, y.days / peak * 100)}%;animation-delay:${i * 25}ms`}, h("i"), h("span", null, "’" + y.year.slice(2)))))) : null,
          data.hosts.length ? panel("Hosts in the archive", "", h("div", {class: "pivots"}, data.hosts.map(x =>
            h("button", {class: "linkish", type: "button", title: `${x.urls} archived URLs`, onclick: () => open("lookup", {target: x.host, run: true})}, x.host, h("small", null, " " + x.urls))))) : null,
          data.urls ? panel("Archived URLs", "", h("div", {class: "row"}, filterBox, h("span", {class: "spacer"}), copyButton(() => visible().map(u => u.url).join("\n"), "Copy URLs"),
            h("button", {class: "mini", type: "button", onclick: () => download(`orbit-wayback-${data.host}.txt`, "text/plain", data.urls.map(u => u.url).join("\n"))}, "Export")), kinds, tableHost) : null);
        if (data.urls) renderTable();
        note(`Wayback: ${data.host} captured on ${data.captures} days since ${data.first || "never"}`, {tool: "wayback", title: `Wayback history of ${data.host}`, body: `Captured on ${data.captures} days since ${data.first || "never"}`});
      } catch (error) { put(out, failure(error.message)); }
      finally { go.disabled = false; }
    }}, input, go);
    return {node: h("div", {class: "sec-pane"}, head("Wayback history", "Archived snapshots, URLs and hosts for a domain from the Internet Archive."), form, out),
            show(params) { if (params?.target) input.value = params.target; if (params?.run) form.requestSubmit(); else input.focus(); }};
  }

  // ---------------------------------------------------------------- packet viewer (Wireshark)
  // Traffic over time for the packet viewer: stacked bars per protocol that grow in from left to right.
  const PROTO_COLORS = {tcp: "#a78bfa", udp: "#2dd4bf", dns: "#facc15", mdns: "#facc15", llmnr: "#facc15", http: "#4ade80", tls: "#ff4fd8", ssl: "#ff4fd8",
    quic: "#f0abfc", arp: "#fb923c", icmp: "#f472b6", icmpv6: "#f472b6", ssh: "#f87171"};
  function timeline(r) {
    const canvas = h("canvas", {class: "pkt-timeline", "aria-label": "Packets over time by protocol"});
    const tip = h("div", {class: "pkt-tip", hidden: true});
    const node = panel("Traffic over time", "pkt-time", h("div", {class: "pkt-time-wrap"}, canvas, tip));
    if (!r.packets.length) return node;
    const t0 = r.packets[0].time, span = Math.max(r.duration, 1e-3), N = 90;
    const top = r.protocols.slice(0, 6).map(x => x.name);
    const keyOf = p => top.includes(p.proto) ? p.proto : "other";
    const buckets = Array.from({length: N}, () => ({total: 0}));
    for (const p of r.packets) {
      const b = buckets[Math.min(N - 1, Math.floor((p.time - t0) / span * N))];
      const k = keyOf(p); b[k] = (b[k] || 0) + 1; b.total++;
    }
    const peak = Math.max(1, ...buckets.map(b => b.total));
    const keys = [...top, "other"];
    const color = k => PROTO_COLORS[k.toLowerCase().replace(/[^a-z0-9]/g, "")] || "#6b6b6b";
    node.append(h("div", {class: "pkt-legend"}, keys.filter(k => buckets.some(b => b[k])).map(k => h("span", null, h("i", {style: `background:${color(k)}`}), k))));
    let started = 0, hover = -1;
    const draw = now => {
      const w = canvas.clientWidth, hgt = canvas.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
      if (!w) return;
      if (canvas.width !== Math.round(w * dpr)) { canvas.width = Math.round(w * dpr); canvas.height = Math.round(hgt * dpr); }
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, w, hgt);
      const t = motion.still ? 1e9 : now - started;
      const bw = w / N, base = hgt - 18;
      ctx.strokeStyle = "rgba(255,255,255,.06)"; ctx.lineWidth = 1;
      for (const k of [0.25, 0.5, 0.75]) { ctx.beginPath(); ctx.moveTo(0, base - base * k); ctx.lineTo(w, base - base * k); ctx.stroke(); }
      let busy = false;
      buckets.forEach((b, i) => {
        const local = Math.min(1, Math.max(0, (t - i * 9) / 520));      // each bar rises a little after the one before
        if (local < 1) busy = true;
        const grow = 1 - (1 - local) ** 3;
        let y = base;
        for (const k of keys) {
          if (!b[k]) continue;
          const bh = b[k] / peak * (base - 6) * grow;
          ctx.fillStyle = color(k); ctx.globalAlpha = hover === -1 || hover === i ? 0.9 : 0.35;
          ctx.fillRect(i * bw + 1, y - bh, Math.max(1, bw - 2), bh);
          y -= bh;
        }
        if (b.total && local > 0) { ctx.globalAlpha = 0.9 * grow; ctx.shadowColor = color(keys.find(k => b[k])); ctx.shadowBlur = 10;
          ctx.fillRect(i * bw + 1, y - 1.5, Math.max(1, bw - 2), 1.5); ctx.shadowBlur = 0; }
      });
      ctx.globalAlpha = 1; ctx.fillStyle = "#8a8a8a"; ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.textBaseline = "alphabetic";
      ctx.textAlign = "left"; ctx.fillText("0 s", 2, hgt - 3);
      ctx.textAlign = "right"; ctx.fillText(span.toFixed(span < 10 ? 2 : 0) + " s", w - 2, hgt - 3);
      if (busy) requestAnimationFrame(draw);
    };
    canvas.onpointermove = event => {
      const rect = canvas.getBoundingClientRect();
      const i = Math.min(N - 1, Math.max(0, Math.floor((event.clientX - rect.left) / rect.width * N)));
      if (i !== hover) { hover = i; requestAnimationFrame(draw); }
      const b = buckets[i];
      tip.hidden = !b.total;
      tip.replaceChildren(h("b", null, `${(i * span / N).toFixed(2)}–${((i + 1) * span / N).toFixed(2)} s · ${b.total} packets`),
        ...keys.filter(k => b[k]).map(k => h("span", null, h("i", {style: `background:${color(k)}`}), `${k} ${b[k]}`)));
      tip.style.left = Math.min(rect.width - 190, Math.max(0, event.clientX - rect.left + 12)) + "px";
    };
    canvas.onpointerleave = () => { hover = -1; tip.hidden = true; requestAnimationFrame(draw); };
    new ResizeObserver(() => requestAnimationFrame(draw)).observe(canvas);
    requestAnimationFrame(now => { started = now; draw(now); });
    return node;
  }

  function buildPackets() {
    const file = h("input", {type: "file", accept: ".pcap,.pcapng,.cap,.dmp"});
    const drop = h("label", {class: "dropzone"}, file, h("b", null, "Open a capture file"), h("span", null, "Drop a .pcap or .pcapng here, or click to choose. Up to 300 MB."));
    const out = h("div", {class: "sec-results"});
    const intro = emptyState("Inspect network traffic",
      "Like Wireshark: open a capture to see every packet with protocol decoding (Ethernet, ARP, IPv4/IPv6, TCP, UDP, ICMP, DNS, HTTP, TLS server names, SSH), conversations, top talkers, DNS queries and the servers contacted.",
      "The file is parsed in your browser and never uploaded. Record one with Wireshark, or in a terminal: sudo tcpdump -i en0 -w capture.pcap");
    out.append(intro);
    let result = null, shown = [], limit = 1000, selected = null;
    const filterBox = h("input", {type: "search", class: "pkt-filter", placeholder: "Display filter: tcp port 443 · dns · host 10.0.0.2 · !arp · tls or http", spellcheck: "false", "aria-label": "Display filter"});
    const count = h("span", {class: "muted small"});
    const list = h("div", {class: "pkt-list"});
    const detail = h("div", {class: "pkt-detail"});
    const fmtTime = t => t.toFixed(6);
    const renderList = () => {
      let test;
      try { test = packets.compile(filterBox.value); filterBox.classList.remove("bad"); } catch { filterBox.classList.add("bad"); return; }
      shown = result.packets.filter(test);
      count.textContent = `${shown.length.toLocaleString()} of ${result.packets.length.toLocaleString()} packets`;
      put(list, h("table", {class: "pkts"}, h("thead", null, h("tr", null, ["No.", "Time", "Source", "Destination", "Protocol", "Length", "Info"].map(t => h("th", null, t)))),
        h("tbody", null, shown.slice(0, limit).map(p => h("tr", {"data-n": p.n, "data-p": p.proto.toLowerCase().replace(/[^a-z0-9]/g, ""), class: p.n === selected ? "sel" : ""},
          h("td", {class: "num"}, p.n), h("td", {class: "num"}, fmtTime(p.time)), h("td", null, p.src), h("td", null, p.dst), h("td", {class: "proto"}, p.proto),
          h("td", {class: "num"}, p.length), h("td", {class: "info"}, p.info))))),
        shown.length > limit ? h("button", {class: "mini more", type: "button", onclick: () => { limit += 2000; renderList(); }}, `Show more (${(shown.length - limit).toLocaleString()} hidden)`) : null);
    };
    const showPacket = n => {
      const p = result.packets[n - 1];
      if (!p) return;
      selected = n;
      for (const row of list.querySelectorAll("tr.sel")) row.classList.remove("sel");
      list.querySelector(`tr[data-n="${n}"]`)?.classList.add("sel");
      put(detail, h("div", {class: "layers"}, h("h3", null, `Packet ${n}`), p.layers.map((layer, i) =>
          h("details", {open: i > 0 ? true : null}, h("summary", null, layer.name), kv(layer.fields.map(([k, v]) => [k, String(v)]))))),
        h("div", {class: "hexwrap"}, h("div", {class: "row"}, h("h3", null, "Bytes"), h("span", {class: "spacer"}), copyButton(() => Array.from(p.data, b => b.toString(16).padStart(2, "0")).join(""), "Copy hex")),
          h("pre", {class: "hex"}, packets.hexdump(p.data))));
    };
    list.onclick = event => { const row = event.target.closest("tr[data-n]"); if (row) showPacket(+row.dataset.n); };
    filterBox.oninput = () => { limit = 1000; renderList(); };
    const applyFilter = value => { filterBox.value = value; limit = 1000; renderList(); list.scrollIntoView({behavior: "smooth", block: "nearest"}); };
    const render = name => {
      const r = result, total = Math.max(1, r.bytes);
      put(out, h("div", {class: "stat-row"}, stat(r.packets.length, "packets"), stat(fmtBytes(r.bytes), "on the wire"), stat(r.duration.toFixed(1) + " s", "duration"),
          stat(r.conversations.length, "conversations"), stat(r.format, name)),
        timeline(r),
        r.truncated ? h("p", {class: "sec-error"}, "⚠ The file ends mid-packet or exceeds the packet limit; the rest was skipped.") : null,
        h("div", {class: "pkt-summary"},
          panel("Protocols", "", h("div", {class: "protos"}, r.protocols.slice(0, 14).map(x => h("button", {type: "button", class: "proto-bar", "data-p": x.name.toLowerCase().replace(/[^a-z0-9]/g, ""),
            onclick: () => applyFilter(x.name.toLowerCase())}, h("span", null, x.name), h("i", {style: `--w:${x.bytes / total * 100}%`}), h("small", null, `${x.packets.toLocaleString()} · ${(x.bytes / total * 100).toFixed(1)}%`))))),
          panel("Top talkers", "", r.talkers.length ? h("table", {class: "mini-table"}, h("tbody", null, r.talkers.slice(0, 10).map(t => h("tr", null,
            h("td", null, h("button", {class: "linkish", type: "button", onclick: () => applyFilter("host " + t.address)}, t.address)), h("td", {class: "num"}, t.packets.toLocaleString()), h("td", {class: "num"}, fmtBytes(t.bytes)))))) : h("p", {class: "muted small"}, "No IP traffic.")),
          panel("Servers contacted", "", r.servers.length ? h("table", {class: "mini-table"}, h("tbody", null, r.servers.slice(0, 12).map(s => h("tr", null,
            h("td", null, h("button", {class: "linkish", type: "button", onclick: () => applyFilter(s.name)}, s.name)), h("td", {class: "muted"}, s.how), h("td", {class: "num"}, s.packets))))) : h("p", {class: "muted small"}, "No TLS server names or HTTP hosts seen.")),
          panel("DNS queries", "", r.dns.length ? h("table", {class: "mini-table"}, h("tbody", null, r.dns.slice(0, 12).map(q => h("tr", null,
            h("td", null, h("button", {class: "linkish", type: "button", onclick: () => applyFilter(q.name)}, q.name)), h("td", {class: "muted"}, q.types.join(" ")),
            h("td", {class: q.failed ? "bad" : "muted"}, q.failed ? "failed" : q.answers.slice(0, 2).join(", ")))))) : h("p", {class: "muted small"}, "No DNS traffic."))),
        h("details", null, h("summary", null, `Conversations (${r.conversations.length})`), h("table", {class: "subs"},
          h("thead", null, h("tr", null, ["Transport", "Endpoint A", "Endpoint B", "Protocol", "Packets", "Bytes", "Duration"].map(t => h("th", null, t)))),
          h("tbody", null, r.conversations.slice(0, 200).map(c => h("tr", null, h("td", null, c.transport), h("td", {class: "mono"}, c.a), h("td", {class: "mono"}, c.b), h("td", null, c.proto),
            h("td", {class: "num"}, c.packets.toLocaleString()), h("td", {class: "num"}, fmtBytes(c.bytes)), h("td", {class: "num"}, (c.end - c.start).toFixed(2) + " s")))))),
        h("div", {class: "row"}, filterBox, count), list, detail);
      selected = null; limit = 1000; filterBox.value = "";
      put(detail, h("p", {class: "muted small"}, "Select a packet to see its decoded layers and bytes."));
      renderList();
    };
    const load = async f => {
      if (!f) return;
      if (f.size > 300 * 1024 * 1024) { put(out, failure("Captures over 300 MB are too large to open in the browser. Split it with editcap -c first.")); return; }
      put(out, scanning(`Reading ${f.name} (${fmtBytes(f.size)})…`));
      try {
        const buffer = await f.arrayBuffer();
        await new Promise(r => setTimeout(r, 30));
        result = packets.analyze(buffer);
        render(f.name);
        note(`Opened ${f.name}: ${result.packets.length} packets`, {tool: "pcap", title: `Opened ${f.name}`, body: `${result.packets.length.toLocaleString()} packets decoded`});
      } catch (error) { put(out, failure(error.message)); }
    };
    file.onchange = () => load(file.files[0]);
    drop.ondragover = event => { event.preventDefault(); drop.classList.add("over"); };
    drop.ondragleave = () => drop.classList.remove("over");
    drop.ondrop = event => { event.preventDefault(); drop.classList.remove("over"); load(event.dataTransfer.files[0]); };
    return {node: h("div", {class: "sec-pane wide"}, head("Packet viewer", "Open pcap and pcapng captures and browse every packet, Wireshark-style, without uploading anything."), drop, out),
            show() {}};
  }

  // ---------------------------------------------------------------- navigation and threat level
  const BUILD = {audit: buildAudit, subdomains: buildSubdomains, ports: buildPorts, cve: buildCve, kev: buildKev, ioc: buildIoc,
                 password: buildPassword, generate: buildGenerator, hash: buildHash, jwt: buildJwt, encode: buildEncoder,
                 lookup: buildLookup, fingerprint: buildFingerprint, wayback: buildWayback, pcap: buildPackets};
  const nav = $("secTools"), main = $("secMain");
  put(nav, h("div", {class: "sec-title"}, h("b", null, "TOOLKIT"), h("span", null, TOOLS.reduce((n, [, tools]) => n + tools.length, 0) + " modules")),
    ...TOOLS.map(([group, tools]) => h("section", null, h("h2", null, group), tools.map(([id, code, name, desc]) =>
      h("button", {type: "button", "data-tool": id, "aria-pressed": "false", onclick: () => open(id)},
        h("kbd", null, code), h("span", null, h("b", null, name), h("small", null, desc)))))));

  function open(id, params) {
    if (typeof showView === "function" && $("view-security").hidden) showView("security");
    if (!panes[id]) { panes[id] = BUILD[id](); main.append(panes[id].node); }
    for (const [key, pane] of Object.entries(panes)) pane.node.hidden = key !== id;
    for (const button of nav.querySelectorAll("button[data-tool]")) button.setAttribute("aria-pressed", String(button.dataset.tool === id));
    const changed = current !== id;
    current = id;
    panes[id].show(params);
    if (changed) { motion.enter(panes[id].node); motion.decode(panes[id].node.querySelector(".sec-head h1")); }
  }

  function setThreat(summary) {
    kevSummary = summary;
    const chipNode = $("threat");
    if (!chipNode) return;
    const levels = ["low", "guarded", "elevated", "high"];
    chipNode.hidden = false;
    chipNode.dataset.level = summary.level;
    chipNode.querySelector(".bars").replaceChildren(...levels.map((l, i) => h("i", {class: i <= levels.indexOf(summary.level) ? "on" : ""})));
    chipNode.querySelector("b").textContent = summary.level.toUpperCase();
    chipNode.title = `${summary.added_7d} actively exploited vulnerabilities added to the CISA KEV catalog in the last 7 days (${summary.added_30d} in 30 days). Click for the feed.`;
  }
  $("threat").onclick = () => open("kev");
  call("kev", {query: ""}).then(setThreat).catch(() => { $("threat").hidden = true; });

  return {open, shown() { if (!current) open("audit"); else motion.enter(panes[current].node); },
    tools: TOOLS.flatMap(([group, tools]) => tools.map(([id, code, name, desc]) => ({id, code, name, desc, group}))), get threat() { return kevSummary; }, extractIocs, analyzePassword, md5: s => md5(encoder.encode(s))};
})();
