"use strict";
// Shared motion for the ORBIT console: numbers that count up, headings that decode, staggered entrances,
// card tilt, view transitions, notifications and the command palette (Ctrl/⌘ K).
// Everything here is driven by events (a view opening, a value changing, a scan finishing), never by idle loops,
// and it all stands still when the operating system asks for reduced motion.
const motion = (() => {
  const calm = matchMedia("(prefers-reduced-motion: reduce)");
  const still = () => calm.matches;
  const ease = t => 1 - (1 - t) ** 3;

  function h(tag, props, ...kids) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (key === "class") node.className = value;
      else if (key.startsWith("on")) node[key] = value;
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const kid of kids.flat(Infinity)) if (kid !== null && kid !== undefined && kid !== false) node.append(kid instanceof Node ? kid : String(kid));
    return node;
  }

  // ------------------------------------------------------------ count-up numbers
  // count(el, 120) rolls the number shown in el from its current value to 120. Calls while it is still rolling
  // retarget smoothly from wherever it has got to, so a value updated every frame still reads as one motion.
  const rolling = new WeakMap();
  const plain = n => Math.round(n).toLocaleString();
  function count(el, to, format = plain, duration = 650) {
    if (!el) return;
    const state = rolling.get(el);
    const from = state ? state.shown : 0;
    if (still() || !el.isConnected) { el.textContent = format(to); rolling.set(el, {shown: to, to}); return; }
    if (state && state.to === to) return;
    const next = {shown: from, to, start: performance.now(), from};
    rolling.set(el, next);
    if (to > from) { el.classList.remove("m-bump"); void el.offsetWidth; el.classList.add("m-bump"); }
    const tick = now => {
      if (rolling.get(el) !== next) return;
      const t = Math.min(1, (now - next.start) / duration);
      next.shown = next.from + (to - next.from) * ease(t);
      el.textContent = format(t === 1 ? to : next.shown);
      if (t < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------ decoding headings
  const GLYPHS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789#$%&@<>/\\[]{}*+=";
  function decode(el, duration = 620) {
    if (!el || still()) return;
    const text = el.dataset.final || el.textContent;
    el.dataset.final = text;
    const start = performance.now();
    const order = [...text].map((_, i) => (i / text.length) * 0.65 + Math.random() * 0.35);
    cancelAnimationFrame(el._decode);
    const tick = now => {
      const t = Math.min(1, (now - start) / duration);
      el.textContent = [...text].map((ch, i) => ch === " " || t >= order[i] ? ch : GLYPHS[(Math.random() * GLYPHS.length) | 0]).join("");
      if (t < 1) el._decode = requestAnimationFrame(tick);
      else el.textContent = text;
    };
    el._decode = requestAnimationFrame(tick);
  }

  // ------------------------------------------------------------ staggered entrances
  const ENTER = ".mpanel, .spanel, .sec-head, .sec-form, .toolbar, .fp-card, .fp-dash, .stat, .card, .board, .table-wrap, .sec-title, .sec-nav section";
  function enter(root) {
    if (!root || still()) return;
    const all = [...root.querySelectorAll(ENTER)].filter(n => n.offsetParent !== null);
    // Animate only the outermost matches, so nested panels don't move twice.
    const items = all.filter(n => !all.some(o => o !== n && o.contains(n))).slice(0, 40);
    for (const n of items) n.classList.remove("m-enter");
    void root.offsetWidth;
    items.forEach((n, i) => {
      n.style.setProperty("--i", i);
      n.classList.add("m-enter");
      const done = event => { if (event.target === n) { n.classList.remove("m-enter"); n.removeEventListener("animationend", done); } };
      n.addEventListener("animationend", done);
    });
  }

  // ------------------------------------------------------------ card tilt and spotlight
  const TILT = ".fp-acct, .card:not(.loading), .fp-card, .stat, .tile, .spanel.tiltable";
  let tilted = null;
  function untilt(node) { if (node) { node.classList.remove("m-tilt"); node.style.removeProperty("--rx"); node.style.removeProperty("--ry"); } }
  document.addEventListener("pointermove", event => {
    if (still() || event.pointerType === "touch") return;
    const node = event.target.closest?.(TILT);
    if (node !== tilted) { untilt(tilted); tilted = node; }
    if (!node) return;
    const r = node.getBoundingClientRect();
    const x = (event.clientX - r.left) / r.width, y = (event.clientY - r.top) / r.height;
    const strength = Math.min(1, 260 / Math.max(r.width, r.height));   // big panels tilt less
    node.style.setProperty("--mx", (x * 100).toFixed(1) + "%");
    node.style.setProperty("--my", (y * 100).toFixed(1) + "%");
    node.style.setProperty("--rx", ((0.5 - y) * 7 * strength).toFixed(2) + "deg");
    node.style.setProperty("--ry", ((x - 0.5) * 9 * strength).toFixed(2) + "deg");
    node.classList.add("m-tilt");
  }, {passive: true});
  document.addEventListener("pointerleave", () => { untilt(tilted); tilted = null; });

  // ------------------------------------------------------------ view transitions
  // swap(update, direction) runs a DOM change as a view transition: the old view lifts away, the new one rises in.
  const canTransition = typeof document.startViewTransition === "function";
  document.documentElement.classList.toggle("vt", canTransition);
  function swap(update, direction = 1) {
    if (!canTransition || still() || document.hidden) { update(); return; }
    document.documentElement.dataset.dir = direction >= 0 ? "down" : "up";
    try { document.startViewTransition(update); } catch { update(); }
  }

  // ------------------------------------------------------------ notifications
  const shelf = h("div", {class: "m-toasts", role: "status", "aria-live": "polite"});
  document.body.append(shelf);
  const ICONS = {ok: "✓", warn: "!", bad: "✕", info: "i"};
  // notify({title, body, tone: "ok"|"warn"|"bad"|"info", action: {label, run}, timeout})
  function notify({title, body = "", tone = "info", action = null, timeout = 7000, accent = null}) {
    const bar = h("i", {class: "m-toast-life"});
    const close = h("button", {type: "button", class: "m-toast-x", "aria-label": "Dismiss"}, "×");
    const toast = h("article", {class: "m-toast " + tone},
      h("span", {class: "m-toast-ico"}, ICONS[tone] || "i"),
      h("div", {class: "m-toast-body"}, h("b", null, title), body ? h("p", null, body) : null,
        action ? h("button", {type: "button", class: "mini", onclick: () => { action.run(); dismiss(); }}, action.label) : null),
      close, bar);
    if (accent && (tone === "ok" || tone === "info")) toast.style.setProperty("--tc", accent);   // warnings and failures keep their colour
    shelf.append(toast);
    while (shelf.children.length > 4) shelf.firstChild.remove();
    let left = timeout, last = performance.now(), paused = false, gone = false;
    bar.style.animationDuration = timeout + "ms";
    function dismiss() {
      if (gone) return; gone = true;
      toast.classList.add("out");
      const remove = () => toast.remove();
      if (still()) remove(); else { toast.addEventListener("animationend", remove, {once: true}); setTimeout(remove, 600); }
    }
    close.onclick = dismiss;
    toast.onpointerenter = () => { paused = true; left -= performance.now() - last; toast.classList.add("hold"); };
    toast.onpointerleave = () => { paused = false; last = performance.now(); toast.classList.remove("hold"); wait(); };
    function wait() { setTimeout(() => { if (gone || paused) return; if (performance.now() - last >= left - 20) dismiss(); else wait(); }, Math.max(50, left - (performance.now() - last))); }
    if (timeout) wait();
    return dismiss;
  }

  // ------------------------------------------------------------ command palette
  // Commands: {id, title, hint, group, keywords, run(arg)}. A command with `takes` accepts the rest of the line
  // as an argument: "audit example.com" or "footprint jane_doe".
  const commands = [];
  function register(list) { for (const c of list) { const i = commands.findIndex(o => o.id === c.id); if (i >= 0) commands[i] = c; else commands.push(c); } }

  const field = h("input", {class: "m-pal-input", placeholder: "Type a command, a tool or a view…  e.g. audit example.com", spellcheck: "false", autocomplete: "off", "aria-label": "Command"});
  const list = h("ol", {class: "m-pal-list", role: "listbox"});
  const foot = h("div", {class: "m-pal-foot"}, h("span", null, h("kbd", null, "↑"), h("kbd", null, "↓"), " move"), h("span", null, h("kbd", null, "↵"), " run"), h("span", null, h("kbd", null, "esc"), " close"));
  const palette = h("div", {class: "m-pal", hidden: true, role: "dialog", "aria-label": "Command palette"},
    h("div", {class: "m-pal-box"}, h("div", {class: "m-pal-head"}, h("span", {class: "m-pal-prompt"}, "›"), field), list, foot));
  document.body.append(palette);
  palette.onpointerdown = event => { if (event.target === palette) closePalette(); };
  let matches = [], active = 0, opener = null;

  function score(c, words) {
    const hay = (c.title + " " + (c.keywords || "") + " " + (c.group || "")).toLowerCase();
    let total = 0;
    for (const w of words) {
      if (!w) continue;
      const at = hay.indexOf(w);
      if (at >= 0) { total += at === 0 || hay[at - 1] === " " ? 30 : 12; continue; }
      let j = 0;   // subsequence, for typos like "wybck"
      for (const ch of hay) if (ch === w[j]) j++;
      if (j < w.length) return -1;
      total += 3;
    }
    return total;
  }
  function filter() {
    const raw = field.value.trim();
    const [head, ...rest] = raw.split(/\s+/);
    const arg = rest.join(" ");
    const out = [];
    for (const c of commands) {
      if (!raw) { out.push({c, s: c.pinned ? 2 : 1, arg: ""}); continue; }
      // "audit example.com": a command that takes an argument matched by its first word
      if (c.takes && arg && score(c, [head.toLowerCase()]) > 0) { out.push({c, s: 100 + score(c, [head.toLowerCase()]), arg}); continue; }
      const s = score(c, raw.toLowerCase().split(/\s+/));
      if (s >= 0) out.push({c, s, arg: ""});
    }
    matches = out.sort((a, b) => b.s - a.s).slice(0, 9);
    active = 0;
    paint();
  }
  function paint() {
    list.replaceChildren(...matches.map((m, i) => h("li", {role: "option", "aria-selected": String(i === active), onpointermove: () => { if (active !== i) { active = i; paint(); } }, onclick: () => runMatch(i)},
      h("span", {class: "m-pal-ico", style: m.c.color ? `--c:${m.c.color}` : null}, m.c.icon || "›"),
      h("span", {class: "m-pal-text"}, h("b", null, m.c.title, m.arg ? h("em", null, " " + m.arg) : null), h("small", null, m.arg ? m.c.takes : m.c.hint || "")),
      h("span", {class: "m-pal-group"}, m.c.group || ""))));
    if (!matches.length) list.replaceChildren(h("li", {class: "m-pal-none"}, "No matching command"));
  }
  function runMatch(i) {
    const m = matches[i]; if (!m) return;
    closePalette();
    m.c.run(m.arg);
  }
  function openPalette() {
    opener = document.activeElement;
    palette.hidden = false;
    palette.classList.remove("out");
    field.value = ""; filter(); field.focus();
  }
  function closePalette() {
    if (palette.hidden) return;
    const hide = () => { palette.hidden = true; palette.classList.remove("out"); };
    if (still()) hide(); else { palette.classList.add("out"); setTimeout(hide, 160); }
    if (opener?.isConnected && opener !== document.body) opener.focus?.();
  }
  field.oninput = filter;
  field.onkeydown = event => {
    if (event.key === "ArrowDown") { event.preventDefault(); active = (active + 1) % Math.max(1, matches.length); paint(); }
    else if (event.key === "ArrowUp") { event.preventDefault(); active = (active - 1 + matches.length) % Math.max(1, matches.length); paint(); }
    else if (event.key === "Enter") { event.preventDefault(); runMatch(active); }
    else if (event.key === "Escape") { event.preventDefault(); closePalette(); }
    else if (event.key === "Tab" && matches[active]?.c.takes) { event.preventDefault(); field.value = matches[active].c.word + " "; filter(); }
  };
  document.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") { event.preventDefault(); palette.hidden ? openPalette() : closePalette(); }
  });

  return {count, decode, enter, swap, notify, register, openPalette, get still() { return still(); }};
})();
