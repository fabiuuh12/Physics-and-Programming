"use strict";
// Force-directed entity graph drawn on a canvas. No dependencies.
const TYPES = {
  target:   {label: "Target",   color: "#facc15"},
  page:     {label: "Page",     color: "#f59e0b"},
  keyword:  {label: "Keyword",  color: "#4ade80"},
  account:  {label: "Account",  color: "#2dd4bf"},
  email:    {label: "Email",    color: "#60a5fa"},
  domain:   {label: "Domain",   color: "#a78bfa"},
  ticker:   {label: "Ticker",   color: "#f472b6"},
  document: {label: "Document", color: "#e5e7eb"},
  phone:    {label: "Phone",    color: "#94a3b8"},
  ip:       {label: "IP",       color: "#ef4444"},
};

class OrbitGraph {
  constructor(canvas, handlers = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d");
    this.handlers = handlers;
    this.nodes = new Map();
    this.links = [];
    this.linkKeys = new Set();
    this.adjacent = new Map();
    this.hidden = new Set();
    this.view = {x: 0, y: 0, k: 1};
    this.alpha = 0;
    this.selected = null;
    this.hover = null;
    this.autoFit = true;
    this.spider = new Spider({scale: 0.42});
    this.spider.speed = 260;
    this.spiderVisible = false;
    this.lastFrame = 0;
    this.trail = [];
    this.trailTime = 0;
    this.crawling = false;
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
    this.bindPointer();
    const frame = time => { this.tick(); this.draw(time); requestAnimationFrame(frame); };
    requestAnimationFrame(frame);
  }

  resize() {
    const ratio = devicePixelRatio || 1;
    const {width, height} = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const first = !this.width;
    this.width = width; this.height = height;
    this.canvas.width = Math.round(width * ratio);
    this.canvas.height = Math.round(height * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    if (first) { this.view.x = width / 2; this.view.y = height / 2; }
  }

  clear() {
    this.nodes.clear(); this.links = []; this.linkKeys.clear(); this.adjacent.clear();
    this.selected = this.hover = null;
    this.view = {x: this.width / 2, y: this.height / 2, k: 1};
    this.autoFit = true;
    this.spiderVisible = false;
    this.spiderAt = null;
    this.trail = [];
  }

  // Send the spider to a node (the page being fetched). It walks there across the graph.
  crawlTo(id) {
    const node = this.nodes.get(id);
    if (!node) return;
    if (!this.spiderVisible) {
      this.spider.place(node.x, node.y - 40);
      this.spiderVisible = true;
    }
    this.spiderAt = id;
  }

  node(id) { return this.nodes.get(id); }

  upsert(id, props, near) {
    let node = this.nodes.get(id);
    if (!node) {
      const anchor = near && this.nodes.get(near);
      const angle = Math.random() * Math.PI * 2;
      const spread = anchor ? 30 + Math.random() * 30 : 60 * Math.random();
      node = {id, x: (anchor?.x || 0) + Math.cos(angle) * spread, y: (anchor?.y || 0) + Math.sin(angle) * spread,
              vx: 0, vy: 0, degree: 0, born: performance.now()};
      this.nodes.set(id, node);
      this.adjacent.set(id, new Set());
      this.alpha = Math.max(this.alpha, 0.5);
    }
    return Object.assign(node, props);
  }

  link(a, b, relation) {
    if (a === b || !this.nodes.has(a) || !this.nodes.has(b)) return;
    const key = a < b ? a + "\u0000" + b : b + "\u0000" + a;
    if (this.linkKeys.has(key)) return;
    this.linkKeys.add(key);
    this.links.push({source: this.nodes.get(a), target: this.nodes.get(b), relation, born: performance.now(), seed: Math.random()});
    this.adjacent.get(a).add(b); this.adjacent.get(b).add(a);
    this.nodes.get(a).degree++; this.nodes.get(b).degree++;
    this.alpha = Math.max(this.alpha, 0.4);
  }

  neighbors(id) {
    return [...(this.adjacent.get(id) || [])].map(other => {
      const link = this.links.find(l => (l.source.id === id && l.target.id === other) || (l.target.id === id && l.source.id === other));
      return {node: this.nodes.get(other), relation: link?.relation || "linked", outgoing: link?.source.id === id};
    });
  }

  visible(node) { return !this.hidden.has(node.type); }

  radius(node) {
    if (node.type === "target") return 10;
    if (node.type === "page") return 5 + Math.min(5, Math.sqrt(node.degree));
    return 3.5 + Math.min(5, Math.sqrt(node.sources || 1) * 1.6);
  }

  tick() {
    if (this.autoFit && this.nodes.size) {
      const goal = this.fitView();
      for (const key of ["x", "y", "k"]) this.view[key] += (goal[key] - this.view[key]) * 0.08;
    }
    if (this.alpha < 0.004 && !this.dragging) return;
    const nodes = [...this.nodes.values()].filter(n => this.visible(n));
    const alpha = Math.max(this.alpha, this.dragging ? 0.08 : 0);
    // Repulsion between nearby nodes, using a spatial grid.
    const cell = 150, grid = new Map();
    for (const n of nodes) {
      const key = Math.floor(n.x / cell) + "," + Math.floor(n.y / cell);
      (grid.get(key) || grid.set(key, []).get(key)).push(n);
    }
    for (const n of nodes) {
      const cx = Math.floor(n.x / cell), cy = Math.floor(n.y / cell);
      for (let i = -1; i <= 1; i++) for (let j = -1; j <= 1; j++) {
        for (const m of grid.get((cx + i) + "," + (cy + j)) || []) {
          if (m === n) continue;
          let dx = n.x - m.x, dy = n.y - m.y, d2 = dx * dx + dy * dy;
          if (d2 > cell * cell) continue;
          if (d2 < 1) { dx = Math.random() - 0.5; dy = Math.random() - 0.5; d2 = 1; }
          const push = (n.type === "page" || n.type === "target" ? 260 : 120) * alpha / d2;
          n.vx += dx * push; n.vy += dy * push;
        }
      }
    }
    // Springs along links.
    for (const {source: s, target: t} of this.links) {
      if (!this.visible(s) || !this.visible(t)) continue;
      const rest = (s.type === "page" || s.type === "target") && (t.type === "page" || t.type === "target") ? 90 : 46;
      const dx = t.x + t.vx - s.x - s.vx, dy = t.y + t.vy - s.y - s.vy;
      const d = Math.hypot(dx, dy) || 1;
      const pull = (d - rest) / d * alpha / Math.min(s.degree, t.degree);
      const bias = s.degree / (s.degree + t.degree);
      t.vx -= dx * pull * bias; t.vy -= dy * pull * bias;
      s.vx += dx * pull * (1 - bias); s.vy += dy * pull * (1 - bias);
    }
    for (const n of nodes) {
      n.vx -= n.x * 0.012 * alpha; n.vy -= n.y * 0.012 * alpha;
      if (n.fx !== undefined) { n.x = n.fx; n.y = n.fy; n.vx = n.vy = 0; continue; }
      n.vx *= 0.6; n.vy *= 0.6;
      n.x += n.vx; n.y += n.vy;
    }
    this.alpha += (0 - this.alpha) * 0.02;
  }

  toScreen(n) { return [n.x * this.view.k + this.view.x, n.y * this.view.k + this.view.y]; }
  toWorld(x, y) { return [(x - this.view.x) / this.view.k, (y - this.view.y) / this.view.k]; }

  draw(time) {
    const {ctx, width, height} = this;
    if (!width) return;
    const dt = Math.min(0.05, (time - (this.lastFrame || time)) / 1000);
    this.lastFrame = time;
    const motion = !this.reduced;
    ctx.clearRect(0, 0, width, height);
    this.drawBackdrop(time);
    const focus = this.selected ? this.adjacent.get(this.selected) : null;
    const lit = node => !focus || node.id === this.selected || focus.has(node.id);
    const k = this.view.k, line = 1 / k;
    ctx.save();
    ctx.translate(this.view.x, this.view.y);
    ctx.scale(k, k);
    this.drawRadar(time);

    // Links
    for (const l of this.links) {
      const {source: s, target: t} = l;
      if (!this.visible(s) || !this.visible(t)) continue;
      const hot = this.selected && (s.id === this.selected || t.id === this.selected);
      const structural = this.isPage(s) && this.isPage(t);
      const grow = motion ? Math.min(1, (time - (l.born || 0)) / 500) : 1;
      const ex = s.x + (t.x - s.x) * grow, ey = s.y + (t.y - s.y) * grow;
      if (hot) {
        ctx.strokeStyle = "rgba(74,222,128,.9)"; ctx.shadowColor = "rgba(74,222,128,.8)"; ctx.shadowBlur = 8;
        ctx.lineWidth = 1.5 * line;
      } else {
        ctx.shadowBlur = 0;
        ctx.strokeStyle = focus ? "rgba(70,84,100,.10)" : structural ? "rgba(140,170,190,.42)" : "rgba(95,110,130,.20)";
        ctx.lineWidth = (structural ? 1.2 : 0.7) * line;
      }
      ctx.beginPath(); ctx.moveTo(s.x, s.y); ctx.lineTo(ex, ey); ctx.stroke();
    }
    ctx.shadowBlur = 0;

    // Data packets flowing along page links while crawling, and along the selected node's links.
    if (motion) {
      for (const l of this.links) {
        const {source: s, target: t} = l;
        if (!this.visible(s) || !this.visible(t)) continue;
        const hot = this.selected && (s.id === this.selected || t.id === this.selected);
        const structural = this.isPage(s) && this.isPage(t);
        if (!hot && !(structural && this.crawling)) continue;
        const speed = hot ? 0.55 : 0.35;
        const phase = ((time / 1000) * speed + (l.seed || 0)) % 1;
        const from = hot && t.id === this.selected ? t : s, to = from === s ? t : s;
        const px = from.x + (to.x - from.x) * phase, py = from.y + (to.y - from.y) * phase;
        ctx.fillStyle = hot ? "#bbf7d0" : "rgba(250,204,21,.9)";
        ctx.shadowColor = hot ? "#4ade80" : "#facc15"; ctx.shadowBlur = 8;
        ctx.beginPath(); ctx.arc(px, py, (hot ? 1.8 : 1.6) * line * Math.max(1, k * 0.8), 0, Math.PI * 2); ctx.fill();
      }
      ctx.shadowBlur = 0;
    }

    // Spider silk trail
    if (this.spiderVisible && this.trail.length > 1) {
      ctx.lineWidth = 1 * line;
      for (let i = 1; i < this.trail.length; i++) {
        const a = this.trail[i - 1], b = this.trail[i];
        ctx.strokeStyle = `rgba(200,255,225,${0.35 * i / this.trail.length})`;
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
      }
    }

    // Nodes
    for (const n of this.nodes.values()) {
      if (!this.visible(n)) continue;
      const age = motion ? (time - (n.born || 0)) / 1000 : 9;
      const pop = age >= 0.5 ? 1 : this.easeOutBack(Math.max(0, age / 0.5));
      const r = this.radius(n) * pop, color = TYPES[n.type]?.color || "#ccc";
      ctx.globalAlpha = lit(n) ? 1 : 0.18;
      if (age < 0.8 && motion) {
        // Spawn burst
        const q = age / 0.8;
        ctx.strokeStyle = color; ctx.globalAlpha *= (1 - q) * 0.9; ctx.lineWidth = 1.5 * line;
        ctx.beginPath(); ctx.arc(n.x, n.y, this.radius(n) + q * 22, 0, Math.PI * 2); ctx.stroke();
        ctx.globalAlpha = lit(n) ? 1 : 0.18;
      }
      if (n.pulse && motion) {
        for (const shift of [0, 0.5]) {
          const phase = ((time / 1300) + shift) % 1;
          ctx.strokeStyle = `rgba(74,222,128,${0.9 * (1 - phase)})`;
          ctx.lineWidth = 2 * line;
          ctx.beginPath(); ctx.arc(n.x, n.y, r + 4 + phase * 26, 0, Math.PI * 2); ctx.stroke();
        }
      }
      // Halo
      const page = this.isPage(n);
      if (page || n.id === this.selected) {
        ctx.shadowColor = color; ctx.shadowBlur = (n.type === "target" ? 26 : 14) * Math.min(1.5, k);
      } else {
        ctx.fillStyle = color; ctx.globalAlpha *= 0.14;
        ctx.beginPath(); ctx.arc(n.x, n.y, r * 2.1, 0, Math.PI * 2); ctx.fill();
        ctx.globalAlpha = lit(n) ? 1 : 0.18;
      }
      ctx.beginPath(); ctx.arc(n.x, n.y, r, 0, Math.PI * 2);
      if (n.type === "page" && n.status === "queued") {
        ctx.shadowBlur = 0;
        ctx.fillStyle = "#0b0f14"; ctx.fill();
        ctx.setLineDash([2 * line, 2 * line]);
        ctx.strokeStyle = color; ctx.lineWidth = 1.4 * line; ctx.stroke();
        ctx.setLineDash([]);
      } else {
        const g = ctx.createRadialGradient(n.x - r * 0.35, n.y - r * 0.4, r * 0.1, n.x, n.y, r);
        g.addColorStop(0, "#ffffff");
        g.addColorStop(0.25, n.type === "page" && n.failed ? "#8a7458" : color);
        g.addColorStop(1, n.type === "page" && n.failed ? "#3b3125" : this.shade(color));
        ctx.fillStyle = g; ctx.fill();
      }
      ctx.shadowBlur = 0;
      if (n.type === "target") {
        ctx.strokeStyle = "rgba(250,204,21,.9)"; ctx.lineWidth = 1.6 * line;
        ctx.beginPath(); ctx.arc(n.x, n.y, r + 5, 0, Math.PI * 2); ctx.stroke();
        const spin = motion ? time / 2400 : 0;
        ctx.strokeStyle = "rgba(250,204,21,.55)";
        for (let i = 0; i < 12; i++) {
          const a = spin + i * Math.PI / 6;
          ctx.beginPath(); ctx.moveTo(n.x + Math.cos(a) * (r + 9), n.y + Math.sin(a) * (r + 9));
          ctx.lineTo(n.x + Math.cos(a) * (r + 12), n.y + Math.sin(a) * (r + 12)); ctx.stroke();
        }
      }
      if (n.match) {
        ctx.strokeStyle = "#4ade80"; ctx.lineWidth = 1.8 * line;
        ctx.beginPath(); ctx.arc(n.x, n.y, r + 2.8, 0, Math.PI * 2); ctx.stroke();
      }
      if (n.id === this.selected || n.id === this.hover) {
        ctx.strokeStyle = n.id === this.selected ? "#ffffff" : "rgba(255,255,255,.6)";
        ctx.lineWidth = 1.3 * line;
        ctx.setLineDash([4 * line, 3 * line]);
        ctx.lineDashOffset = motion ? -time / 60 * line : 0;
        ctx.beginPath(); ctx.arc(n.x, n.y, r + (n.match ? 6.5 : 5), 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
    ctx.globalAlpha = 1;

    // Spider
    if (this.spiderVisible) {
      const goal = this.nodes.get(this.spiderAt);
      if (goal) {
        // Stand just above the node; travel faster across long distances so it keeps up with the crawl.
        const gx = goal.x, gy = goal.y - this.radius(goal) - 6;
        const far = Math.hypot(gx - this.spider.x, gy - this.spider.y);
        this.spider.speed = Math.max(220, far * 1.6);
        if (far > 2) this.spider.walkTo(gx, gy);
      }
      this.spider.scale = Math.max(0.3, Math.min(0.9, 0.5 / Math.sqrt(k)));
      if (motion) this.spider.update(dt); else if (goal) this.spider.place(goal.x, goal.y - 14);
      if (time - this.trailTime > 50) {
        this.trailTime = time;
        const last = this.trail.at(-1);
        if (!last || Math.hypot(last.x - this.spider.x, last.y - this.spider.y) > 2) this.trail.push({x: this.spider.x, y: this.spider.y});
        if (this.trail.length > 40) this.trail.shift();
      }
      this.spider.draw(ctx);
    }
    ctx.restore();
    this.drawLabels(focus);
  }

  isPage(n) { return n.type === "page" || n.type === "target"; }

  easeOutBack(t) { const c = 1.9; return 1 + (c + 1) * (t - 1) ** 3 + c * (t - 1) ** 2; }

  shade(hex) {
    const v = parseInt(hex.slice(1), 16);
    const f = c => Math.round(c * 0.45).toString(16).padStart(2, "0");
    return "#" + f(v >> 16) + f((v >> 8) & 255) + f(v & 255);
  }

  drawBackdrop(time) {
    const {ctx, width, height} = this;
    // Screen-space dot grid that pans with the view.
    const step = 34 * Math.max(0.6, Math.min(1.6, this.view.k));
    const ox = ((this.view.x % step) + step) % step, oy = ((this.view.y % step) + step) % step;
    ctx.fillStyle = "rgba(120,150,170,.10)";
    for (let x = ox; x < width; x += step) for (let y = oy; y < height; y += step) ctx.fillRect(x, y, 1.2, 1.2);
    const glow = ctx.createRadialGradient(width / 2, height * 0.45, 0, width / 2, height * 0.45, Math.max(width, height) * 0.7);
    glow.addColorStop(0, this.crawling ? "rgba(74,222,128,.07)" : "rgba(74,222,128,.04)");
    glow.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = glow; ctx.fillRect(0, 0, width, height);
  }

  drawRadar(time) {
    const root = [...this.nodes.values()].find(n => n.type === "target");
    if (!root) return;
    const {ctx} = this, line = 1 / this.view.k;
    ctx.lineWidth = line;
    for (let i = 1; i <= 4; i++) {
      ctx.strokeStyle = `rgba(74,222,128,${0.07 - i * 0.01})`;
      ctx.setLineDash(i % 2 ? [] : [3 * line, 6 * line]);
      ctx.beginPath(); ctx.arc(root.x, root.y, i * 110, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.setLineDash([]);
    if (this.crawling && !this.reduced && ctx.createConicGradient) {
      const a = (time / 1000) * 1.4;
      const sweep = ctx.createConicGradient(a, root.x, root.y);
      sweep.addColorStop(0, "rgba(74,222,128,.16)");
      sweep.addColorStop(0.09, "rgba(74,222,128,0)");
      sweep.addColorStop(1, "rgba(74,222,128,0)");
      ctx.fillStyle = sweep;
      ctx.beginPath(); ctx.arc(root.x, root.y, 440, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "rgba(74,222,128,.35)";
      ctx.beginPath(); ctx.moveTo(root.x, root.y); ctx.lineTo(root.x + Math.cos(a) * 440, root.y + Math.sin(a) * 440); ctx.stroke();
    }
  }

  drawLabels(focus) {
    const {ctx, width, height} = this;
    ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.textAlign = "center";
    let labelled = 0;
    for (const n of this.nodes.values()) {
      if (!this.visible(n)) continue;
      const important = n.type === "target" || n.id === this.selected || n.id === this.hover;
      const near = focus && focus.has(n.id) && (focus.size <= 14 || this.isPage(n)) && labelled < 24;
      const zoomed = this.view.k > 1.7 && (n.type === "page" || n.type === "keyword");
      if (!important && !near && !zoomed) continue;
      labelled++;
      const [x, y] = this.toScreen(n);
      if (x < -100 || y < -20 || x > width + 100 || y > height + 20) continue;
      const label = n.label || n.id;
      const text = label.length > 34 ? label.slice(0, 33) + "…" : label;
      const offset = this.radius(n) * this.view.k + 15;
      const w = ctx.measureText(text).width;
      ctx.fillStyle = "rgba(8,12,16,.88)";
      ctx.strokeStyle = (TYPES[n.type]?.color || "#888") + (important ? "aa" : "55");
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.roundRect(x - w / 2 - 6, y + offset - 11, w + 12, 16, 4); ctx.fill(); ctx.stroke();
      ctx.fillStyle = important ? "#f4f7fb" : "#c0cbd8";
      ctx.fillText(text, x, y + offset + 1);
    }
  }

  pick(x, y) {
    let best = null, bestD = Infinity;
    for (const n of this.nodes.values()) {
      if (!this.visible(n)) continue;
      const [sx, sy] = this.toScreen(n);
      const d = Math.hypot(sx - x, sy - y);
      if (d < Math.max(8, this.radius(n) * this.view.k + 5) && d < bestD) { best = n; bestD = d; }
    }
    return best;
  }

  bindPointer() {
    const c = this.canvas;
    let start = null;
    const point = e => { const r = c.getBoundingClientRect(); return [e.clientX - r.left, e.clientY - r.top]; };
    c.addEventListener("pointerdown", e => {
      const [x, y] = point(e);
      const node = this.pick(x, y);
      start = {x, y, node, view: {...this.view}, moved: false};
      if (!node) this.autoFit = false;
      c.setPointerCapture(e.pointerId);
      if (node) { this.dragging = node; node.fx = node.x; node.fy = node.y; }
    });
    c.addEventListener("pointermove", e => {
      const [x, y] = point(e);
      if (!start) {
        const node = this.pick(x, y);
        if ((node?.id || null) !== this.hover) {
          this.hover = node?.id || null;
          c.style.cursor = node ? "pointer" : "grab";
          this.handlers.onHover?.(node, x, y);
        } else if (node) this.handlers.onHover?.(node, x, y);
        return;
      }
      if (Math.hypot(x - start.x, y - start.y) > 3) start.moved = true;
      if (start.node) {
        [start.node.fx, start.node.fy] = this.toWorld(x, y);
        this.alpha = Math.max(this.alpha, 0.15);
      } else {
        this.view.x = start.view.x + x - start.x;
        this.view.y = start.view.y + y - start.y;
        c.style.cursor = "grabbing";
      }
    });
    const end = () => {
      if (!start) return;
      if (start.node) { delete start.node.fx; delete start.node.fy; }
      if (!start.moved) this.select(start.node?.id || null, true);
      this.dragging = null; start = null;
      c.style.cursor = "grab";
    };
    c.addEventListener("pointerup", end);
    c.addEventListener("pointercancel", end);
    c.addEventListener("pointerleave", () => { if (!start) { this.hover = null; this.handlers.onHover?.(null); } });
    c.addEventListener("wheel", e => {
      e.preventDefault();
      this.autoFit = false;
      const [x, y] = point(e);
      this.zoomAt(Math.exp(-e.deltaY * 0.0015), x, y);
    }, {passive: false});
  }

  zoomAt(factor, x = this.width / 2, y = this.height / 2) {
    this.autoFit = false;
    const k = Math.min(6, Math.max(0.15, this.view.k * factor));
    const [wx, wy] = this.toWorld(x, y);
    this.view.k = k;
    this.view.x = x - wx * k;
    this.view.y = y - wy * k;
  }

  fitView() {
    const shown = [...this.nodes.values()].filter(n => this.visible(n));
    if (!shown.length || !this.width) return {x: this.width / 2, y: this.height / 2, k: 1};
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const n of shown) { x0 = Math.min(x0, n.x); x1 = Math.max(x1, n.x); y0 = Math.min(y0, n.y); y1 = Math.max(y1, n.y); }
    // Leave room for the stats bar on top and the legend below.
    const k = Math.min(1.8, 0.86 * Math.min(this.width / (x1 - x0 + 80), (this.height - 150) / (y1 - y0 + 80)));
    return {k, x: this.width / 2 - (x0 + x1) / 2 * k, y: this.height / 2 + 5 - (y0 + y1) / 2 * k};
  }

  recenter() {
    this.autoFit = true;
  }

  focusOn(id) {
    const n = this.nodes.get(id);
    if (!n) return;
    this.autoFit = false;
    this.view.x = this.width / 2 - n.x * this.view.k;
    this.view.y = this.height / 2 - n.y * this.view.k;
  }

  select(id, fromCanvas = false) {
    this.selected = id && this.nodes.has(id) ? id : null;
    this.handlers.onSelect?.(this.selected ? this.nodes.get(this.selected) : null, fromCanvas);
  }
}
