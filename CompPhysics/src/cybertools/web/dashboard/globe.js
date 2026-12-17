"use strict";
// WebGL Earth: an orthographic globe shaded with the real sun position (day/night terminator),
// an atmosphere rim and a graticule. A 2D overlay draws stars, server markers, great-circle arcs
// and the crawler "satellite" in orbit.

const GLOBE_VERT = `#version 300 es
in vec2 pos; void main(){ gl_Position = vec4(pos, 0.0, 1.0); }`;

const GLOBE_FRAG = `#version 300 es
precision highp float;
uniform vec2 center; uniform float radius; uniform float lon0; uniform float lat0;
uniform sampler2D tex; uniform vec3 sun; uniform float time;
out vec4 color;
const float PI = 3.14159265359;
mat3 ry(float a){ float c=cos(a), s=sin(a); return mat3(c,0.,-s, 0.,1.,0., s,0.,c); }
mat3 rx(float a){ float c=cos(a), s=sin(a); return mat3(1.,0.,0., 0.,c,s, 0.,-s,c); }
void main(){
  vec2 p = (gl_FragCoord.xy - center) / radius;
  float r2 = dot(p, p);
  if (r2 > 1.0) {
    float d = sqrt(r2) - 1.0;
    float glow = exp(-d * 9.0) * 0.85 + exp(-d * 30.0) * 0.6;
    color = vec4(vec3(0.22, 1.0, 0.58) * glow, glow);
    return;
  }
  float z = sqrt(1.0 - r2);
  vec3 n = vec3(p, z);
  vec3 w = ry(lon0) * rx(-lat0) * n;          // view -> world
  float lat = asin(clamp(w.y, -1.0, 1.0));
  float lon = atan(w.x, w.z);
  vec2 uv = vec2(lon / (2.0 * PI) + 0.5, 0.5 - lat / PI);
  vec2 uv2 = vec2(fract(uv.x + 0.5), uv.y);   // seam-free derivatives
  vec2 dx = dFdx(uv), dy = dFdy(uv), dx2 = dFdx(uv2), dy2 = dFdy(uv2);
  if (abs(dx2.x) < abs(dx.x)) dx = dx2; if (abs(dy2.x) < abs(dy.x)) dy = dy2;
  vec3 base = textureGrad(tex, uv, dx, dy).rgb;
  float ocean = smoothstep(0.05, 0.25, base.b - max(base.r, base.g));
  base = mix(vec3(dot(base, vec3(0.3, 0.59, 0.11))), base, 0.3) * vec3(0.82, 1.05, 0.88);  // muted tactical tint
  float light = dot(w, sun);
  float day = smoothstep(-0.12, 0.18, light);
  vec3 night = base * vec3(0.26, 0.42, 0.32) + vec3(0.01, 0.04, 0.02);
  vec3 lit = base * (0.55 + 0.75 * max(light, 0.0));
  vec3 viewSun = rx(lat0) * ry(-lon0) * sun;
  vec3 h = normalize(viewSun + vec3(0.0, 0.0, 1.0));
  lit += vec3(0.55, 1.0, 0.75) * pow(max(dot(n, h), 0.0), 90.0) * ocean * 0.35;
  vec3 col = mix(night, lit, day);
  // graticule
  float gx = abs(fract(lon / (PI / 12.0)) - 0.5), gy = abs(fract(lat / (PI / 12.0)) - 0.5);
  float grid = (1.0 - smoothstep(0.0, 0.012 / max(z, 0.15), 0.5 - gx)) + (1.0 - smoothstep(0.0, 0.012 / max(z, 0.15), 0.5 - gy));
  col += vec3(0.15, 0.9, 0.5) * clamp(grid, 0.0, 1.0) * 0.16;
  // terminator glow and atmosphere rim
  col += vec3(1.0, 0.45, 0.15) * exp(-abs(light) * 18.0) * 0.12;
  float fres = pow(1.0 - z, 2.5);
  col = mix(col, vec3(0.3, 1.0, 0.6), fres * 0.75);
  color = vec4(col, 1.0);
}`;

class OrbitGlobe {
  constructor(host) {
    this.host = host;
    this.gl3 = document.createElement("canvas");
    this.overlay = document.createElement("canvas");
    this.gl3.className = "globe-gl"; this.overlay.className = "globe-overlay";
    host.append(this.gl3, this.overlay);
    this.ctx = this.overlay.getContext("2d");
    this.view = {lon: -40 * Math.PI / 180, lat: 18 * Math.PI / 180, zoom: 1};
    this.goal = null;
    this.spin = true;
    this.points = [];       // {lat, lon, label, kind, info}
    this.arcs = [];         // {from: point, to: point}
    this.target = null;
    this.hover = null;
    this.reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.stars = Array.from({length: 220}, () => ({x: Math.random(), y: Math.random(), r: Math.random() * 1.2 + 0.2, p: Math.random() * 6}));
    this.orbit = {inc: 51.6 * Math.PI / 180, node: 0.3, phase: 0, alt: 0.32};
    this.groundTrack = [];
    this.initGL();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(host);
    this.bind();
    const frame = t => { this.frame(t); requestAnimationFrame(frame); };
    requestAnimationFrame(frame);
  }

  initGL() {
    const gl = this.gl = this.gl3.getContext("webgl2", {premultipliedAlpha: true, antialias: true});
    if (!gl) return;
    const shader = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) console.error(gl.getShaderInfoLog(s)); return s; };
    const prog = this.prog = gl.createProgram();
    gl.attachShader(prog, shader(gl.VERTEX_SHADER, GLOBE_VERT));
    gl.attachShader(prog, shader(gl.FRAGMENT_SHADER, GLOBE_FRAG));
    gl.linkProgram(prog);
    gl.useProgram(prog);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, "pos");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
    this.u = Object.fromEntries(["center", "radius", "lon0", "lat0", "tex", "sun", "time"].map(n => [n, gl.getUniformLocation(prog, n)]));
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([10, 30, 70, 255]));
    const img = new Image();
    img.onload = () => {
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
      const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
      if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
      this.textureReady = true;
    };
    img.src = "/earth.jpg";
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }

  resize() {
    const r = this.host.getBoundingClientRect();
    if (!r.width || !r.height) return;
    const ratio = Math.min(2, devicePixelRatio || 1);
    this.width = r.width; this.height = r.height; this.ratio = ratio;
    for (const c of [this.gl3, this.overlay]) { c.width = Math.round(r.width * ratio); c.height = Math.round(r.height * ratio); }
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.gl?.viewport(0, 0, this.gl3.width, this.gl3.height);
  }

  get radius() { return Math.min(this.width, this.height) * 0.36 * this.view.zoom; }

  // Sub-solar point from the current UTC time (simple almanac, accurate to about a degree).
  sunVector(now = new Date()) {
    const start = Date.UTC(now.getUTCFullYear(), 0, 0);
    const day = (now - start) / 864e5;
    const decl = -23.44 * Math.cos(2 * Math.PI / 365 * (day + 10)) * Math.PI / 180;
    const hours = now.getUTCHours() + now.getUTCMinutes() / 60 + now.getUTCSeconds() / 3600;
    const lon = -(hours - 12) * 15 * Math.PI / 180;
    return this.world(decl, lon);
  }

  world(lat, lon) { return [Math.cos(lat) * Math.sin(lon), Math.sin(lat), Math.cos(lat) * Math.cos(lon)]; }

  // world -> view: Rx(lat0) * Ry(-lon0)
  toView([x, y, z]) {
    const a = -this.view.lon, c = Math.cos(a), s = Math.sin(a);
    const x1 = x * c + z * s, z1 = -x * s + z * c;
    const b = this.view.lat, cb = Math.cos(b), sb = Math.sin(b);
    return [x1, y * cb - z1 * sb, y * sb + z1 * cb];
  }

  project(v, lift = 1) {
    const [x, y, z] = this.toView(v);
    const R = this.radius * lift;
    const visible = z > 0 || Math.hypot(x, y) * lift > 1.0;
    return {x: this.width / 2 + x * R, y: this.height / 2 - y * R, z, visible};
  }

  setData({target, hosts}) {
    this.target = target ? {...target, kind: "target"} : null;
    this.points = (hosts || []).map(h => ({...h, kind: "host"}));
    this.arcs = this.target ? this.points.filter(p => Math.abs(p.lat - this.target.lat) + Math.abs(p.lon - this.target.lon) > 0.5)
      .map((p, i) => ({from: this.target, to: p, seed: i * 0.137})) : [];
    if (this.target) this.focus(this.target.lat, this.target.lon);
  }

  focus(latDeg, lonDeg) {
    this.goal = {lat: Math.max(-1.2, Math.min(1.2, latDeg * Math.PI / 180 * 0.6)), lon: lonDeg * Math.PI / 180};
    this.spin = false;
  }

  zoomBy(f) { this.view.zoom = Math.max(0.6, Math.min(2.6, this.view.zoom * f)); }

  bind() {
    let drag = null;
    const c = this.overlay;
    c.addEventListener("pointerdown", e => { drag = {x: e.clientX, y: e.clientY, lon: this.view.lon, lat: this.view.lat}; this.goal = null; this.spin = false; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", e => {
      if (drag) {
        const k = 1 / this.radius;
        this.view.lon = drag.lon - (e.clientX - drag.x) * k;
        this.view.lat = Math.max(-1.3, Math.min(1.3, drag.lat + (e.clientY - drag.y) * k));
      } else {
        const r = c.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
        this.hover = null;
        for (const p of [this.target, ...this.points].filter(Boolean)) {
          const s = this.project(this.world(p.lat * Math.PI / 180, p.lon * Math.PI / 180));
          if (s.z > 0 && Math.hypot(s.x - x, s.y - y) < 9) { this.hover = p; break; }
        }
        c.style.cursor = this.hover ? "pointer" : "grab";
      }
    });
    const end = () => { drag = null; };
    c.addEventListener("pointerup", end); c.addEventListener("pointercancel", end);
    c.addEventListener("wheel", e => { e.preventDefault(); this.zoomBy(Math.exp(-e.deltaY * 0.0012)); }, {passive: false});
    c.addEventListener("dblclick", () => { this.spin = true; this.goal = null; });
  }

  frame(time) {
    if (!this.width) return;
    const dt = Math.min(0.05, (time - (this.last || time)) / 1000);
    this.last = time;
    if (this.goal) {
      let d = this.goal.lon - this.view.lon;
      d = Math.atan2(Math.sin(d), Math.cos(d));
      this.view.lon += d * Math.min(1, dt * 2.5);
      this.view.lat += (this.goal.lat - this.view.lat) * Math.min(1, dt * 2.5);
      if (Math.abs(d) < 0.002 && Math.abs(this.goal.lat - this.view.lat) < 0.002) this.goal = null;
    } else if (this.spin && !this.reduced) this.view.lon += dt * 0.08;
    if (!this.reduced) this.orbit.phase += dt * 0.35;
    this.drawGlobe(time);
    this.drawOverlay(time);
  }

  drawGlobe(time) {
    const gl = this.gl;
    if (!gl) return;
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    const r = this.ratio;
    gl.uniform2f(this.u.center, this.width / 2 * r, this.height / 2 * r);
    gl.uniform1f(this.u.radius, this.radius * r);
    gl.uniform1f(this.u.lon0, this.view.lon);
    gl.uniform1f(this.u.lat0, this.view.lat);
    gl.uniform3fv(this.u.sun, this.sunVector());
    gl.uniform1f(this.u.time, time / 1000);
    gl.uniform1i(this.u.tex, 0);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  slerp(a, b, t) {
    const dot = Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2]));
    const om = Math.acos(dot);
    if (om < 1e-4) return a;
    const s = Math.sin(om);
    const ka = Math.sin((1 - t) * om) / s, kb = Math.sin(t * om) / s;
    return [a[0] * ka + b[0] * kb, a[1] * ka + b[1] * kb, a[2] * ka + b[2] * kb];
  }

  drawOverlay(time) {
    const {ctx, width, height} = this;
    ctx.clearRect(0, 0, width, height);
    const R = this.radius, cx = width / 2, cy = height / 2;
    // Stars outside the disc
    for (const s of this.stars) {
      const x = s.x * width, y = s.y * height;
      if (Math.hypot(x - cx, y - cy) < R * 1.08) continue;
      const tw = this.reduced ? 0.7 : 0.45 + 0.4 * Math.sin(time / 900 + s.p);
      ctx.fillStyle = `rgba(200,225,255,${tw * 0.7})`;
      ctx.fillRect(x, y, s.r, s.r);
    }
    // Orbit ring (back half first, faint; front half bright)
    const orbitPoint = (phase, lift) => {
      const {inc, node} = this.orbit;
      const x = Math.cos(phase), y = Math.sin(phase) * Math.sin(inc), z = Math.sin(phase) * Math.cos(inc);
      const c = Math.cos(node), s = Math.sin(node);
      return this.project([x * c + z * s, y, -x * s + z * c], lift);
    };
    const lift = 1 + this.orbit.alt;
    for (const front of [false, true]) {
      ctx.beginPath();
      let pen = false;
      for (let i = 0; i <= 160; i++) {
        const p = orbitPoint(i / 160 * Math.PI * 2, lift);
        const hidden = p.z < 0 && Math.hypot(p.x - cx, p.y - cy) < R;
        if ((p.z >= 0) === front && !hidden) { pen ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); pen = true; } else pen = false;
      }
      ctx.strokeStyle = front ? "rgba(120,255,183,.55)" : "rgba(120,255,183,.14)";
      ctx.lineWidth = front ? 1.2 : 1;
      ctx.setLineDash(front ? [] : [3, 5]);
      ctx.stroke();
    }
    ctx.setLineDash([]);
    // Arcs between the target server and linked hosts
    for (const arc of this.arcs) {
      const a = this.world(arc.from.lat * Math.PI / 180, arc.from.lon * Math.PI / 180);
      const b = this.world(arc.to.lat * Math.PI / 180, arc.to.lon * Math.PI / 180);
      const span = Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));
      const height = 0.05 + span * 0.18;
      const pts = [];
      for (let i = 0; i <= 48; i++) {
        const t = i / 48, v = this.slerp(a, b, t);
        const p = this.project(v, 1 + Math.sin(Math.PI * t) * height);
        p.hidden = p.z < 0 && Math.hypot(p.x - cx, p.y - cy) < R;
        pts.push(p);
      }
      ctx.lineWidth = 1.3;
      ctx.strokeStyle = "rgba(94,255,169,.55)"; ctx.shadowColor = "#38ff95"; ctx.shadowBlur = 6;
      ctx.beginPath();
      let pen = false;
      for (const p of pts) { if (p.hidden) { pen = false; continue; } pen ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); pen = true; }
      ctx.stroke();
      ctx.shadowBlur = 0;
      if (!this.reduced) {
        const k = Math.floor(((time / 1600 + arc.seed) % 1) * 48);
        const p = pts[k];
        if (!p.hidden) {
          ctx.fillStyle = "#e0ffee"; ctx.shadowColor = "#5effa9"; ctx.shadowBlur = 10;
          ctx.beginPath(); ctx.arc(p.x, p.y, 2.2, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0;
        }
      }
    }
    // Markers
    const drawMarker = (p, main) => {
      const s = this.project(this.world(p.lat * Math.PI / 180, p.lon * Math.PI / 180));
      if (s.z <= 0) return;
      const fade = Math.min(1, s.z * 3);
      ctx.globalAlpha = fade;
      if (main) {
        const phase = this.reduced ? 0.4 : (time / 1600) % 1;
        ctx.strokeStyle = `rgba(250,204,21,${1 - phase})`; ctx.lineWidth = 1.5;
        ctx.beginPath(); ctx.arc(s.x, s.y, 6 + phase * 22, 0, Math.PI * 2); ctx.stroke();
      }
      ctx.fillStyle = main ? "#facc15" : "#5effa9";
      ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(s.x, s.y, main ? 5 : 3.4, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(s.x, s.y, main ? 5 : 3.4, 0, Math.PI * 2); ctx.stroke();
      if (main || this.hover === p) {
        const text = p.host + (p.city ? " · " + p.city : "");
        ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const w = ctx.measureText(text).width;
        ctx.fillStyle = "rgba(12,19,15,.88)"; ctx.strokeStyle = main ? "rgba(250,204,21,.6)" : "rgba(94,255,169,.6)";
        ctx.beginPath(); ctx.roundRect(s.x + 10, s.y - 22, w + 12, 18, 4); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#e8fff3"; ctx.textAlign = "left";
        ctx.fillText(text, s.x + 16, s.y - 9);
      }
      ctx.globalAlpha = 1;
    };
    for (const p of this.points) drawMarker(p, false);
    if (this.target) drawMarker(this.target, true);
    // Crawler satellite: ground track, then the satellite with a callout
    const sat = orbitPoint(this.orbit.phase, lift);
    const surface = orbitPoint(this.orbit.phase, 1);
    if (!this.reduced && (!this.trackTime || time - this.trackTime > 120)) {
      this.trackTime = time;
      const {inc, node} = this.orbit, ph = this.orbit.phase;
      const x = Math.cos(ph), y = Math.sin(ph) * Math.sin(inc), z = Math.sin(ph) * Math.cos(inc);
      const c = Math.cos(node), s = Math.sin(node);
      this.groundTrack.push([x * c + z * s, y, -x * s + z * c]);
      if (this.groundTrack.length > 60) this.groundTrack.shift();
    }
    ctx.lineWidth = 1.5;
    for (let i = 1; i < this.groundTrack.length; i++) {
      const a = this.project(this.groundTrack[i - 1]), b = this.project(this.groundTrack[i]);
      if (a.z <= 0 || b.z <= 0) continue;
      ctx.strokeStyle = `rgba(94,231,255,${0.5 * i / this.groundTrack.length})`;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    const satHidden = sat.z < 0 && Math.hypot(sat.x - cx, sat.y - cy) < R;
    if (!satHidden) {
      if (surface.z > 0) {
        ctx.strokeStyle = "rgba(94,255,169,.25)"; ctx.setLineDash([2, 3]);
        ctx.beginPath(); ctx.moveTo(sat.x, sat.y); ctx.lineTo(surface.x, surface.y); ctx.stroke(); ctx.setLineDash([]);
      }
      ctx.save(); ctx.translate(sat.x, sat.y);
      ctx.shadowColor = "#5effa9"; ctx.shadowBlur = 14;
      ctx.fillStyle = "#2b3f35"; ctx.strokeStyle = "#7dfcb8"; ctx.lineWidth = 1;
      ctx.fillRect(-15, -3, 10, 6); ctx.strokeRect(-15, -3, 10, 6);
      ctx.fillRect(5, -3, 10, 6); ctx.strokeRect(5, -3, 10, 6);
      ctx.fillStyle = "#e0feee"; ctx.beginPath(); ctx.arc(0, 0, 4, 0, Math.PI * 2); ctx.fill();
      ctx.restore();
      if (this.callout) {
        ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
        const lines = this.callout;
        const w = Math.max(...lines.map(l => ctx.measureText(l).width)) + 18;
        const bx = sat.x + (sat.x > cx ? 18 : -18 - w), by = sat.y - 14 - lines.length * 15;
        ctx.fillStyle = "rgba(12,19,15,.9)"; ctx.strokeStyle = "rgba(94,255,169,.45)";
        ctx.beginPath(); ctx.roundRect(bx, by, w, lines.length * 15 + 10, 6); ctx.fill(); ctx.stroke();
        ctx.textAlign = "left";
        lines.forEach((l, i) => { ctx.fillStyle = i ? "#abc0b2" : "#e8fff3"; ctx.font = (i ? "" : "600 ") + "11px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.fillText(l, bx + 9, by + 17 + i * 15); });
      }
    }
  }
}
