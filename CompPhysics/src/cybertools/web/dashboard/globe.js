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
    float glow = exp(-d * 11.0) * 0.6 + exp(-d * 34.0) * 0.55;
    float hue = 0.5 + 0.5 * sin(atan(p.y, p.x) * 2.0 + time * 0.35);
    vec3 rim = mix(vec3(0.65, 0.55, 0.98), vec3(0.18, 0.83, 0.75), hue);  // violet <-> teal aurora
    rim = mix(rim, vec3(1.0, 0.31, 0.85), smoothstep(0.7, 1.0, 0.5 + 0.5 * sin(atan(p.y, p.x) * 3.0 - time * 0.22)) * 0.5);
    color = vec4(rim * glow, glow);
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
  base = mix(vec3(dot(base, vec3(0.3, 0.59, 0.11))), base, 0.1) * 0.8;  // near-greyscale, dark
  float light = dot(w, sun);
  float day = smoothstep(-0.12, 0.18, light);
  vec3 night = base * 0.2 + vec3(0.008);
  vec3 lit = base * (0.55 + 0.75 * max(light, 0.0));
  vec3 viewSun = rx(lat0) * ry(-lon0) * sun;
  vec3 h = normalize(viewSun + vec3(0.0, 0.0, 1.0));
  lit += vec3(0.8) * pow(max(dot(n, h), 0.0), 90.0) * ocean * 0.35;
  vec3 col = mix(night, lit, day);
  // graticule
  float gx = abs(fract(lon / (PI / 12.0)) - 0.5), gy = abs(fract(lat / (PI / 12.0)) - 0.5);
  float grid = (1.0 - smoothstep(0.0, 0.012 / max(z, 0.15), 0.5 - gx)) + (1.0 - smoothstep(0.0, 0.012 / max(z, 0.15), 0.5 - gy));
  col += vec3(0.75) * clamp(grid, 0.0, 1.0) * 0.06;
  // terminator glow and atmosphere rim
  col += vec3(1.0, 0.45, 0.15) * exp(-abs(light) * 18.0) * 0.12;
  float fres = pow(1.0 - z, 2.5);
  float rh = 0.5 + 0.5 * sin(atan(p.y, p.x) * 2.0 + time * 0.35);
  col = mix(col, mix(vec3(0.65, 0.55, 0.98), vec3(0.18, 0.83, 0.75), rh), fres * 0.55);
  color = vec4(col, 1.0);
}`;

function withAlpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${n >> 16},${(n >> 8) & 255},${n & 255},${a})`;
}

// A small spacecraft: gold-foil bus, two solar wings with cells, a dish antenna and blinking nav lights.
// angle orients the wings; scale 1 is about 56 px wide.
function drawSatellite(ctx, x, y, angle, scale, color, time, seed) {
  ctx.save();
  ctx.translate(x, y); ctx.rotate(angle); ctx.scale(scale, scale);
  const halo = ctx.createRadialGradient(0, 0, 0, 0, 0, 26);
  halo.addColorStop(0, withAlpha(color, 0.28)); halo.addColorStop(1, withAlpha(color, 0));
  ctx.fillStyle = halo; ctx.beginPath(); ctx.arc(0, 0, 26, 0, Math.PI * 2); ctx.fill();
  // truss
  ctx.strokeStyle = "#9a9a9a"; ctx.lineWidth = 1.1;
  ctx.beginPath(); ctx.moveTo(-8, 0); ctx.lineTo(8, 0); ctx.stroke();
  // solar wings
  const glint = ((time / 2600 + seed) % 1.6) - 0.3;
  for (const side of [-1, 1]) {
    const x0 = side > 0 ? 8 : -28, w = 20, h = 11;
    const g = ctx.createLinearGradient(0, -h / 2, 0, h / 2);
    g.addColorStop(0, "#26262e"); g.addColorStop(0.5, "#3a3a46"); g.addColorStop(1, "#16161b");
    ctx.fillStyle = g; ctx.fillRect(x0, -h / 2, w, h);
    ctx.strokeStyle = withAlpha(color, 0.45); ctx.lineWidth = 0.5;
    ctx.beginPath();
    for (let i = 1; i < 5; i++) { ctx.moveTo(x0 + i * w / 5, -h / 2); ctx.lineTo(x0 + i * w / 5, h / 2); }
    ctx.moveTo(x0, 0); ctx.lineTo(x0 + w, 0);
    ctx.stroke();
    if (glint > 0 && glint < 1) {
      const gx = x0 + glint * w;
      const sheen = ctx.createLinearGradient(gx - 5, 0, gx + 5, 0);
      sheen.addColorStop(0, "rgba(255,255,255,0)"); sheen.addColorStop(0.5, "rgba(255,255,255,.45)"); sheen.addColorStop(1, "rgba(255,255,255,0)");
      ctx.fillStyle = sheen; ctx.fillRect(Math.max(x0, gx - 5), -h / 2, Math.min(10, x0 + w - Math.max(x0, gx - 5)), h);
    }
    ctx.strokeStyle = withAlpha(color, 0.9); ctx.lineWidth = 0.8; ctx.strokeRect(x0, -h / 2, w, h);
  }
  // bus with gold foil
  const foil = ctx.createLinearGradient(-6, -6, 6, 6);
  foil.addColorStop(0, "#ffe7a3"); foil.addColorStop(0.45, "#d4a23a"); foil.addColorStop(1, "#6e4f12");
  ctx.fillStyle = foil; ctx.strokeStyle = "#1a1a1a"; ctx.lineWidth = 0.8;
  ctx.beginPath(); ctx.roundRect(-6, -6, 12, 12, 2); ctx.fill(); ctx.stroke();
  ctx.strokeStyle = "rgba(60,40,0,.55)"; ctx.lineWidth = 0.6;
  ctx.beginPath(); ctx.moveTo(-6, -2); ctx.lineTo(6, -2); ctx.moveTo(-6, 2.5); ctx.lineTo(6, 2.5); ctx.moveTo(-1, -6); ctx.lineTo(-1, 6); ctx.stroke();
  // dish antenna
  ctx.strokeStyle = "#cfcfcf"; ctx.lineWidth = 0.9;
  ctx.beginPath(); ctx.moveTo(0, -6); ctx.lineTo(0, -9); ctx.stroke();
  ctx.fillStyle = "#e9e9e9";
  ctx.beginPath(); ctx.ellipse(0, -10.5, 5, 2, 0, Math.PI, 0); ctx.fill();
  ctx.fillStyle = withAlpha(color, 1); ctx.beginPath(); ctx.arc(0, -13.5, 1.1, 0, Math.PI * 2); ctx.fill();
  // nav lights
  const on = ((time / 1000 + seed) % 1.3) < 0.14;
  for (const [lx, c] of [[-28, "#f43f5e"], [28, color]]) {
    ctx.fillStyle = on ? c : withAlpha(c, 0.35);
    if (on) { ctx.shadowColor = c; ctx.shadowBlur = 8; }
    ctx.beginPath(); ctx.arc(lx, 0, 1.4, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
  }
  ctx.restore();
}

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
    const deg = Math.PI / 180;
    // The crawler plus a small constellation. inc/node in radians, alt in globe radii, speed in rad/s.
    this.orbits = [
      {id: "CRAWLER-01", inc: 51.6 * deg, node: 0.3, alt: 0.32, speed: 0.35, phase: 0, color: "#38ff95", size: 1.15, main: true},
      {id: "RECON-02", inc: 97.8 * deg, node: 1.7, alt: 0.2, speed: 0.48, phase: 2.1, color: "#facc15", size: 0.78},
      {id: "SIGINT-03", inc: 28.5 * deg, node: -0.9, alt: 0.46, speed: 0.26, phase: 4.0, color: "#a78bfa", size: 0.85},
      {id: "OSINT-04", inc: 64.8 * deg, node: 2.6, alt: 0.38, speed: 0.31, phase: 1.0, color: "#f472b6", size: 0.75},
      {id: "RELAY-05", inc: 4 * deg, node: 0, alt: 0.66, speed: 0.15, phase: 3.3, color: "#e5e5e5", size: 0.7},
    ];
    this.orbit = this.orbits[0];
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
    // Arcs keep their launch time across updates; new ones launch one after another from the target.
    const born = new Map((this.arcs || []).map(a => [a.to.host, a.born]));
    let fresh = 0;
    const now = performance.now();
    this.arcs = this.target ? this.points.filter(p => Math.abs(p.lat - this.target.lat) + Math.abs(p.lon - this.target.lon) > 0.5)
      .map((p, i) => ({from: this.target, to: p, seed: i * 0.137, born: born.get(p.host) ?? now + 220 * fresh++})) : [];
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
    if (!this.reduced) for (const o of this.orbits) o.phase += dt * o.speed;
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
    // Orbit rings (back half dashed and faint, front half brighter)
    const orbitPoint = (o, phase, lift) => {
      const x = Math.cos(phase), y = Math.sin(phase) * Math.sin(o.inc), z = Math.sin(phase) * Math.cos(o.inc);
      const c = Math.cos(o.node), s = Math.sin(o.node);
      return this.project([x * c + z * s, y, -x * s + z * c], lift);
    };
    const hiddenBehind = p => p.z < 0 && Math.hypot(p.x - cx, p.y - cy) < R;
    for (const o of this.orbits) {
      const lift = 1 + o.alt;
      for (const front of [false, true]) {
        ctx.beginPath();
        let pen = false;
        for (let i = 0; i <= 160; i++) {
          const p = orbitPoint(o, i / 160 * Math.PI * 2, lift);
          if ((p.z >= 0) === front && !hiddenBehind(p)) { pen ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); pen = true; } else pen = false;
        }
        ctx.strokeStyle = withAlpha(o.color, o.main ? (front ? 0.5 : 0.13) : (front ? 0.2 : 0.06));
        ctx.lineWidth = o.main && front ? 1.2 : 1;
        ctx.setLineDash(front ? [] : [3, 5]);
        ctx.stroke();
      }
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
      // launch: the arc draws itself from the target to the host, then lands with a burst
      const age = this.reduced ? 1e9 : time - arc.born;
      if (age < 0) continue;
      const grow = Math.min(1, age / 900), reach = Math.max(1, Math.round((1 - (1 - grow) ** 3) * 48));
      ctx.lineWidth = grow < 1 ? 2 : 1.3;
      ctx.strokeStyle = grow < 1 ? "rgba(153,246,228,.9)" : "rgba(45,212,191,.6)"; ctx.shadowColor = "#2dd4bf"; ctx.shadowBlur = grow < 1 ? 12 : 6;
      ctx.beginPath();
      let pen = false;
      for (const p of pts.slice(0, reach + 1)) { if (p.hidden) { pen = false; continue; } pen ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y); pen = true; }
      ctx.stroke();
      ctx.shadowBlur = 0;
      if (grow < 1) {
        const head = pts[reach];
        if (!head.hidden) { ctx.fillStyle = "#f0fdfa"; ctx.shadowColor = "#2dd4bf"; ctx.shadowBlur = 16; ctx.beginPath(); ctx.arc(head.x, head.y, 3.2, 0, Math.PI * 2); ctx.fill(); ctx.shadowBlur = 0; }
        continue;
      }
      if (age < 2000) {
        const t = (age - 900) / 1100, end = pts[48];
        if (!end.hidden) { ctx.strokeStyle = `rgba(45,212,191,${0.9 * (1 - t)})`; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(end.x, end.y, 4 + t * 26, 0, Math.PI * 2); ctx.stroke(); }
      }
      if (!this.reduced) {
        const k = Math.floor(((time / 1600 + arc.seed) % 1) * 48);
        const p = pts[k];
        if (!p.hidden) {
          ctx.fillStyle = "#e6fffb"; ctx.shadowColor = "#2dd4bf"; ctx.shadowBlur = 10;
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
      ctx.fillStyle = main ? "#facc15" : "#2dd4bf";
      ctx.shadowColor = ctx.fillStyle; ctx.shadowBlur = 12;
      ctx.beginPath(); ctx.arc(s.x, s.y, main ? 5 : 3.4, 0, Math.PI * 2); ctx.fill();
      ctx.shadowBlur = 0;
      ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.arc(s.x, s.y, main ? 5 : 3.4, 0, Math.PI * 2); ctx.stroke();
      if (main || this.hover === p) {
        const text = p.host + (p.city ? " · " + p.city : "");
        ctx.font = "12.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        const w = ctx.measureText(text).width;
        ctx.fillStyle = "rgba(7,7,7,.88)"; ctx.strokeStyle = main ? "rgba(250,204,21,.6)" : "rgba(45,212,191,.6)";
        ctx.beginPath(); ctx.roundRect(s.x + 10, s.y - 22, w + 12, 18, 4); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#e8fff3"; ctx.textAlign = "left";
        ctx.fillText(text, s.x + 16, s.y - 9);
      }
      ctx.globalAlpha = 1;
    };
    for (const p of this.points) drawMarker(p, false);
    if (this.target) drawMarker(this.target, true);
    // Ground track of the crawler
    const main = this.orbit, lift = 1 + main.alt;
    if (!this.reduced && (!this.trackTime || time - this.trackTime > 120)) {
      this.trackTime = time;
      const ph = main.phase;
      const x = Math.cos(ph), y = Math.sin(ph) * Math.sin(main.inc), z = Math.sin(ph) * Math.cos(main.inc);
      const c = Math.cos(main.node), s = Math.sin(main.node);
      this.groundTrack.push([x * c + z * s, y, -x * s + z * c]);
      if (this.groundTrack.length > 60) this.groundTrack.shift();
    }
    ctx.lineWidth = 1.5;
    for (let i = 1; i < this.groundTrack.length; i++) {
      const a = this.project(this.groundTrack[i - 1]), b = this.project(this.groundTrack[i]);
      if (a.z <= 0 || b.z <= 0) continue;
      ctx.strokeStyle = withAlpha(main.color, 0.45 * i / this.groundTrack.length);
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    // Satellites, far ones first
    const sats = this.orbits.map(o => ({o, p: orbitPoint(o, o.phase, 1 + o.alt), ahead: orbitPoint(o, o.phase + 0.02, 1 + o.alt)}))
      .sort((a, b) => a.p.z - b.p.z);
    let sat = null;
    for (const {o, p, ahead} of sats) {
      if (hiddenBehind(p)) continue;
      const olift = 1 + o.alt;
      // comet trail
      for (let k = 1; k <= 40; k++) {
        const q = orbitPoint(o, o.phase - k * 0.01, olift);
        if (hiddenBehind(q)) break;
        ctx.fillStyle = withAlpha(o.color, 0.5 * (1 - k / 40) ** 1.4);
        ctx.beginPath(); ctx.arc(q.x, q.y, (o.main ? 2.2 : 1.6) * (1 - k / 52), 0, Math.PI * 2); ctx.fill();
      }
      if (o.main) {
        sat = p;
        const surface = orbitPoint(o, o.phase, 1);
        if (surface.z > 0) {
          ctx.strokeStyle = withAlpha(o.color, 0.3); ctx.setLineDash([2, 3]); ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(surface.x, surface.y); ctx.stroke(); ctx.setLineDash([]);
          const ping = this.reduced ? 0.5 : (time / 1400) % 1;
          ctx.strokeStyle = withAlpha(o.color, 0.6 * (1 - ping));
          ctx.beginPath(); ctx.ellipse(surface.x, surface.y, 3 + ping * 16, (3 + ping * 16) * 0.45, 0, 0, Math.PI * 2); ctx.stroke();
        }
      }
      const depth = Math.max(0, Math.min(1, (p.z / olift + 1) / 2));
      ctx.globalAlpha = p.z < 0 ? 0.55 : 1;
      drawSatellite(ctx, p.x, p.y, Math.atan2(ahead.y - p.y, ahead.x - p.x) + Math.PI / 2, o.size * (0.72 + 0.45 * depth), o.color, time, o.phase * 7);
      if (!o.main) {
        ctx.font = "600 10.5px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.textAlign = "left";
        ctx.fillStyle = withAlpha(o.color, 0.75);
        ctx.fillText(o.id, p.x + 14, p.y - 10);
      }
      ctx.globalAlpha = 1;
    }
    if (sat) {
      if (this.callout) {
        ctx.font = "600 12.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        const lines = this.callout;
        const w = Math.max(...lines.map(l => ctx.measureText(l).width)) + 18;
        const bx = sat.x + (sat.x > cx ? 26 : -26 - w), by = sat.y - 18 - lines.length * 15;
        ctx.fillStyle = "rgba(7,7,7,.9)"; ctx.strokeStyle = "rgba(94,255,169,.45)";
        ctx.beginPath(); ctx.roundRect(bx, by, w, lines.length * 15 + 10, 6); ctx.fill(); ctx.stroke();
        ctx.textAlign = "left";
        lines.forEach((l, i) => { ctx.fillStyle = i ? "#b5b5b5" : "#e8fff3"; ctx.font = (i ? "" : "600 ") + "12.5px ui-monospace, SFMono-Regular, Menlo, monospace"; ctx.fillText(l, bx + 9, by + 17 + i * 15); });
      }
    }
  }
}
