"use strict";
// Cyber visual effects: a short boot sequence with hex rain (once per session) and a periodic logo glitch.
(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const brand = document.querySelector(".brand strong");
  if (!reduce && brand) {
    setInterval(() => {
      brand.classList.add("glitch");
      setTimeout(() => brand.classList.remove("glitch"), 650);
    }, 9000);
  }
  if (reduce) document.querySelector(".mark svg")?.pauseAnimations?.();

  // Animated tab icon: the globe turns and a satellite circles it; the ring pulses while a crawl runs.
  const icon = document.querySelector("link[rel=icon]");
  if (icon && !reduce) {
    const c = document.createElement("canvas");
    c.width = c.height = 64;
    const g = c.getContext("2d");
    const pill = document.getElementById("statusPill");
    let t = 0;
    const draw = () => {
      t += 1;
      const spin = t * 0.09, orbit = t * 0.07, live = pill?.classList.contains("running");
      g.clearRect(0, 0, 64, 64);
      g.fillStyle = "#050505"; g.beginPath(); g.roundRect(0, 0, 64, 64, 14); g.fill();
      // orbit path (behind)
      g.save(); g.translate(32, 32); g.rotate(-0.42);
      g.strokeStyle = "rgba(255,255,255,.5)"; g.lineWidth = 1.8;
      g.beginPath(); g.ellipse(0, 0, 28, 10, 0, Math.PI, Math.PI * 2); g.stroke();
      g.restore();
      // globe
      const grad = g.createRadialGradient(26, 25, 2, 32, 32, 18);
      grad.addColorStop(0, "#2a3a30"); grad.addColorStop(1, "#020202");
      g.fillStyle = grad; g.beginPath(); g.arc(32, 32, 17, 0, Math.PI * 2); g.fill();
      g.save(); g.beginPath(); g.arc(32, 32, 17, 0, Math.PI * 2); g.clip();
      g.strokeStyle = "rgba(255,255,255,.4)"; g.lineWidth = 1.3;
      for (let k = 0; k < 3; k++) {
        const rx = Math.abs(Math.cos(spin + k * Math.PI / 3)) * 17;
        g.beginPath(); g.ellipse(32, 32, Math.max(rx, 0.5), 17, 0, 0, Math.PI * 2); g.stroke();
      }
      g.beginPath(); g.moveTo(15, 32); g.lineTo(49, 32); g.moveTo(17, 24); g.lineTo(47, 24); g.moveTo(17, 40); g.lineTo(47, 40); g.stroke();
      g.restore();
      const pulse = live ? 0.55 + 0.45 * Math.sin(t * 0.5) : 1;
      const ring = g.createLinearGradient(15, 15, 49, 49);
      ring.addColorStop(0, "#38ff95"); ring.addColorStop(0.5, "#a78bfa"); ring.addColorStop(1, "#ff4fd8");
      g.globalAlpha = pulse; g.strokeStyle = ring; g.lineWidth = 2.8;
      g.beginPath(); g.arc(32, 32, 17, 0, Math.PI * 2); g.stroke(); g.globalAlpha = 1;
      // orbit path (front) and satellite
      g.save(); g.translate(32, 32); g.rotate(-0.42);
      g.strokeStyle = "rgba(255,255,255,.5)"; g.lineWidth = 1.8;
      g.beginPath(); g.ellipse(0, 0, 28, 10, 0, 0, Math.PI); g.stroke();
      const sx = Math.cos(orbit) * 28, sy = Math.sin(orbit) * 10;
      if (!(Math.sin(orbit) < 0 && Math.abs(sx) < 17)) {
        g.translate(sx, sy);
        g.fillStyle = "#2b2b34"; g.strokeStyle = "#2dd4bf"; g.lineWidth = 1;
        g.fillRect(-10, -2.8, 6, 5.6); g.strokeRect(-10, -2.8, 6, 5.6);
        g.fillRect(4, -2.8, 6, 5.6); g.strokeRect(4, -2.8, 6, 5.6);
        g.fillStyle = "#e8b84a"; g.fillRect(-3.4, -3.4, 6.8, 6.8);
      }
      g.restore();
      g.fillStyle = "#eafff3"; g.beginPath(); g.arc(32, 32, 2.4, 0, Math.PI * 2); g.fill();
      icon.href = c.toDataURL("image/png");
    };
    icon.type = "image/png";
    draw();
    setInterval(draw, 125);
  }

  if (reduce || sessionStorage.getItem("orbitBooted")) return;
  sessionStorage.setItem("orbitBooted", "1");

  const overlay = document.createElement("div");
  overlay.className = "boot";
  overlay.setAttribute("aria-hidden", "true");
  const canvas = document.createElement("canvas");
  const log = document.createElement("pre");
  const skip = document.createElement("small");
  skip.textContent = "click or press any key to skip";
  overlay.append(canvas, log, skip);
  document.body.append(overlay);

  const ctx = canvas.getContext("2d");
  const dpr = Math.min(2, devicePixelRatio || 1);
  canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr;
  ctx.scale(dpr, dpr);
  const size = 15, columns = Math.ceil(innerWidth / size);
  const drops = Array.from({length: columns}, () => Math.random() * -40);
  const glyphs = "0123456789ABCDEF<>/{}[]#$%";
  let raf = 0;
  const rain = () => {
    ctx.fillStyle = "rgba(3,3,3,.16)";
    ctx.fillRect(0, 0, innerWidth, innerHeight);
    ctx.font = `${size - 2}px ui-monospace, Menlo, monospace`;
    for (let i = 0; i < columns; i++) {
      const y = drops[i] * size;
      ctx.fillStyle = Math.random() < 0.04 ? "#e0ffee" : "rgba(56,255,149,.55)";
      ctx.fillText(glyphs[(Math.random() * glyphs.length) | 0], i * size, y);
      drops[i] = y > innerHeight && Math.random() > 0.97 ? 0 : drops[i] + 0.9;
    }
    raf = requestAnimationFrame(rain);
  };
  rain();

  const lines = [
    ["ORBIT//SEC  cyber · osint · markets console", "head"],
    ["[ OK ] crawler core online · robots.txt aware", ""],
    ["[ OK ] entity extractor · 8 indicator classes", ""],
    ["[ OK ] threat uplink · CISA KEV · NIST NVD", ""],
    ["[ OK ] recon suite · headers · TLS · DNS · RDAP · CT logs", ""],
    ["[ OK ] crypto lab · SHA-2 · HMAC · CSPRNG", ""],
    ["[ OK ] market uplink · crypto · equities · macro", ""],
    ["[ OK ] globe renderer · WebGL2", ""],
    ["ACCESS GRANTED", "granted"],
  ];
  let finished = false;
  const close = () => {
    if (finished) return;
    finished = true;
    overlay.classList.add("out");
    setTimeout(() => { cancelAnimationFrame(raf); overlay.remove(); }, 650);
    removeEventListener("keydown", close);
  };
  overlay.addEventListener("click", close);
  addEventListener("keydown", close);
  let i = 0;
  const next = () => {
    if (finished) return;
    if (i >= lines.length) { setTimeout(close, 500); return; }
    const [text, cls] = lines[i++];
    const row = document.createElement("span");
    row.className = cls;
    log.append(row, "\n");
    let k = 0;
    const type = () => {
      if (finished) return;
      row.textContent = text.slice(0, k += 3);
      if (k < text.length) setTimeout(type, 12);
      else setTimeout(next, cls === "head" ? 220 : 110);
    };
    type();
  };
  setTimeout(next, 250);
})();
