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
    ctx.fillStyle = "rgba(2,6,14,.16)";
    ctx.fillRect(0, 0, innerWidth, innerHeight);
    ctx.font = `${size - 2}px ui-monospace, Menlo, monospace`;
    for (let i = 0; i < columns; i++) {
      const y = drops[i] * size;
      ctx.fillStyle = Math.random() < 0.04 ? "#e0f7ff" : "rgba(56,200,255,.55)";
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
