import { Spider, drawSpider, type Point } from "./spider";

type Evidence = {
  match: string;
  context: string;
  title: string;
  url: string;
  collectedAt: string;
};
const ignored =
  'script,style,noscript,template,textarea,input,select,[hidden],[inert],[aria-hidden="true"],[contenteditable]:not([contenteditable="false"])';
function* passages(term: string) {
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const pattern = term
    ? new RegExp(term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu")
    : /\S+(?:[ \t]+\S+){0,11}/u;
  while (walker.nextNode()) {
    const node = walker.currentNode as Text;
    const el = node.parentElement;
    if (
      !el ||
      el.closest(ignored) ||
      !node.data.trim() ||
      !el.checkVisibility({ visibilityProperty: true, opacityProperty: true })
    )
      continue;
    const hits = term ? node.data.matchAll(pattern) : [pattern.exec(node.data)];
    for (const hit of hits) {
      if (!hit) continue;
      const range = new Range();
      range.setStart(node, hit.index!);
      range.setEnd(node, hit.index! + hit[0].length);
      if (range.getClientRects().length) yield range;
    }
  }
}

function release() {
  const existing = document.querySelector<HTMLElement>("#argus-spider-surface");
  if (existing) {
    existing.dispatchEvent(new Event("argus-focus"));
    return;
  }
  const host = document.createElement("div");
  host.id = "argus-spider-surface";
  host.style.cssText =
    "all:initial!important;position:fixed!important;inset:0!important;z-index:2147483647!important;pointer-events:none!important;display:block!important;";
  const shadow = host.attachShadow({ mode: "closed" });
  const sheet = new CSSStyleSheet();
  sheet.replaceSync(`canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
    section{position:absolute;right:12px;bottom:12px;width:min(290px,85vw);pointer-events:auto;background:#061b2e;color:#eff9ff;border:1px solid #29617a;border-radius:9px;padding:14px;font:14px system-ui;box-shadow:0 5px 30px #0007}
    strong{color:#73f7c7}input{display:block;box-sizing:border-box;width:100%;margin:9px 0;padding:7px}button{font:inherit;margin:2px;padding:5px 9px;cursor:pointer}output{display:block;margin:8px 0;overflow-wrap:anywhere}`);
  shadow.adoptedStyleSheets = [sheet];
  const canvas = document.createElement("canvas"),
    panel = document.createElement("section");
  const heading = document.createElement("strong");
  heading.textContent = "ARGUS · Page spider";
  const keyword = document.createElement("input");
  keyword.placeholder = "Keyword or phrase (optional)";
  keyword.setAttribute("aria-label", "Search this page");
  const status = document.createElement("output");
  status.textContent = "Enter a term or scan for text excerpts.";
  shadow.append(canvas, panel);
  panel.append(heading, keyword, status);
  document.documentElement.append(host);
  const ctx = canvas.getContext("2d")!;
  const evidence: Evidence[] = [];
  const collected: Range[] = [];
  let rig: Spider,
    iterator: Generator<Range> | undefined,
    target: Range | undefined,
    frame = 0,
    last = 0,
    paused = false;
  function button(label: string, action: () => void) {
    const el = document.createElement("button");
    el.textContent = label;
    el.onclick = action;
    panel.append(el);
    return el;
  }
  function resize() {
    const scale = Math.min(devicePixelRatio, 2);
    canvas.width = Math.round(innerWidth * scale);
    canvas.height = Math.round(innerHeight * scale);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
  }
  function grip(point: Point) {
    const x = point.x - scrollX,
      y = point.y - scrollY;
    if (x < 0 || x >= innerWidth || y < 0 || y >= innerHeight) return point;
    const caret = document.caretRangeFromPoint(x, y);
    if (!caret || caret.startContainer.nodeType !== Node.TEXT_NODE)
      return point;
    const text = caret.startContainer as Text;
    if (text.parentElement?.closest(ignored)) return point;
    const i = Math.min(caret.startOffset, text.length - 1);
    if (i < 0 || !text.data[i].trim()) return point;
    const char = new Range();
    char.setStart(text, i);
    char.setEnd(text, i + 1);
    const box = char.getBoundingClientRect(),
      cy = box.top + box.height * 0.75;
    if (Math.abs(cy - y) > 7 || x < box.left - 3 || x > box.right + 3)
      return point;
    return {
      x: scrollX + Math.min(box.right, Math.max(box.left, x)),
      y: scrollY + cy,
    };
  }
  function advance() {
    target = iterator?.next().value;
    if (!target || evidence.length >= 100) {
      target = undefined;
      iterator = undefined;
      pause.disabled = true;
      status.textContent =
        (evidence.length >= 100
          ? "Reached the 100-finding limit"
          : "Scan complete") +
        " · " +
        evidence.length +
        " findings";
      return;
    }
    const box = target.getBoundingClientRect();
    if (box.top < 30 || box.top > innerHeight * 0.8)
      target.startContainer.parentElement?.scrollIntoView({
        block: "center",
        behavior: "instant",
      });
    const rect = target.getClientRects()[0];
    if (rect && (rect.top < 0 || rect.top > innerHeight * 0.8))
      window.scrollBy(0, rect.top - innerHeight * 0.4);
    status.textContent = "Reading · " + target.toString().slice(0, 90);
  }
  function start() {
    if (frame) cancelAnimationFrame(frame);
    evidence.length = collected.length = 0;
    save.disabled = true;
    iterator = passages(keyword.value.trim());
    paused = false;
    pause.textContent = "Pause";
    pause.disabled = false;
    rig = new Spider(
      { x: scrollX + innerWidth / 2, y: scrollY + innerHeight * 0.4 },
      grip,
    );
    last = 0;
    advance();
    frame = requestAnimationFrame(tick);
  }
  function tick(now: number) {
    frame = 0;
    ctx.clearRect(0, 0, innerWidth, innerHeight);
    if (target && !paused) {
      const box = target.getClientRects()[0];
      if (!box || !target.startContainer.isConnected) {
        advance();
      } else {
        rig.target = {
          x: scrollX + box.left + Math.min(box.width / 2, 20),
          y: scrollY + box.top + box.height / 2,
        };
        let dt = last ? Math.min(0.05, (now - last) / 1000) : 0;
        while (dt > 0) {
          rig.step(Math.min(dt, 1 / 120));
          dt -= 1 / 120;
        }
        if (rig.arrived) {
          const node = target.startContainer;
          const text = node.textContent || "";
          evidence.push({
            match: target.toString(),
            context: text
              .slice(
                Math.max(0, target.startOffset - 150),
                target.endOffset + 150,
              )
              .trim(),
            title: document.title,
            url: location.href,
            collectedAt: new Date().toISOString(),
          });
          collected.push(target);
          save.disabled = false;
          advance();
        }
      }
    }
    ctx.fillStyle = "#25dbac44";
    for (const range of collected)
      for (const r of range.getClientRects())
        if (r.bottom >= 0 && r.top < innerHeight)
          ctx.fillRect(r.x, r.y, r.width, r.height);
    if (target) {
      ctx.strokeStyle = "#51cffa";
      for (const r of target.getClientRects())
        ctx.strokeRect(r.x, r.y, r.width, r.height);
    }
    ctx.save();
    ctx.translate(-scrollX, -scrollY);
    drawSpider(ctx, rig, "#73f7c7");
    ctx.restore();
    last = now;
    if (iterator && !paused) frame = requestAnimationFrame(tick);
  }
  function redraw() {
    if (!frame && rig) frame = requestAnimationFrame(tick);
  }
  function onResize() {
    resize();
    redraw();
  }
  button("Scan page", start);
  const pause = button("Pause", () => {
    paused = !paused;
    pause.textContent = paused ? "Resume" : "Pause";
    last = 0;
    redraw();
  });
  pause.disabled = true;
  const save = button("Save JSON", () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(evidence, null, 2)], {
        type: "application/json",
      }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "argus-" + location.hostname + ".json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  save.disabled = true;
  button("Close", () => {
    cancelAnimationFrame(frame);
    removeEventListener("resize", onResize);
    removeEventListener("scroll", redraw, true);
    host.remove();
  });
  keyword.onkeydown = (e) => {
    if (e.key === "Enter") start();
  };
  host.addEventListener("argus-focus", () => keyword.focus());
  resize();
  rig = new Spider(
    { x: scrollX + innerWidth / 2, y: scrollY + innerHeight * 0.4 },
    grip,
  );
  redraw();
  addEventListener("resize", onResize);
  addEventListener("scroll", redraw, true);
  keyword.focus();
}
release();
