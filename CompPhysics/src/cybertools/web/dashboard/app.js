"use strict";
const byId = id => document.getElementById(id);
const nodes = new Map();
const columns = [];
let selected = null;

function element(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function label(page) {
  return page.title || new URL(page.url).pathname || page.url;
}

function trail(page) {
  const path = [];
  while (page) {
    path.unshift(page);
    page = nodes.get(page.parent);
  }
  return path;
}

function inspect(url) {
  selected = url;
  const page = nodes.get(url);
  const path = trail(page);
  for (const entry of nodes.values()) {
    entry.button.classList.toggle("selected", entry === page);
    entry.button.classList.toggle("trail", path.includes(entry));
    if (entry.edge) entry.edge.setAttribute("stroke", path.includes(entry) ? "#8faec4" : "#34485b");
  }
  const panel = byId("detail");
  panel.replaceChildren(element("h3", label(page)), element("small", page.status));
  const source = element("a", "Open source ↗");
  source.href = page.url;
  source.target = "_blank";
  source.rel = "noopener noreferrer";
  panel.append(element("p", page.url), source);
  if (page.matches?.length) {
    panel.append(element("h4", "Matched passages"));
    for (const word of page.matches) {
      const expression = new RegExp(word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "iu");
      const text = expression.test(page.text) ? page.text : page.title;
      const hit = expression.exec(text);
      if (!hit) {
        panel.append(element("p", word));
        continue;
      }
      const start = hit.index;
      const end = start + hit[0].length;
      const excerpt = element("p", "");
      excerpt.append(text.slice(Math.max(0, start - 90), start), element("mark", hit[0]), text.slice(end, end + 140));
      panel.append(excerpt);
    }
  }
  if (page.text) {
    const full = element("details", "");
    full.append(element("summary", "Read extracted text"), element("p", page.text));
    panel.append(full);
  }
  panel.append(element("h4", "Discovery trail"));
  const list = element("ol", "");
  for (const step of path) {
    const jump = element("button", label(step));
    jump.onclick = () => { inspect(step.url); step.button.scrollIntoView({block:"nearest", inline:"nearest"}); };
    const item = element("li", "");
    item.append(jump);
    list.append(item);
  }
  panel.append(list);
}

function discover(event) {
  byId("empty").hidden = true;
  const parent = nodes.get(event.parent);
  const depth = parent ? parent.depth + 1 : 0;
  const row = columns[depth] || 0;
  columns[depth] = row + 1;
  const x = 86 + depth * 175;
  const y = 64 + row * 82;
  const map = byId("map");
  map.style.minWidth = (175 * columns.length) + "px";
  map.style.minHeight = (82 * Math.max(...columns) + 64) + "px";
  let edge;
  if (parent) {
    edge = document.createElementNS("http://www.w3.org/2000/svg", "path");
    edge.setAttribute("d", `M${parent.x} ${parent.y} C${x-85} ${parent.y},${x-85} ${y},${x} ${y}`);
    edge.setAttribute("fill", "none");
    edge.setAttribute("stroke", "#34485b");
    byId("edges").append(edge);
  }
  const button = element("button", "");
  button.className = "node";
  button.style.left = x + "px";
  button.style.top = y + "px";
  button.title = event.url;
  button.append(element("span", label(event)));
  button.onclick = () => inspect(event.url);
  map.append(button);
  nodes.set(event.url, {...event, depth, x, y, edge, button, status:"Queued"});
  if (!selected) inspect(event.url);
}

function visit(page) {
  const spider = byId("spider");
  spider.hidden = false;
  spider.title = "Visiting " + page.url;
  spider.style.left = page.x + "px";
  spider.style.top = page.y + "px";
  spider.getAnimations().forEach(animation => animation.cancel());
  if (page.edge && !matchMedia("(prefers-reduced-motion: reduce)").matches) {
    const length = page.edge.getTotalLength();
    const frames = Array.from({length: 21}, (_, i) => {
      const point = page.edge.getPointAtLength(length * i / 20);
      return {left: point.x + "px", top: point.y + "px"};
    });
    spider.animate(frames, {duration: 720, easing: "ease-in-out"});
  }
  const viewport = byId("viewport");
  if (page.x < viewport.scrollLeft + 32 || page.x > viewport.scrollLeft + viewport.clientWidth - 32 ||
      page.y < viewport.scrollTop + 32 || page.y > viewport.scrollTop + viewport.clientHeight - 32) {
    viewport.scrollTo(Math.max(0, page.x - viewport.clientWidth / 2),
                      Math.max(0, page.y - viewport.clientHeight / 2));
  }
}

function receive(event) {
  if (event.kind === "found") discover(event);
  if (event.kind === "page" || event.kind === "status") {
    const page = nodes.get(event.url);
    Object.assign(page, event);
    if (event.status === "Fetching") visit(page);
    if (event.kind === "page") {
      page.status = "Fetched";
      page.button.firstChild.textContent = label(page);
      page.button.title = label(page) + " — " + page.url;
      page.button.classList.toggle("match", Boolean(page.matches.length));
    }
    if (selected === page.url) inspect(selected);
  }
  const pages = [...nodes.values()];
  byId("counts").textContent = pages.length + " discovered · " + pages.filter(p => p.matches?.length).length + " matches";
  if (event.kind === "error") throw new Error(event.message);
  if (event.kind === "done") byId("state").textContent = "Complete";
}

document.querySelector("form").onsubmit = async event => {
  event.preventDefault();
  byId("start").disabled = true;
  byId("spider").hidden = true;
  byId("map").classList.add("crawling");
  nodes.clear();
  columns.length = 0;
  selected = null;
  byId("edges").replaceChildren();
  document.querySelectorAll(".node").forEach(node => node.remove());
  byId("map").removeAttribute("style");
  byId("empty").hidden = true;
  byId("counts").textContent = "0 discovered · 0 matches";
  byId("detail").textContent = "Waiting for the first page…";
  byId("state").textContent = "Crawling…";
  try {
    const response = await fetch("/crawl", {method:"POST", body:JSON.stringify({
      url:byId("url").value, keywords:byId("keywords").value, limit:byId("limit").value
    })});
    if (!response.ok) throw new Error(response.statusText);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let pending = "";
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      const lines = (pending + value).split("\n");
      pending = lines.pop();
      for (const line of lines) receive(JSON.parse(line));
    }
    if (byId("state").textContent !== "Complete") throw new Error("Connection ended early");
  } catch (error) {
    byId("state").textContent = "Crawl failed";
    byId("detail").textContent = error.message;
  } finally {
    byId("map").classList.remove("crawling");
    byId("start").disabled = false;
  }
};

fetch("/config").then(response => response.json()).then(config => {
  byId("url").value = config.seed;
  byId("keywords").value = config.keywords.join(", ");
  byId("limit").value = config.limit;
  byId("start").disabled = false;
}).catch(() => { byId("state").textContent = "Could not load crawl settings"; });

function showProfile(show) {
  byId("crawlView").hidden = show;
  byId("profileView").hidden = !show;
  byId("profileTab").setAttribute("aria-pressed", String(show));
  byId("crawlTab").setAttribute("aria-pressed", String(!show));
  if (show) byId("handle").focus();
}
byId("profileTab").onclick = () => showProfile(true);
byId("crawlTab").onclick = () => showProfile(false);
if (location.hash === "#username") showProfile(true);

byId("profileForm").onsubmit = async event => {
  event.preventDefault();
  const panel = byId("profileResult");
  const username = byId("handle").value.trim();
  panel.textContent = "Checking Instagram…";
  byId("lookup").disabled = true;
  try {
    const response = await fetch("/profile", {method:"POST", body:JSON.stringify({username})});
    if (!response.ok) throw new Error("Lookup failed (" + response.status + ").");
    const profile = await response.json();
    const link = element("a", "Open @" + profile.handle + " on Instagram ↗");
    link.href = profile.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    panel.replaceChildren(element("h2", profile.title || "@" + profile.handle),
      element("p", profile.status));
    if (profile.description) panel.append(element("p", profile.description));
    panel.append(link);
  } catch (error) {
    panel.textContent = error.message;
  } finally {
    byId("lookup").disabled = false;
  }
};
