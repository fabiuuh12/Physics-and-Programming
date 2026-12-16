import { Spider, drawSpider, type Point } from "./spider";

export type Finding = Point & { width: number; height: number; text: string };
export class Stage {
  rig: Spider;
  paused = false;
  speed = 1;
  color = "#73f7c7";
  findings: Finding[] = [];
  private cursor = 0;
  private elapsed = 0;
  private hold = 0;
  private frame = 0;
  private last = 0;
  private follow = false;
  private finished = false;
  private observer: ResizeObserver;
  private links: [Finding, Finding][] = [];
  constructor(
    private canvas: HTMLCanvasElement,
    private pane: HTMLElement,
    private update: (index: number) => void,
    private complete: () => void,
  ) {
    this.rig = new Spider({
      x: pane.clientWidth / 2,
      y: pane.clientHeight / 2,
    });
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(pane);
    this.resize();
    this.frame = requestAnimationFrame(this.tick);
  }
  private resize() {
    const ratio = Math.min(devicePixelRatio, 2);
    this.canvas.style.width = this.pane.clientWidth + "px";
    this.canvas.style.height = this.pane.clientHeight + "px";
    this.canvas.width = Math.round(this.pane.clientWidth * ratio);
    this.canvas.height = Math.round(this.pane.clientHeight * ratio);
  }
  walk(p: Point) {
    this.follow = false;
    this.rig.target = p;
  }
  load(items: Finding[]) {
    this.findings = items;
    this.links = [];
    this.cursor = 0;
    this.hold = 0;
    this.finished = false;
    this.follow = items.length > 0;
    this.pane.scrollTo(0, 0);
    this.rig = new Spider({
      x: this.pane.clientWidth / 2,
      y: Math.min(100, this.pane.clientHeight / 2),
    });
    const previous = new Map<string, Finding>();
    for (const item of items) {
      const key = item.text.toLowerCase();
      const other = previous.get(key);
      if (other) this.links.push([other, item]);
      previous.set(key, item);
    }
    if (this.follow) this.next();
  }
  private next() {
    const f = this.findings[this.cursor];
    this.rig.target = { x: f.x + f.width / 2, y: f.y + f.height / 2 };
    this.update(this.cursor);
  }
  private tick = (now: number) => {
    const dt = Math.min(0.05, (now - (this.last || now)) / 1000) * this.speed;
    this.last = now;
    if (!this.paused) {
      this.elapsed += dt;
      for (let left = dt; left > 0; left -= 1 / 120)
        this.rig.step(Math.min(left, 1 / 120));
      if (this.follow) {
        const nearEdge = this.rig.pos.y - this.pane.scrollTop;
        if (
          nearEdge > this.pane.clientHeight * 0.75 ||
          nearEdge < this.pane.clientHeight * 0.2
        )
          this.pane.scrollTop +=
            (this.rig.pos.y -
              this.pane.clientHeight / 2 -
              this.pane.scrollTop) *
            Math.min(1, dt * 7);
        this.pane.scrollLeft = Math.max(
          0,
          this.rig.pos.x - this.pane.clientWidth / 2,
        );
        if (this.rig.arrived) {
          this.hold += dt;
          if (this.hold > 0.45) {
            this.hold = 0;
            if (this.cursor + 1 < this.findings.length) {
              this.cursor++;
              this.next();
            } else if (!this.finished) {
              this.finished = true;
              this.follow = false;
              this.complete();
            }
          }
        }
      }
    }
    this.draw();
    this.frame = requestAnimationFrame(this.tick);
  };
  private draw() {
    const ctx = this.canvas.getContext("2d")!;
    const scale = this.canvas.width / (this.pane.clientWidth || 1);
    ctx.setTransform(scale, 0, 0, scale, 0, 0);
    ctx.clearRect(0, 0, this.pane.clientWidth, this.pane.clientHeight);
    ctx.translate(-this.pane.scrollLeft, -this.pane.scrollTop);
    const seen = this.findings.slice(0, this.cursor + 1);
    const visited = new Set(seen);
    ctx.strokeStyle = this.color;
    ctx.globalAlpha = 0.55;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (const [a, b] of this.links)
      if (visited.has(b)) {
        ctx.moveTo(a.x, a.y);
        ctx.quadraticCurveTo(
          (a.x + b.x) / 2 + 18,
          (a.y + b.y) / 2 + 12,
          b.x,
          b.y,
        );
      }
    ctx.stroke();
    ctx.fillStyle = this.color;
    for (const item of seen) {
      ctx.globalAlpha =
        item === seen.at(-1) ? 0.32 + 0.1 * Math.sin(this.elapsed * 5) : 0.19;
      ctx.fillRect(item.x, item.y, item.width, item.height);
    }
    ctx.globalAlpha = 1;
    if (!this.rig.arrived) {
      ctx.beginPath();
      ctx.arc(this.rig.target.x, this.rig.target.y, 6, 0, 2 * Math.PI);
      ctx.stroke();
    }
    drawSpider(ctx, this.rig, this.color);
  }
  destroy() {
    cancelAnimationFrame(this.frame);
    this.observer.disconnect();
  }
}
