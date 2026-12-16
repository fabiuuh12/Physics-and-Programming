// World-space feet remain stationary between swings. The rig has no browser dependencies.
export type Point = { x: number; y: number };
const clamp = (x: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, x));
const distance = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
export function joint(hip: Point, foot: Point, bend: number) {
  const angle = Math.atan2(foot.y - hip.y, foot.x - hip.x);
  const d = clamp(distance(hip, foot), 2.001, 57.999);
  const offset = Math.acos(
    clamp((30 ** 2 + d * d - 28 ** 2) / (60 * d), -1, 1),
  );
  return {
    x: hip.x + 30 * Math.cos(angle + bend * offset),
    y: hip.y + 30 * Math.sin(angle + bend * offset),
  };
}
type Leg = {
  side: number;
  row: number;
  group: number;
  foot: Point;
  start: Point;
  end: Point;
};
export class Spider {
  pos: Point;
  target: Point;
  angle = 0;
  speed = 0;
  legs: Leg[] = [];
  private group = 0;
  private phase = 1;
  private foothold?: (candidate: Point) => Point;
  constructor(point: Point, foothold?: (candidate: Point) => Point) {
    this.foothold = foothold;
    this.pos = { ...point };
    this.target = { ...point };
    for (const side of [-1, 1])
      for (let row = 0; row < 4; row++) {
        const foot = this.world(31 - row * 20, side * [32, 43, 43, 32][row]);
        this.legs.push({
          side,
          row,
          group: (row + Number(side > 0)) % 2,
          foot,
          start: foot,
          end: foot,
        });
      }
  }
  world(x: number, y: number): Point {
    const c = Math.cos(this.angle),
      s = Math.sin(this.angle);
    return { x: this.pos.x + c * x - s * y, y: this.pos.y + s * x + c * y };
  }
  hip(l: Leg) {
    return this.world(7 - l.row * 4, l.side * 4);
  }
  get arrived() {
    return distance(this.pos, this.target) < 1;
  }
  step(dt: number) {
    const dx = this.target.x - this.pos.x,
      dy = this.target.y - this.pos.y;
    const d = Math.hypot(dx, dy);
    const error =
      d > 0.5
        ? Math.atan2(
            Math.sin(Math.atan2(dy, dx) - this.angle),
            Math.cos(Math.atan2(dy, dx) - this.angle),
          )
        : 0;
    this.angle += clamp(error, -2.6 * dt, 2.6 * dt);
    const desired =
      Math.min(100, Math.sqrt(460 * d)) * Math.max(0, Math.cos(error));
    this.speed += clamp(desired - this.speed, -320 * dt, 230 * dt);
    const travel = Math.min(d, this.speed * dt);
    this.pos.x += travel * Math.cos(this.angle);
    this.pos.y += travel * Math.sin(this.angle);
    if (this.phase >= 1) {
      const homes = this.legs.map((l) =>
        this.world(
          31 - l.row * 20 + this.speed * 0.12,
          l.side * [32, 43, 43, 32][l.row],
        ),
      );
      if (this.legs.some((l, i) => distance(l.foot, homes[i]) > 7)) {
        this.group = 1 - this.group;
        this.phase = 0;
        this.legs.forEach((l, i) => {
          if (l.group === this.group) {
            l.start = { ...l.foot };
            l.end = this.foothold?.(homes[i]) ?? homes[i];
          }
        });
      }
    }
    if (this.phase < 1) {
      this.phase = Math.min(1, this.phase + dt / 0.14);
      const t = this.phase * this.phase * (3 - 2 * this.phase);
      for (const l of this.legs)
        if (l.group === this.group) {
          const lift = Math.sin(this.phase * Math.PI) * 3;
          l.foot = {
            x: l.start.x + (l.end.x - l.start.x) * t,
            y: l.start.y + (l.end.y - l.start.y) * t - lift,
          };
        }
    }
  }
}
export function drawSpider(
  ctx: CanvasRenderingContext2D,
  spider: Spider,
  color: string,
) {
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 1.7;
  ctx.shadowColor = color;
  ctx.shadowBlur = 5;
  for (const leg of spider.legs) {
    const hip = spider.hip(leg),
      knee = joint(hip, leg.foot, leg.side * (leg.row < 2 ? -1 : 1));
    ctx.beginPath();
    ctx.moveTo(hip.x, hip.y);
    ctx.lineTo(knee.x, knee.y);
    ctx.lineTo(leg.foot.x, leg.foot.y);
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(knee.x, knee.y, 2, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.translate(spider.pos.x, spider.pos.y);
  ctx.rotate(spider.angle);
  ctx.fillStyle = "#10272b";
  for (const [x, rx, ry] of [
    [-8, 12, 8],
    [7, 7, 6],
  ]) {
    ctx.beginPath();
    ctx.ellipse(x, 0, rx, ry, 0, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  }
  ctx.fillStyle = color;
  for (const y of [-2.5, 2.5]) {
    ctx.beginPath();
    ctx.arc(10, y, 1.4, 0, 2 * Math.PI);
    ctx.fill();
  }
  ctx.restore();
}
