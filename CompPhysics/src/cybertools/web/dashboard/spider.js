"use strict";
// Procedural spider: eight legs solved with two-bone inverse kinematics and moved with an
// alternating tetrapod gait (four feet planted while the other four step). Drawn on a canvas.

const SPIDER_LEGS = [ // [hip angle, rest angle, reach] relative to the heading, right side; left side mirrors.
  [0.55, 0.62, 31], [1.15, 1.25, 33], [1.85, 1.95, 31], [2.45, 2.55, 30],
];
const GROUP_A = new Set([0, 2, 5, 7]);

class Spider {
  constructor({scale = 1, color = "#4ade80", glow = "rgba(74,222,128,.55)"} = {}) {
    this.scale = scale;
    this.color = color;
    this.glow = glow;
    this.x = 0; this.y = 0;
    this.heading = -Math.PI / 2;
    this.vx = 0; this.vy = 0;
    this.speed = 160;
    this.target = null;
    this.time = 0;
    this.thread = null;           // optional silk anchor {x, y}
    this.onArrive = null;
    this.legs = [];
    for (let side = 0; side < 2; side++) {
      for (const [hip, rest, reach] of SPIDER_LEGS) {
        const sign = side === 0 ? 1 : -1;
        this.legs.push({hip: hip * sign, rest: rest * sign, reach, foot: null, step: null, side: sign});
      }
    }
  }

  place(x, y, heading = this.heading) {
    this.x = x; this.y = y; this.heading = heading; this.vx = this.vy = 0;
    for (const leg of this.legs) { leg.foot = this.restPoint(leg, 0); leg.step = null; }
  }

  walkTo(x, y, onArrive = null) {
    this.target = {x, y};
    this.onArrive = onArrive;
  }

  restPoint(leg, lookahead) {
    const s = this.scale, a = this.heading + leg.rest;
    return {x: this.x + Math.cos(a) * leg.reach * s + this.vx * lookahead,
            y: this.y + Math.sin(a) * leg.reach * s + this.vy * lookahead};
  }

  hipPoint(leg) {
    const s = this.scale, a = this.heading + leg.hip;
    return {x: this.x + Math.cos(a) * 6 * s, y: this.y + Math.sin(a) * 6 * s};
  }

  update(dt) {
    if (dt <= 0) return;
    if (!this.legs[0].foot) this.place(this.x, this.y);
    this.time += dt;
    const s = this.scale;
    let moving = false;
    if (this.target) {
      const dx = this.target.x - this.x, dy = this.target.y - this.y;
      const dist = Math.hypot(dx, dy);
      if (dist < 1.5 * s) {
        this.target = null; this.vx = this.vy = 0;
        const done = this.onArrive; this.onArrive = null;
        done?.();
      } else {
        moving = true;
        let turn = Math.atan2(dy, dx) - this.heading;
        turn = Math.atan2(Math.sin(turn), Math.cos(turn));
        this.heading += Math.sign(turn) * Math.min(Math.abs(turn), 7 * dt);
        // Walk forward when roughly facing the goal; otherwise shuffle while turning.
        const facing = Math.max(0.25, Math.cos(turn));
        const speed = Math.min(this.speed * facing, dist / dt, this.speed * Math.max(0.35, Math.min(1, dist / (40 * s))));
        const a = Math.atan2(dy, dx);
        this.vx = Math.cos(a) * speed; this.vy = Math.sin(a) * speed;
        this.x += this.vx * dt; this.y += this.vy * dt;
      }
    } else { this.vx *= 0.8; this.vy *= 0.8; }

    // Gait: a leg may lift only while no leg of the other group is in the air.
    const airborne = this.legs.filter(l => l.step);
    const busyA = airborne.some(l => GROUP_A.has(this.legs.indexOf(l)));
    const busyB = airborne.some(l => !GROUP_A.has(this.legs.indexOf(l)));
    const duration = Math.max(0.07, Math.min(0.16, 16 * s / (Math.hypot(this.vx, this.vy) + 1)));
    this.legs.forEach((leg, i) => {
      if (leg.step) {
        leg.step.t = Math.min(1, leg.step.t + dt / leg.step.duration);
        const e = leg.step.t < 0.5 ? 2 * leg.step.t * leg.step.t : 1 - (-2 * leg.step.t + 2) ** 2 / 2;
        leg.foot = {x: leg.step.from.x + (leg.step.to.x - leg.step.from.x) * e,
                    y: leg.step.from.y + (leg.step.to.y - leg.step.from.y) * e};
        if (leg.step.t >= 1) leg.step = null;
        return;
      }
      const ideal = this.restPoint(leg, 0.12);
      const drift = Math.hypot(ideal.x - leg.foot.x, ideal.y - leg.foot.y);
      const inGroupA = GROUP_A.has(i);
      const allowed = inGroupA ? !busyB : !busyA;
      if (allowed && (drift > 13 * s || (!moving && drift > 4 * s))) {
        leg.step = {from: leg.foot, to: ideal, t: 0, duration};
      }
    });
  }

  knee(hip, foot, upper, lower) {
    const dx = foot.x - hip.x, dy = foot.y - hip.y;
    const d = Math.min(Math.hypot(dx, dy), upper + lower - 0.01) || 0.01;
    const base = Math.atan2(dy, dx);
    const bend = Math.acos(Math.max(-1, Math.min(1, (upper * upper + d * d - lower * lower) / (2 * upper * d))));
    // Two-bone IK has two solutions; keep the knee that points away from the body.
    const [a, b] = [base + bend, base - bend].map(angle => ({x: hip.x + Math.cos(angle) * upper, y: hip.y + Math.sin(angle) * upper}));
    return Math.hypot(a.x - this.x, a.y - this.y) >= Math.hypot(b.x - this.x, b.y - this.y) ? a : b;
  }

  draw(ctx, {alpha = 1} = {}) {
    if (!this.legs[0].foot) return;
    const s = this.scale;
    const moving = Math.hypot(this.vx, this.vy) > 2;
    const bob = moving ? Math.sin(this.time * 22) * 0.6 * s : 0;
    ctx.save();
    ctx.globalAlpha *= alpha;
    ctx.lineCap = "round"; ctx.lineJoin = "round";
    if (this.thread) {
      ctx.strokeStyle = "rgba(220,255,235,.35)";
      ctx.lineWidth = Math.max(0.6, 0.8 * s);
      ctx.beginPath(); ctx.moveTo(this.thread.x, this.thread.y);
      const back = this.heading + Math.PI;
      ctx.lineTo(this.x + Math.cos(back) * 16 * s, this.y + Math.sin(back) * 16 * s); ctx.stroke();
    }
    ctx.shadowColor = this.glow; ctx.shadowBlur = 10 * s;
    ctx.strokeStyle = this.color;
    for (const leg of this.legs) {
      const hip = this.hipPoint(leg);
      const lift = leg.step ? Math.sin(Math.PI * leg.step.t) : 0;
      // Lifted feet are drawn pulled slightly outward so the step reads in a top-down view.
      const foot = lift ? {x: leg.foot.x + (leg.foot.x - this.x) * 0.12 * lift, y: leg.foot.y + (leg.foot.y - this.y) * 0.12 * lift} : leg.foot;
      const upper = 18 * s, lower = 22 * s;
      const knee = this.knee(hip, foot, upper, lower);
      ctx.lineWidth = (2.3 + lift) * s;
      ctx.beginPath(); ctx.moveTo(hip.x, hip.y); ctx.lineTo(knee.x, knee.y); ctx.stroke();
      ctx.lineWidth = (1.6 + lift * 0.6) * s;
      ctx.beginPath(); ctx.moveTo(knee.x, knee.y); ctx.lineTo(foot.x, foot.y); ctx.stroke();
      ctx.fillStyle = this.color;
      ctx.beginPath(); ctx.arc(knee.x, knee.y, 1.3 * s, 0, Math.PI * 2); ctx.fill();
    }
    const fx = Math.cos(this.heading), fy = Math.sin(this.heading);
    const cx = this.x + fx * bob, cy = this.y + fy * bob;
    // Abdomen
    ctx.save();
    ctx.translate(cx - fx * 14 * s, cy - fy * 14 * s);
    ctx.rotate(this.heading);
    ctx.fillStyle = "#07130d"; ctx.lineWidth = 1.8 * s;
    ctx.beginPath(); ctx.ellipse(0, 0, 12 * s, 8.5 * s, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = this.color; ctx.globalAlpha *= 0.55; ctx.lineWidth = 1 * s;
    ctx.beginPath(); ctx.moveTo(-7 * s, 0); ctx.lineTo(7 * s, 0);
    ctx.moveTo(-3 * s, -4 * s); ctx.lineTo(-3 * s, 4 * s); ctx.moveTo(3 * s, -5 * s); ctx.lineTo(3 * s, 5 * s); ctx.stroke();
    ctx.restore();
    // Cephalothorax, fangs and eyes
    ctx.translate(cx, cy); ctx.rotate(this.heading);
    ctx.fillStyle = this.color;
    ctx.beginPath(); ctx.ellipse(0, 0, 7.5 * s, 6.5 * s, 0, 0, Math.PI * 2); ctx.fill();
    ctx.shadowBlur = 0;
    ctx.strokeStyle = this.color; ctx.lineWidth = 1.4 * s;
    ctx.beginPath(); ctx.moveTo(6 * s, -2.2 * s); ctx.lineTo(10 * s, -2.8 * s); ctx.moveTo(6 * s, 2.2 * s); ctx.lineTo(10 * s, 2.8 * s); ctx.stroke();
    ctx.fillStyle = "#04110a";
    for (const [ex, ey, r] of [[4.2, -2.2, 1.2], [4.2, 2.2, 1.2], [2.4, -3.4, 0.8], [2.4, 3.4, 0.8]]) {
      ctx.beginPath(); ctx.arc(ex * s, ey * s, r * s, 0, Math.PI * 2); ctx.fill();
    }
    ctx.restore();
  }
}
