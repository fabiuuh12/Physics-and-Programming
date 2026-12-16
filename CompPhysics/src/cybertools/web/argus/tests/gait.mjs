import assert from "node:assert/strict";
import { test } from "node:test";
import { Spider, joint } from "../src/spider.ts";

test("turns and walks with alternating stance feet and consistent segment lengths", () => {
  const rig = new Spider({ x: 180, y: 180 });
  assert.equal(rig.legs.length, 8);
  const swingGroups = new Set();
  for (const target of [
    { x: 390, y: 100 },
    { x: 65, y: 240 },
  ]) {
    rig.target = target;
    for (let frame = 0; frame < 650; frame++) {
      const before = rig.legs.map((leg) => ({ ...leg.foot }));
      rig.step(1 / 120);
      const moving = rig.legs.filter(
        (leg, i) =>
          Math.hypot(leg.foot.x - before[i].x, leg.foot.y - before[i].y) > 1e-6,
      );
      assert.ok(moving.length <= 4);
      assert.ok(new Set(moving.map((leg) => leg.group)).size <= 1);
      for (const leg of moving) swingGroups.add(leg.group);
      for (const leg of rig.legs) {
        const hip = rig.hip(leg);
        const knee = joint(hip, leg.foot, leg.side * (leg.row < 2 ? -1 : 1));
        assert.ok(
          Math.abs(Math.hypot(hip.x - knee.x, hip.y - knee.y) - 30) < 0.01,
        );
        assert.ok(
          Math.abs(Math.hypot(leg.foot.x - knee.x, leg.foot.y - knee.y) - 28) <
            0.01,
        );
      }
    }
    assert.ok(rig.arrived);
  }
  assert.equal(swingGroups.size, 2);
});
