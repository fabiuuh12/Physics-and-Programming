import { useEffect, useState, type RefObject } from "react";
import type { Stage } from "./stage";

export function Clock() {
  const [now, setNow] = useState(new Date());
  useEffect(() => {
    const timer = setInterval(() => setNow(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <time>{now.toISOString().slice(0, 19).replace("T", " ")} UTC</time>;
}
export function Telemetry({
  stage,
  paused,
}: {
  stage: RefObject<Stage | null>;
  paused: boolean;
}) {
  const [data, setData] = useState({
    x: 0,
    y: 0,
    v: 0,
    angle: 0,
    history: [0],
  });
  useEffect(() => {
    const timer = setInterval(() => {
      const rig = stage.current?.rig;
      if (!rig) return;
      const v = paused ? 0 : rig.speed * (stage.current?.speed ?? 1);
      setData((old) => ({
        x: rig.pos.x,
        y: rig.pos.y,
        v,
        angle: ((((rig.angle * 180) / Math.PI) % 360) + 360) % 360,
        history: [...old.history.slice(-47), v],
      }));
    }, 250);
    return () => clearInterval(timer);
  }, [stage, paused]);
  const points = data.history
    .map((v, i) =>
      [(48 - data.history.length + i) * 4, 38 - Math.min(36, v * 0.12)].join(
        ",",
      ),
    )
    .join(" ");
  return (
    <section className="panel telemetry">
      <h2>Motion telemetry</h2>
      <dl>
        <dt>Horizontal position</dt>
        <dd>{data.x.toFixed(1)} px</dd>
        <dt>Vertical position</dt>
        <dd>{data.y.toFixed(1)} px</dd>
        <dt>Heading</dt>
        <dd>{data.angle.toFixed(1)}°</dd>
        <dt>Velocity</dt>
        <dd>{data.v.toFixed(1)} px/s</dd>
      </dl>
      <svg
        viewBox="0 0 192 42"
        preserveAspectRatio="none"
        role="img"
        aria-label="Velocity over the last twelve seconds"
      >
        <polyline
          points={points}
          fill="none"
          stroke="currentColor"
          strokeWidth="1.5"
        />
      </svg>
    </section>
  );
}
