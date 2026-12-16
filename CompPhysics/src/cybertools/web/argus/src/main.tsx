import { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import type { PDFDocumentProxy } from "pdfjs-dist";
import { Stage } from "./stage";
import { locate, openPDF, pdfPage, webPage } from "./documents";
import "pdfjs-dist/web/pdf_viewer.css";
import "./style.css";
import { Clock, Telemetry } from "./Telemetry";

type Mode = "Playground" | "PDF reader" | "Web crawl";
type Page = { title: string; text: string; url: string };
function App() {
  const [mode, setMode] = useState<Mode>("Playground");
  const [paused, setPaused] = useState(false),
    [speed, setSpeed] = useState(1),
    [color, setColor] = useState("#73f7c7");
  const [term, setTerm] = useState(""),
    [url, setUrl] = useState("https://www.nasa.gov/aeronautics/");
  const [status, setStatus] = useState("Click anywhere to set a destination.");
  const [title, setTitle] = useState("Walking surface"),
    [current, setCurrent] = useState(""),
    [counter, setCounter] = useState("");
  const [index, setIndex] = useState(0),
    [total, setTotal] = useState(0);
  const pane = useRef<HTMLDivElement>(null),
    paper = useRef<HTMLDivElement>(null),
    overlay = useRef<HTMLCanvasElement>(null);
  const stage = useRef<Stage | null>(null),
    doc = useRef<PDFDocumentProxy | null>(null),
    socket = useRef<WebSocket | null>(null);
  const highlightTerm = useRef("");
  const pages = useRef<Page[]>([]),
    pageIndex = useRef(0),
    session = useRef(0),
    revision = useRef(0),
    finished = useRef(false);
  const [events, setEvents] = useState<{ time: string; message: string }[]>([]);
  const log = (message: string) =>
    setEvents((previous) =>
      [
        { time: new Date().toISOString().slice(11, 19), message },
        ...previous,
      ].slice(0, 20),
    );
  useEffect(() => {
    log(status);
  }, [status]);
  const next = useRef<() => void>(() => {});
  useEffect(() => {
    stage.current = new Stage(
      overlay.current!,
      pane.current!,
      (i) => {
        const list = stage.current!.findings;
        setCurrent(list[i].text);
        setCounter(i + 1 + " / " + list.length);
      },
      () => next.current(),
    );
    return () => {
      stage.current?.destroy();
      socket.current?.close();
      void doc.current?.destroy();
    };
  }, []);
  useEffect(() => {
    if (stage.current) Object.assign(stage.current, { paused, speed, color });
  }, [paused, speed, color]);
  function reset() {
    session.current++;
    revision.current++;
    socket.current?.close();
    socket.current = null;
    void doc.current?.destroy();
    doc.current = null;
    pages.current = [];
    pageIndex.current = 0;
    finished.current = false;
    setIndex(0);
    setTotal(0);
    setCurrent("");
    setCounter("");
    setTitle("Walking surface");
    paper.current!.replaceChildren();
    stage.current!.load([]);
    stage.current!.walk({
      x: pane.current!.clientWidth / 2,
      y: pane.current!.clientHeight / 2,
    });
  }
  async function display(i: number) {
    const id = ++revision.current;
    pageIndex.current = i;
    finished.current = false;
    setIndex(i);
    stage.current!.load([]);
    try {
      let sheet: HTMLElement;
      if (doc.current) {
        setTitle("Page " + (i + 1));
        sheet = await pdfPage(
          doc.current,
          i + 1,
          Math.min(920, Math.max(300, pane.current!.clientWidth)),
        );
      } else {
        const item = pages.current[i];
        if (!item) return;
        setTitle(item.title || item.url);
        sheet = webPage(item.title, item.text, item.url);
        sheet.style.width =
          Math.min(920, Math.max(300, pane.current!.clientWidth)) + "px";
      }
      if (id !== revision.current) return;
      paper.current!.replaceChildren(sheet);
      const items = locate(sheet, highlightTerm.current);
      setCurrent(items.length ? "" : "No extractable text");
      setCounter("");
      stage.current!.load(items);
      if (!items.length) {
        finished.current = true;
        setStatus("No text found on this page. Use Next to continue.");
      }
    } catch (error) {
      if (id === revision.current) setStatus(String(error));
    }
  }
  next.current = () => {
    finished.current = true;
    const count = doc.current?.numPages ?? pages.current.length;
    if (pageIndex.current + 1 < count) void display(pageIndex.current + 1);
  };
  async function read(file: File) {
    reset();
    const id = session.current;
    setStatus("Opening " + file.name);
    try {
      const pdf = await openPDF(file);
      if (id !== session.current) {
        await pdf.destroy();
        return;
      }
      doc.current = pdf;
      setTotal(pdf.numPages);
      setStatus(file.name);
      await display(0);
    } catch (error) {
      if (id === session.current) setStatus(String(error));
    }
  }
  function crawl() {
    reset();
    const id = session.current;
    const ws = new WebSocket("ws://" + location.host + "/events");
    socket.current = ws;
    setStatus("Connecting to crawler…");
    let ended = false;
    ws.onopen = () => ws.send(JSON.stringify({ url, term, limit: 10 }));
    ws.onmessage = ({ data }) => {
      if (session.current !== id) return;
      const event = JSON.parse(data);
      if (event.kind === "status") setStatus(event.status + " · " + event.url);
      if (event.kind === "page") {
        pages.current.push(event);
        setTotal(pages.current.length);
        if (pages.current.length === 1 || finished.current)
          void display(pages.current.length - 1);
      }
      if (event.kind === "done" || event.kind === "error") {
        ended = true;
        setStatus(
          event.message ||
            "Crawl complete · " + pages.current.length + " HTML pages",
        );
      }
    };
    ws.onclose = () => {
      if (id === session.current && !ended)
        setStatus("Crawler connection closed before completion.");
    };
  }
  return (
    <>
      <header>
        <b className="mission-icon">⌖</b>
        <b>Mission Control</b>
        <span className="online">● LOCAL</span>
        <Clock />
      </header>
      <nav aria-label="Workspace">
        <div className="brand">
          <i aria-hidden="true">◍</i>
          <div>
            <strong>ARGUS</strong>
            <small>Crawl operations</small>
          </div>
        </div>
        {(["Playground", "PDF reader", "Web crawl"] as Mode[]).map((name) => (
          <button
            key={name}
            aria-pressed={name === mode}
            onClick={() => {
              if (name === mode) return;
              reset();
              setMode(name);
              setStatus(
                name === "Playground"
                  ? "Click anywhere to set a destination."
                  : name === "PDF reader"
                    ? "Choose a PDF to follow its text."
                    : "Enter a starting page to follow its extracted text.",
              );
            }}
          >
            <i aria-hidden="true">
              {{ Playground: "◎", "PDF reader": "▤", "Web crawl": "⌘" }[name]}
            </i>
            {name}
          </button>
        ))}
        <div className="station">
          <span>●</span> Local station
          <br />
          <small>Browser workspace</small>
        </div>
      </nav>
      <main>
        <aside>
          <Telemetry stage={stage} paused={paused} />
          <section className="controls panel">
            <h2>Playback control</h2>
            {mode !== "Playground" && (
              <label>
                Highlight term
                <input
                  value={term}
                  placeholder="Optional keyword"
                  onChange={(e) => {
                    highlightTerm.current = e.target.value;
                    setTerm(e.target.value);
                  }}
                  onBlur={() => {
                    if (total) void display(pageIndex.current);
                  }}
                />
              </label>
            )}
            {mode === "PDF reader" && (
              <label>
                Document
                <input
                  type="file"
                  accept=".pdf,application/pdf"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) void read(file);
                    e.target.value = "";
                  }}
                />
              </label>
            )}
            {mode === "Web crawl" && (
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  crawl();
                }}
              >
                <label>
                  Starting URL
                  <input
                    required
                    type="url"
                    value={url}
                    onChange={(e) => setUrl(e.target.value)}
                  />
                </label>
                <button>Launch crawl</button>
              </form>
            )}

            <label>
              Animation speed <output>{speed}×</output>
              <input
                aria-label="Animation speed"
                type="range"
                min=".25"
                max="3"
                step=".25"
                value={speed}
                onChange={(e) => setSpeed(+e.target.value)}
              />
            </label>
            <label className="inline">
              Skeleton color
              <input
                type="color"
                value={color}
                onChange={(e) => setColor(e.target.value)}
              />
            </label>
            <button onClick={() => setPaused(!paused)}>
              {paused ? "Resume" : "Pause"}
            </button>
            {total > 0 && (
              <div className="pager">
                <button
                  disabled={index === 0}
                  onClick={() => void display(index - 1)}
                >
                  Previous
                </button>
                <output>
                  {index + 1}/{total}
                </output>
                <button
                  disabled={index + 1 >= total}
                  onClick={() => void display(index + 1)}
                >
                  Next
                </button>
              </div>
            )}

            {current && (
              <section>
                <small>Extraction {counter}</small>
                <p>{current}</p>
              </section>
            )}
          </section>
        </aside>
        <section className="instrument panel">
          <div className="heading">
            <div>
              <small>
                {mode === "Playground" ? "Spider playground" : mode}
              </small>
              <h1>{mode === "Playground" ? "ARGUS Spider" : title}</h1>
            </div>
            <small>
              {paused
                ? "Paused"
                : mode === "Playground"
                  ? "Click to walk"
                  : "Document view"}
            </small>
          </div>
          <div
            className={"stage " + (mode === "Playground" ? " planetary" : "")}
          >
            {mode === "Playground" && (
              <div className="scene" aria-hidden="true">
                <div className="globe" />
                <div className="orbit-line" />
              </div>
            )}
            <div
              className="pane"
              ref={pane}
              onPointerDown={(e) => {
                if (mode !== "Playground") return;
                const box = e.currentTarget.getBoundingClientRect();
                const x = e.clientX - box.left + e.currentTarget.scrollLeft;
                const y = e.clientY - box.top + e.currentTarget.scrollTop;
                stage.current!.walk({ x, y });
                log(
                  "Destination set · " +
                    Math.round(x) +
                    ", " +
                    Math.round(y) +
                    " px",
                );
              }}
            >
              <div ref={paper} />
            </div>
            <canvas ref={overlay} aria-label="Procedural eight-legged spider" />
          </div>
        </section>
        <section className="panel activity">
          <h2>
            Recent events <small>UTC</small>
          </h2>
          <ol>
            {events.map((entry, i) => (
              <li key={i}>
                <time>{entry.time}</time>
                <span>{entry.message}</span>
              </li>
            ))}
          </ol>
        </section>
        <section className="panel imagery">
          <h2>Surface imagery</h2>
          <div className="image-strip" />
          <a
            href="https://science.nasa.gov/resource/blue-marble-2002/"
            target="_blank"
            rel="noreferrer"
          >
            Western hemisphere · NASA Blue Marble ↗
          </a>
        </section>
        <section className="panel report">
          <h2>Mission status</h2>
          <dl>
            <dt>Workspace</dt>
            <dd>{mode}</dd>
            <dt>Animation</dt>
            <dd>{paused ? "Paused" : "Running"}</dd>
            <dt>Pages loaded</dt>
            <dd>{total}</dd>
          </dl>
          <p role="status">{status}</p>
        </section>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
