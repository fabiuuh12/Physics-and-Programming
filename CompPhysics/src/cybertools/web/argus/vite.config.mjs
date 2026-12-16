import { defineConfig } from "vite";
import { WebSocketServer } from "ws";
import { spawn } from "node:child_process";
import { createInterface } from "node:readline";
import { fileURLToPath } from "node:url";

function attach(server) {
  const hub = new WebSocketServer({ noServer: true, maxPayload: 8192 });
  server.httpServer.on("upgrade", (req, socket, head) => {
    if (req.url !== "/events") return;
    const host = req.headers.host || "";
    if (
      !/^(127\.0\.0\.1|localhost):\d+$/.test(host) ||
      req.headers.origin !== "http://" + host
    ) {
      socket.destroy();
      return;
    }
    hub.handleUpgrade(req, socket, head, (ws) => hub.emit("connection", ws));
  });
  hub.on("connection", (ws) => {
    ws.once("message", (raw) => {
      let options;
      try {
        options = JSON.parse(raw.toString());
        const url = new URL(options.url);
        if (
          !["http:", "https:"].includes(url.protocol) ||
          typeof options.term !== "string" ||
          !Number.isInteger(options.limit) ||
          options.limit < 1 ||
          options.limit > 100
        )
          throw Error();
      } catch {
        ws.close(1008, "Invalid crawl options");
        return;
      }
      const process = spawn(
        "python3",
        ["-B", fileURLToPath(new URL("./bridge.py", import.meta.url))],
        { stdio: ["pipe", "pipe", "inherit"] },
      );
      process.stdin.on("error", () => {});
      process.stdin.end(JSON.stringify(options));
      const lines = createInterface({ input: process.stdout });
      lines.on("line", (line) => {
        if (ws.readyState === 1) ws.send(line);
      });
      ws.once("close", () => process.kill());
      process.on("error", () => ws.close(1011, "Python crawler unavailable"));
      process.on("close", (code) => ws.close(code === 0 ? 1000 : 1011));
    });
  });
}
export default defineConfig({
  plugins: [
    {
      name: "argus-crawler",
      configureServer: attach,
      configurePreviewServer: attach,
    },
  ],
});
