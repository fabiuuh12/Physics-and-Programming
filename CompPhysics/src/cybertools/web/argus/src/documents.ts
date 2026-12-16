import type { PDFDocumentProxy } from "pdfjs-dist";
import type { Finding } from "./stage";

export async function openPDF(file: File) {
  const pdf = await import("pdfjs-dist");
  pdf.GlobalWorkerOptions.workerSrc = (
    await import("pdfjs-dist/build/pdf.worker.min.mjs?url")
  ).default;
  return pdf.getDocument({ data: await file.arrayBuffer() }).promise;
}
export async function pdfPage(
  doc: PDFDocumentProxy,
  pageNumber: number,
  width: number,
) {
  const { TextLayer } = await import("pdfjs-dist");
  const page = await doc.getPage(pageNumber);
  const viewport = page.getViewport({
    scale: width / page.getViewport({ scale: 1 }).width,
  });
  const sheet = document.createElement("div");
  sheet.className = "sheet";
  sheet.style.width = viewport.width + "px";
  sheet.style.height = viewport.height + "px";
  sheet.style.setProperty("--total-scale-factor", String(viewport.scale));
  sheet.style.setProperty("--scale-factor", String(viewport.scale));
  const paper = document.createElement("canvas");
  paper.width = Math.ceil(viewport.width);
  paper.height = Math.ceil(viewport.height);
  const layer = document.createElement("div");
  layer.className = "textLayer";
  sheet.append(paper, layer);
  await Promise.all([
    page.render({ canvas: paper, viewport }).promise,
    new TextLayer({
      textContentSource: await page.getTextContent(),
      container: layer,
      viewport,
    }).render(),
  ]);
  return sheet;
}
export function webPage(title: string, text: string, url: string) {
  const sheet = document.createElement("article");
  sheet.className = "reading";
  const source = document.createElement("a");
  source.href = url;
  source.textContent = url;
  source.target = "_blank";
  source.rel = "noopener";
  const heading = document.createElement("h2");
  heading.textContent = title;
  const body = document.createElement("p");
  body.textContent = text;
  sheet.append(source, heading, body);
  return sheet;
}
export function locate(sheet: HTMLElement, term: string): Finding[] {
  const findings: Finding[] = [];
  const root = sheet.querySelector(".textLayer") || sheet;
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const base = sheet.getBoundingClientRect();
  const escaped = term.trim().replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(
    [escaped, "[-+]?\\d+(?:[.,]\\d+)*%?"].filter(Boolean).join("|"),
    "giu",
  );
  const fallback: Finding[] = [];
  while (walker.nextNode() && findings.length < 100) {
    const node = walker.currentNode as Text;
    if (node.parentElement?.closest("a")) continue;
    const measure = (match: RegExpMatchArray) => {
      const range = document.createRange();
      range.setStart(node, match.index!);
      range.setEnd(node, match.index! + match[0].length);
      const rect = range.getBoundingClientRect();
      return {
        x: rect.x - base.x,
        y: rect.y - base.y,
        width: rect.width,
        height: rect.height,
        text: match[0],
      };
    };
    for (const hit of node.data.matchAll(pattern)) {
      findings.push(measure(hit));
      if (findings.length === 100) break;
    }
    const first = node.data.match(/\S+(?:\s+\S+){0,4}/u);
    if (first && fallback.length < 100) fallback.push(measure(first));
  }
  return (findings.length ? findings : fallback).filter(
    (f) => f.width > 0 && f.height > 0,
  );
}
