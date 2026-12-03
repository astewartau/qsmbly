/**
 * The run view's Pipeline and Methods tabs: the selected run's steps with their times, the
 * warnings, and the pipeline QSMxT drew (the SVG it writes beside its Mermaid graph: the run's
 * own, else the dataset's), in the page's colours; and the methods text, rendered, with Copy.
 */
import DOMPurify from "dompurify";
import { marked } from "marked";
import type { RunState } from "./runview.ts";
import type { Vfs } from "./vfs.ts";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

export function seconds(s: number): string {
  return s < 60 ? `${s.toFixed(1)} s` : `${Math.floor(s / 60)} min ${Math.round(s % 60)} s`;
}

/** The graph's colours in the page's (its own stylesheet is for a white page). */
const GRAPH_THEME = `
:host { display: block; }
svg { max-width: 100%; height: auto; font-family: system-ui, sans-serif; }
.bg { fill: transparent; }
.g-group rect { fill: rgb(157 107 255 / 0.06); stroke: #2c313b; }
.g-group text { fill: #8a92a0; }
.g-edge path { stroke: #6b7385; }
#g-arrow path { fill: #6b7385; }
.g-label rect { fill: #111318; opacity: 0.9; }
.g-label text, .g-key text, .g-node text, .g-node text.note { fill: #b7bdc8; }
.g-node rect.box { fill: #1a1d24; stroke: #4a5160; }
.g-node text.title, .g-node text.algorithm { fill: #e6e8ec; }
.g-node text.when { fill: #8a92a0; }
.g-node text.run { fill: #b79cff; }
.g-node .model rect { fill: rgb(157 107 255 / 0.12); stroke: #9d6bff; }
.g-node .model text { fill: #cdb4ff; }
`;

/** The pipeline graph QSMxT wrote for `run` (its own, as it ran), else the dataset's. */
export function graphOf(vfs: Vfs, state: RunState, run: string | undefined): string | undefined {
  const all: string[] = [];
  try {
    for (const [path] of vfs.walk(state.outputDir)) if (path.endsWith("_pipeline.svg") || path.endsWith("/pipeline.svg")) all.push(path);
  } catch {}
  const tokens = (run ?? "").split("_").filter((t) => t.includes("-"));
  const own = run ? all.filter((p) => {
    const name = p.split("/").pop()!;
    return tokens.length > 0 && tokens.every((t) => name.includes(t)) || p.includes(`/${run}/`);
  }) : [];
  return own.find((p) => p.includes("desc-ran")) ?? own[0] ?? all.find((p) => p.endsWith(`${state.outputDir}/pipeline.svg`)) ?? all[0];
}

/** The Pipeline tab's content for `run`. */
export function pipelinePanel(vfs: Vfs, state: RunState, run: string | undefined): HTMLElement {
  const panel = el("div", "run-pipeline");
  const one = state.runs.length > 1 ? run : undefined;
  const ran = state.steps.filter((x) => !x.cached && x.seconds !== undefined && !x.failed && (!one || x.run === one));
  if (ran.length) {
    const total = ran.reduce((n, x) => n + x.seconds!, 0);
    const cached = state.steps.filter((x) => x.cached && (!one || x.run === one)).length;
    panel.append(el("h3", "", `Steps${one ? ` · ${one.replace(/_/g, " · ")}` : ""} · ${seconds(total)}${cached ? ` · ${cached} cached` : ""}`));
    const table = el("table", "run-timings");
    const slowest = Math.max(...ran.map((x) => x.seconds!));
    for (const step of ran) {
      const row = table.insertRow();
      row.insertCell().textContent = step.label;
      const bar = row.insertCell();
      const fill = el("span", "bar");
      fill.style.width = `${Math.max(2, (100 * step.seconds!) / slowest)}%`;
      bar.append(fill);
      row.insertCell().textContent = seconds(step.seconds!);
    }
    panel.append(table);
  } else {
    panel.append(el("p", "muted", state.finished ? "No step times recorded." : "Steps appear here as the run goes."));
  }
  if (state.warnings.length) {
    panel.append(el("h3", "", `Warnings · ${state.warnings.length}`));
    const list = el("ul", "run-warning-list");
    list.append(...state.warnings.map((w) => el("li", "", w)));
    panel.append(list);
  }
  const graph = graphOf(vfs, state, run);
  if (graph) {
    panel.append(el("h3", "", graph.includes("desc-ran") ? "Pipeline, as it ran" : "Pipeline"));
    const host = el("div", "run-graph");
    const root = host.attachShadow({ mode: "open" });
    try {
      const svg = new TextDecoder().decode(vfs.readFile(graph));
      const style = document.createElement("style");
      style.textContent = GRAPH_THEME;
      const body = document.createElement("div");
      body.innerHTML = DOMPurify.sanitize(svg, { USE_PROFILES: { svg: true, svgFilters: true }, ADD_TAGS: ["style"] });
      // Its own sheet first, the page's colours over it.
      root.append(body, style);
    } catch {
      root.append("The pipeline graph could not be read.");
    }
    panel.append(host);
  }
  return panel;
}

/** The Methods tab's content: the methods text, rendered, with Copy. */
export function methodsPanel(vfs: Vfs, state: RunState, note: (text: string) => void): HTMLElement {
  const panel = el("div", "run-methods-tab");
  const path = state.finished?.methods;
  if (!path) {
    panel.append(el("p", "muted", state.finished ? "QSMxT wrote no methods text for these results." : "The methods text is written when the run finishes."));
    return panel;
  }
  let text = "";
  try {
    text = new TextDecoder().decode(vfs.readFile(path));
  } catch {
    panel.append(el("p", "muted", `${path} could not be read.`));
    return panel;
  }
  const bar = el("div", "run-methods-bar");
  const copy = el("button", "run-copy", "Copy");
  copy.type = "button";
  copy.title = "Copy the methods text (Markdown, with its references)";
  copy.addEventListener("click", () => void navigator.clipboard?.writeText(text).then(() => note("Methods text copied"), () => note("Could not copy")));
  bar.append(el("span", "muted", "Written by QSMxT to methods.md"), copy);
  const body = el("div", "markdown run-methods");
  body.innerHTML = DOMPurify.sanitize(marked.parse(text, { async: false }));
  panel.append(bar, body);
  return panel;
}
