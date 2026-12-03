/**
 * A run's resource timeline: its memory (and, where known, CPU) over time, with its steps, kept
 * beside its outputs as `resources.json` in its workflow folder, the same file native QSMxT
 * writes: `{"interval_s", "samples": [{"t", "rss_bytes", "cpu_cores"}], "steps": [{"name",
 * "start", "end"}]}` (times in seconds from the run's start). The page samples the runs it
 * starts: the process's WebAssembly memory every half second (a WebAssembly memory only grows,
 * so this is its peak so far); CPU is not known there (`cpu_cores` is null).
 */
import type { RunState } from "./runview.ts";
import type { Vfs } from "./vfs.ts";

export interface ResourceSample {
  t: number;
  rss_bytes: number;
  cpu_cores: number | null;
}

export interface Resources {
  interval_s: number;
  samples: ResourceSample[];
  steps: { name: string; start: number; end: number }[];
}

const INTERVAL_S = 0.5;

/** Samples a process's memory until it ends, then writes each of its runs' timelines. */
export function sampleProcess(vfs: Vfs, memory: () => number, exited: Promise<number>, state: () => RunState | undefined, runsOf: () => string[]): void {
  const started = performance.now();
  const samples: ResourceSample[] = [];
  const timer = setInterval(() => {
    samples.push({ t: +((performance.now() - started) / 1000).toFixed(2), rss_bytes: memory(), cpu_cores: null });
  }, INTERVAL_S * 1000);
  void exited.then(() => {
    clearInterval(timer);
    const s = state();
    if (!s || !samples.length) return;
    for (const run of runsOf()) {
      const dir = workflowDir(vfs, s.outputDir, run);
      if (!dir) continue;
      // The run's steps on the process's clock (its events' times are from the process's start).
      const steps = s.steps.filter((x) => x.run === run && !x.cached && x.seconds !== undefined)
        .map((x) => ({ name: x.label, start: +x.started.toFixed(2), end: +(x.started + (x.seconds ?? 0)).toFixed(2) }));
      const file: Resources = { interval_s: INTERVAL_S, samples, steps };
      try {
        vfs.writeFile(`${dir}/resources.json`, new TextEncoder().encode(JSON.stringify(file)));
      } catch {}
    }
  });
}

/** The folder of run `run` under `deriv`'s workflow (where its `.pipeline_state.json` is). */
export function workflowDir(vfs: Vfs, deriv: string, run: string): string | undefined {
  try {
    for (const [path] of vfs.walk(`${deriv}/workflow`)) {
      if (!path.endsWith("/.pipeline_state.json")) continue;
      try {
        const st = JSON.parse(new TextDecoder().decode(vfs.readFile(path))) as { run_key?: string };
        if (st.run_key === run) return path.slice(0, path.lastIndexOf("/"));
      } catch {}
    }
  } catch {}
  return undefined;
}

/** Run `run`'s timeline, if it has one. */
export function readResources(vfs: Vfs, deriv: string, run: string): Resources | undefined {
  const dir = workflowDir(vfs, deriv, run);
  if (!dir || !vfs.exists(`${dir}/resources.json`)) return undefined;
  try {
    return JSON.parse(new TextDecoder().decode(vfs.readFile(`${dir}/resources.json`))) as Resources;
  } catch {
    return undefined;
  }
}

const NS = "http://www.w3.org/2000/svg";

function svg<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Record<string, string | number>, text = ""): SVGElementTagNameMap[K] {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, String(v));
  if (text) e.textContent = text;
  return e;
}

/** Memory (GB) and, where known, CPU (cores) over time, the steps as bands, the peak marked. */
export function resourceChart(r: Resources): SVGSVGElement {
  const W = 640;
  const H = 200;
  const pad = { l: 44, r: 44, t: 26, b: 24 };
  const end = Math.max(r.samples.at(-1)?.t ?? 1, ...r.steps.map((s) => s.end), 1);
  const peak = r.samples.reduce((m, s) => (s.rss_bytes > m.rss_bytes ? s : m), r.samples[0]);
  const gbMax = Math.max(0.1, (peak?.rss_bytes ?? 0) / 1e9) * 1.1;
  const cpu = r.samples.some((s) => s.cpu_cores !== null);
  const cpuMax = Math.max(1, ...r.samples.map((s) => s.cpu_cores ?? 0)) * 1.1;
  const x = (t: number) => pad.l + (t / end) * (W - pad.l - pad.r);
  const yMem = (b: number) => H - pad.b - (b / 1e9 / gbMax) * (H - pad.t - pad.b);
  const yCpu = (c: number) => H - pad.b - (c / cpuMax) * (H - pad.t - pad.b);
  const chart = svg("svg", { viewBox: `0 0 ${W} ${H}`, class: "resource-chart", role: "img", "aria-label": "Memory over the run, with its steps" });
  r.steps.forEach((s, i) => {
    const band = svg("rect", { x: x(s.start), y: pad.t, width: Math.max(1, x(s.end) - x(s.start)), height: H - pad.t - pad.b, class: i % 2 ? "band odd" : "band" });
    band.append(svg("title", {}, `${s.name}: ${(s.end - s.start).toFixed(1)} s`));
    chart.append(band);
    if (x(s.end) - x(s.start) > 46) chart.append(svg("text", { x: x(s.start) + 3, y: pad.t - 6, class: "band-label" }, s.name));
  });
  const line = (y: (s: ResourceSample) => number, cls: string) => svg("polyline", { points: r.samples.map((s) => `${x(s.t).toFixed(1)},${y(s).toFixed(1)}`).join(" "), class: cls });
  chart.append(line((s) => yMem(s.rss_bytes), "mem"));
  if (cpu) chart.append(line((s) => yCpu(s.cpu_cores ?? 0), "cpu"));
  if (peak) {
    chart.append(svg("circle", { cx: x(peak.t), cy: yMem(peak.rss_bytes), r: 3.5, class: "peak" }));
    chart.append(svg("text", { x: Math.min(x(peak.t) + 6, W - pad.r - 60), y: yMem(peak.rss_bytes) - 6, class: "peak-label" }, `peak ${(peak.rss_bytes / 1e9).toFixed(2)} GB`));
  }
  chart.append(svg("text", { x: 4, y: pad.t + 8, class: "axis" }, `${gbMax.toFixed(1)} GB`), svg("text", { x: 4, y: H - pad.b, class: "axis" }, "0"));
  if (cpu) chart.append(svg("text", { x: W - pad.r + 4, y: pad.t + 8, class: "axis cpu-axis" }, `${cpuMax.toFixed(1)} cores`));
  chart.append(svg("text", { x: W - pad.r, y: H - 6, class: "axis", "text-anchor": "end" }, `${end.toFixed(0)} s`));
  return chart;
}
