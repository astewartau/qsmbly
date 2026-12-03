/**
 * The QC grid: one slice of every run's χ map, side by side, for checking many runs at a glance.
 * One window/level, plane and slice for every tile: each tile is cropped to its run's brain mask
 * (with a margin) and starts at the mask's centre, the slider moving every tile from there; the
 * mask's outer edge can be drawn over it (off at first); a ✗ tile
 * for a run that failed and ● for one with a mask edited by hand. A click opens that run in the
 * results view.
 *
 * Tiles are small 2D canvases (no WebGL context each), drawn only when they scroll into view,
 * from volumes read once and kept a while (a few at a time), so fifty runs or more stay usable.
 * The source is a run view's state, so a sweep's variant can be a grid of its own.
 */
import type { View } from "../app/viewers.ts";
import { customMasks } from "./datamodel.ts";
import { axisOf, maskExtent, outerEdge, readNifti, sliceAt, type Plane, type Volume } from "./nifti.ts";
import { runLabel } from "./runhead.ts";
import { chiMap, runStatus, type Output, type RunState } from "./runview.ts";
import type { Vfs } from "./vfs.ts";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

export interface GridHost {
  vfs: Vfs;
  /** Opens run `run` in the results view. */
  open(run: string): void;
}

/** Volumes kept read (χ maps and masks): the most recently drawn. */
const KEEP = 24;
/** A tile's canvas, in pixels (square). */
const TILE = 256;
const KEY = "qsmxt-qc-grid";

interface Settings {
  plane: Plane;
  fraction: number;
  min: number;
  max: number;
  outline: boolean;
}

export class QcGrid implements View {
  readonly element = el("div", "qc-grid");
  private readonly tiles = el("div", "qc-tiles");
  private readonly volumes = new Map<string, Volume | null>();
  private readonly observer: IntersectionObserver;
  private readonly visible = new Set<HTMLElement>();
  private settings: Settings = { plane: "axial", fraction: 0.5, min: -0.1, max: 0.1, outline: false };
  private queue: Promise<void> = Promise.resolve();
  private drawn = new WeakMap<HTMLElement, string>();

  constructor(private readonly host: GridHost, private readonly state: RunState) {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<Settings> | null;
      if (saved) this.settings = { ...this.settings, ...saved, outline: false };
      // The outline is off unless turned on in this session.
      this.settings.outline = sessionStorage.getItem(`${KEY}-outline`) === "1";
    } catch {}
    this.observer = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (e.isIntersecting) this.visible.add(e.target as HTMLElement);
        else this.visible.delete(e.target as HTMLElement);
      }
      this.drawVisible();
    }, { root: this.tiles, rootMargin: "200px" });
    this.element.append(this.toolbar(), this.tiles);
    this.build();
  }

  private save(): void {
    try {
      localStorage.setItem(KEY, JSON.stringify(this.settings));
      sessionStorage.setItem(`${KEY}-outline`, this.settings.outline ? "1" : "0");
    } catch {}
  }

  private toolbar(): HTMLElement {
    const bar = el("div", "qc-bar");
    const s = this.state;
    const failed = s.runs.filter((r) => runStatus(s, r) === "failed").length;
    bar.append(el("span", "qc-count", `${s.runs.length} runs${failed ? ` · ${failed} failed` : ""}${s.variant ? ` · ${s.variant}` : ""}`));
    const planes = el("span", "viewer-look-group");
    for (const [plane, label] of [["axial", "Axial"], ["coronal", "Coronal"], ["sagittal", "Sagittal"]] as const) {
      const b = el("button", `viewer-look-button${this.settings.plane === plane ? " on" : ""}`, label);
      b.type = "button";
      b.addEventListener("click", () => {
        this.settings.plane = plane;
        for (const x of planes.children) x.classList.toggle("on", x === b);
        this.changed();
      });
      planes.append(b);
    }
    const sliceBox = el("label", "qc-field");
    const range = el("input", "qc-range");
    range.type = "range";
    range.min = "0";
    range.max = "100";
    range.value = String(Math.round(this.settings.fraction * 100));
    range.setAttribute("aria-label", "Slice");
    range.addEventListener("input", () => {
      this.settings.fraction = Number(range.value) / 100;
      this.changed();
    });
    range.title = "Through each run from its brain mask's centre (the middle)";
    sliceBox.append(el("span", "", "Slice"), range);
    const windowBox = el("label", "qc-field");
    const number = (value: number, label: string, set: (v: number) => void) => {
      const input = el("input", "qc-number");
      input.type = "number";
      input.step = "0.01";
      input.value = String(value);
      input.setAttribute("aria-label", label);
      input.addEventListener("change", () => {
        const v = Number(input.value);
        if (Number.isFinite(v)) {
          set(v);
          this.changed();
        }
      });
      return input;
    };
    windowBox.append(el("span", "", "Window"), number(this.settings.min, "Window minimum", (v) => { this.settings.min = v; }),
      el("span", "", "to"), number(this.settings.max, "Window maximum", (v) => { this.settings.max = v; }), el("span", "muted", "ppm"));
    const outline = el("button", `viewer-look-button wide${this.settings.outline ? " on" : ""}`, "Mask outline");
    outline.type = "button";
    outline.addEventListener("click", () => {
      this.settings.outline = !this.settings.outline;
      outline.classList.toggle("on", this.settings.outline);
      this.changed();
    });
    bar.append(planes, sliceBox, windowBox, outline);
    return bar;
  }

  private changed(): void {
    this.save();
    this.drawn = new WeakMap();
    this.drawVisible();
  }

  private build(): void {
    const masks = customMasks(this.host.vfs, this.state.bidsDir);
    for (const run of this.state.runs) {
      const failed = runStatus(this.state, run) === "failed";
      const chi = chiMap(this.state, run);
      const tile = el("button", `qc-tile${failed ? " failed" : ""}`);
      tile.type = "button";
      tile.dataset.run = run;
      tile.title = `${runLabel(run)}${failed ? " · failed" : ""}${masks.has(run) ? " · custom mask" : ""}\nClick: open it in the results view`;
      const frame = el("div", "qc-frame");
      if (chi) frame.append(el("canvas", "qc-canvas"));
      else frame.append(el("span", "qc-missing", failed ? "✗" : "no χ map"));
      const label = el("span", "qc-label", runLabel(run));
      if (masks.has(run)) label.prepend(el("span", "qc-mark", "● "));
      if (failed) label.prepend(el("span", "qc-fail", "✗ "));
      tile.append(frame, label);
      tile.addEventListener("click", () => this.host.open(run));
      this.tiles.append(tile);
      if (chi) this.observer.observe(tile);
    }
  }

  private drawVisible(): void {
    for (const tile of this.visible) {
      const key = JSON.stringify(this.settings);
      if (this.drawn.get(tile) === key) continue;
      this.drawn.set(tile, key);
      this.queue = this.queue.then(() => this.draw(tile)).catch(() => undefined);
    }
  }

  /** A volume, read once and kept among the last few used. */
  private async volume(path: string | undefined): Promise<Volume | undefined> {
    if (!path) return undefined;
    if (this.volumes.has(path)) {
      const v = this.volumes.get(path)!;
      this.volumes.delete(path);
      this.volumes.set(path, v);
      return v ?? undefined;
    }
    let v: Volume | null = null;
    try {
      v = readNifti(await this.host.vfs.load(path));
    } catch {
      v = null;
    }
    this.volumes.set(path, v);
    while (this.volumes.size > KEEP) this.volumes.delete(this.volumes.keys().next().value!);
    return v ?? undefined;
  }

  private brainMask(run: string): Output | undefined {
    return this.state.outputs.filter((o) => o.run === run && o.kind === "mask" && /\.nii(\.gz)?$/.test(o.path)).find((o) => o.step === "mask")
      ?? this.state.outputs.filter((o) => o.run === run && o.kind === "mask").pop();
  }

  private async draw(tile: HTMLElement): Promise<void> {
    // One tile a frame: the page stays responsive while many draw.
    await new Promise((r) => requestAnimationFrame(r));
    if (!tile.isConnected) return;
    const run = tile.dataset.run!;
    const canvas = tile.querySelector<HTMLCanvasElement>("canvas");
    const chi = await this.volume(chiMap(this.state, run)?.path);
    if (!canvas || !chi) return;
    const { plane, fraction, min, max, outline } = this.settings;
    const maskVolume = await this.volume(this.brainMask(run)?.path);
    const mask = maskVolume && maskVolume.dims.join() === chi.dims.join() ? maskVolume : undefined;
    const extent = mask && maskExtent(mask);
    // The slice: the mask's centre (else the middle), moved by the slider through the volume.
    const axis = axisOf(plane);
    const n = chi.dims[axis];
    const centre = extent ? extent.centre[axis] : (n - 1) / 2;
    const index = Math.round(centre + (fraction - 0.5) * n);
    const s = sliceAt(chi, plane, index);
    // The crop: the mask's box (5% margin), else the whole slice.
    let [c0, r0, c1, r1] = [0, 0, s.width - 1, s.height - 1];
    if (extent) {
      const [a, b] = [s.place(extent.min), s.place(extent.max)];
      [c0, c1] = [Math.min(a[0], b[0]), Math.max(a[0], b[0])];
      [r0, r1] = [Math.min(a[1], b[1]), Math.max(a[1], b[1])];
      const mc = Math.round((c1 - c0 + 1) * 0.05);
      const mr = Math.round((r1 - r0 + 1) * 0.05);
      [c0, c1, r0, r1] = [Math.max(0, c0 - mc), Math.min(s.width - 1, c1 + mc), Math.max(0, r0 - mr), Math.min(s.height - 1, r1 + mr)];
    }
    const image = new ImageData(s.width, s.height);
    const span = max - min || 1;
    for (let i = 0; i < s.values.length; i++) {
      const g = Math.max(0, Math.min(255, Math.round(((s.values[i] - min) / span) * 255)));
      image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = g;
      image.data[4 * i + 3] = 255;
    }
    if (outline && mask) {
      const edge = outerEdge(sliceAt(mask, plane, index).values, s.width, s.height);
      for (let i = 0; i < edge.length; i++) {
        if (!edge[i]) continue;
        // 1 px, a little transparent over the image.
        image.data[4 * i] = Math.round(image.data[4 * i] * 0.35 + 255 * 0.65);
        image.data[4 * i + 1] = Math.round(image.data[4 * i + 1] * 0.35 + 107 * 0.65);
        image.data[4 * i + 2] = Math.round(image.data[4 * i + 2] * 0.35 + 107 * 0.65);
      }
    }
    const scratch = document.createElement("canvas");
    scratch.width = s.width;
    scratch.height = s.height;
    scratch.getContext("2d")!.putImageData(image, 0, 0);
    // Fitted in a square tile, its voxels' aspect kept, centred on black.
    const size = TILE;
    canvas.width = canvas.height = size;
    const cropW = c1 - c0 + 1;
    const cropH = r1 - r0 + 1;
    const scale = Math.min(size / cropW, size / (cropH * s.aspect));
    const w = cropW * scale;
    const h = cropH * s.aspect * scale;
    const ctx = canvas.getContext("2d")!;
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, size, size);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, c0, r0, cropW, cropH, (size - w) / 2, (size - h) / 2, w, h);
  }

  dispose(): void {
    this.observer.disconnect();
    this.volumes.clear();
  }
}
