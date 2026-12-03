/**
 * The QC grid: one slice of every run's χ map, side by side, for checking many runs at a glance.
 * One window/level, plane and slice for every tile; the run's brain mask as an outline; a ✗ tile
 * for a run that failed and ● for one with a mask edited by hand. A click opens that run in the
 * results view.
 *
 * Tiles are small 2D canvases (no WebGL context each), drawn only when they scroll into view,
 * from volumes read once and kept a while (a few at a time), so fifty runs or more stay usable.
 * The source is a run view's state, so a sweep's variant can be a grid of its own.
 */
import type { View } from "../app/viewers.ts";
import { customMasks } from "./datamodel.ts";
import { readNifti, slice, type Plane, type Volume } from "./nifti.ts";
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
  private settings: Settings = { plane: "axial", fraction: 0.5, min: -0.1, max: 0.1, outline: true };
  private queue: Promise<void> = Promise.resolve();
  private drawn = new WeakMap<HTMLElement, string>();

  constructor(private readonly host: GridHost, private readonly state: RunState) {
    try {
      const saved = JSON.parse(localStorage.getItem(KEY) ?? "null") as Partial<Settings> | null;
      if (saved) this.settings = { ...this.settings, ...saved };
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
    const s = slice(chi, plane, fraction);
    canvas.width = s.width;
    canvas.height = Math.max(1, Math.round(s.height * s.aspect));
    const image = new ImageData(s.width, s.height);
    const span = max - min || 1;
    for (let i = 0; i < s.values.length; i++) {
      const g = Math.max(0, Math.min(255, Math.round(((s.values[i] - min) / span) * 255)));
      image.data[4 * i] = image.data[4 * i + 1] = image.data[4 * i + 2] = g;
      image.data[4 * i + 3] = 255;
    }
    const maskVolume = outline ? await this.volume(this.brainMask(run)?.path) : undefined;
    if (maskVolume && maskVolume.dims.join() === chi.dims.join()) {
      const m = slice(maskVolume, plane, fraction).values;
      const w = s.width;
      for (let r = 0; r < s.height; r++) {
        for (let c = 0; c < w; c++) {
          const i = r * w + c;
          if (!(m[i] > 0)) continue;
          const edge = c === 0 || r === 0 || c === w - 1 || r === s.height - 1 || !(m[i - 1] > 0) || !(m[i + 1] > 0) || !(m[i - w] > 0) || !(m[i + w] > 0);
          if (edge) [image.data[4 * i], image.data[4 * i + 1], image.data[4 * i + 2]] = [255, 107, 107];
        }
      }
    }
    // Drawn at the voxels' size, then stretched to their aspect.
    const scratch = document.createElement("canvas");
    scratch.width = s.width;
    scratch.height = s.height;
    scratch.getContext("2d")!.putImageData(image, 0, 0);
    const ctx = canvas.getContext("2d")!;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, 0, 0, canvas.width, canvas.height);
  }

  dispose(): void {
    this.observer.disconnect();
    this.volumes.clear();
  }
}
