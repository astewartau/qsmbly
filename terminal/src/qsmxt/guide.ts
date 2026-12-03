/**
 * The page's guidance: badges on what the explorer recognised, context menus whose actions run
 * real `qsmxt` commands in the terminal (so they can be seen and copied), and a banner that says
 * in plain words what to do next. Every decision about the data is QSMxT's (see recognise.ts);
 * the page only offers its commands.
 */
import type { Badge, MenuItem } from "../app/explorer.ts";
import type { Entry } from "../app/files.ts";
import { bidsSummary, dicomSummary, looseNifti, niftiCounts, niftiOf, niftiTarget, subjectFolders, type Found, type Recogniser } from "./recognise.ts";
import { niftiRole } from "./outputs.ts";
import { chiMap, runStatus, seconds, type RunState } from "./runview.ts";
import type { TuiState } from "./tuilink.ts";
import type { DirNode, Vfs } from "./vfs.ts";


export interface GuideHost {
  vfs: Vfs;
  recogniser: Recogniser;
  /** Runs `line` in a job tab of its own (jobs.ts); its exit code, or undefined when it did not run. */
  command(line: string): Promise<number | undefined>;
  /** Chooses settings for `dir` in the TUI: the running one, or a new `qsmxt tui <dir>`. */
  tui(dir: string): void;
  /** Opens a file: text in the editor, or (`"view"`) rendered. */
  openFile(path: string, mode?: boolean | "edit" | "view"): void;
  overlay(path: string): void;
  metadata(path: string): void;
  download(dir: string): void;
  showRun(): void;
  /** Opens the results view of a derivatives folder (`…/derivatives/qsmxt`). */
  viewResults(deriv: string): void;
  /** Opens the BIDS builder on these NIfTI images, to write the dataset at `target`. */
  buildBids(files: string[], target: string): void;
  /**
   * Creates a BIDS dataset in the TUI: its NIfTI or DICOM mode with these inputs (images or
   * folders) and `target` as the output, scanned and ready to check and convert.
   */
  createBids(from: "nifti" | "dicom", inputs: string[], target: string): void;
  /** Run pipeline…: the pipelines menu for `bids`, at `anchor` (pipelines.ts). */
  runPipeline?(bids: string, anchor?: HTMLElement): void;
  /** Runs `runs` of a run again, with the same settings (main.ts). */
  rerun?(state: RunState, runs: string[]): void;
  /** Deletes a recognised dataset or results folder, asking first (main.ts). */
  deleteData?(path: string): void;
}

/** A word that the line shell reads back as itself. */
export function quote(word: string): string {
  return /^[\w./@=+:,-]+$/.test(word) ? word : `'${word.replace(/'/g, "'\\''")}'`;
}

/** QSM presets: a name, and the explicit flags they stand for. */
export const PRESETS: [string, string[]][] = [
  ["fast · RTS", ["--qsm-algorithm", "rts"]],
  ["QSMxT defaults", []],
  ["with R2* and SWI", ["--do-r2starmap", "--do-swi"]],
];

export function runQsm(dir: string, flags: string[]): string {
  return ["qsmxt", "run", quote(dir), ...flags].join(" ");
}


function bidsTarget(vfs: Vfs, dicomDir: string): string {
  let target = `${dicomDir}-bids`;
  for (let i = 2; vfs.exists(target) && !vfs.exists(`${target}/dataset_description.json`); i++) target = `${dicomDir}-bids-${i}`;
  return target;
}

function convert(dicomDir: string, target: string): string {
  return ["qsmxt", "dicom-convert", quote(dicomDir), quote(target)].join(" ");
}

/** The run a BIDS image belongs to, as QSMxT names runs: its name without the echo and part. */
export function runKey(path: string): string {
  return path.split("/").pop()!.replace(/\.nii(\.gz)?$/i, "").replace(/_(echo|part)-[^_]+/g, "");
}

export interface CardAction {
  label: string;
  /** `anchor`: the button or menu item it was chosen from (a menu opens there). */
  run: (anchor?: HTMLElement) => void;
  primary?: boolean;
  /** Only in the card's ⋯ menu, not as a button. */
  menuOnly?: boolean;
  /** Removes something (red, last, after a separator; the card's trash icon). */
  danger?: boolean;
}

/** A recognised item as the Welcome tab shows it. */
export interface DataCard {
  path: string;
  kind: string;
  detail: string;
  tone: "ok" | "warn" | "busy" | "info";
  actions: CardAction[];
  /** The status line, clickable (problems: the full report). */
  details?: () => void;
}

/** How many subject subfolders a loose-NIfTI folder has (0: its images are its own). */
/** The folder that holds every path (a path itself when there is one). */
function commonParent(paths: string[]): string {
  const split = paths.map((p) => p.split("/"));
  const parts: string[] = [];
  for (let i = 0; split.every((s) => i < s.length - 1 && s[i] === split[0][i]); i++) parts.push(split[0][i]);
  return paths.length === 1 ? paths[0] : parts.join("/") || "/data";
}

function subjectCount(vfs: Vfs, path: string): number {
  const dir = vfs.lookup(path);
  if (dir?.kind !== "dir" || !subjectFolders(dir, path)) return 0;
  return [...dir.children.values()].filter((n) => n.kind === "dir").length;
}

function name(path: string): string {
  return path.replace(/^\/data\/?/, "") || "/data";
}

export class Guide {
  readonly element: HTMLElement;
  private run: RunState | undefined;
  /** What the running TUI has chosen (tuilink.ts); undefined when no TUI runs. */
  private tuiState: TuiState | undefined;
  private running = false;
  private dismissed = false;

  constructor(private readonly host: GuideHost, element: HTMLElement) {
    this.element = element;
    host.recogniser.onUpdate(() => this.render());
  }

  private abs(entry: Entry): string {
    return `/data/${entry.path}`;
  }

  badge(entry: Entry): Badge | undefined {
    const abs = this.abs(entry);
    if (!entry.dir) {
      if (!/\.nii(\.gz)?$/i.test(entry.name)) return undefined;
      const role = niftiRole(this.host.vfs, abs);
      return role ? { text: role, tone: "info", title: `Looks like a ${role} image (from its name and sidecar)` } : undefined;
    }
    const found = this.host.recogniser.found.get(abs);
    // A folder being downloaded or uploaded, from its first moment.
    const writing = this.host.recogniser.pendingAt(abs);
    if (writing) return { text: this.host.recogniser.busyWord, tone: "busy", title: writing.label };
    if (!found) return undefined;
    if (found.kind !== "results" && found.status === "arriving") {
      return { text: this.host.recogniser.busyWord, tone: "busy", title: "Files are still being written here: QSMxT looks at them once they settle" };
    }
    if (found.kind === "nifti") {
      if (found.status === "checking") return { text: "NIfTI · looking…", tone: "busy", title: "QSMxT is looking at the images" };
      if (found.status === "failed") return undefined;
      const c = niftiCounts(found.report);
      return { text: `Loose NIfTI · ${c.text}?`, tone: "info", title: `Not a BIDS dataset. qsmxt nifti-convert --dry-run guesses ${c.text}; right-click → Create BIDS dataset…` };
    }
    if (found.kind === "results") return { text: "QSMxT results", tone: "ok", title: "Written by qsmxt run" };
    if (found.status === "checking") return { text: found.kind === "bids" ? "BIDS · checking…" : "DICOM · reading…", tone: "busy", title: "QSMxT is looking at it" };
    if (found.kind === "bids") {
      if (found.status === "failed") return { text: `BIDS · ⚠ ${found.error ?? "not usable"}`, tone: "warn", title: found.report?.problems.join("\n") ?? found.error };
      const r = found.report!;
      return {
        text: `BIDS · ${r.subjects.length} subject${r.subjects.length === 1 ? "" : "s"} · QSM-ready ✓`, tone: "ok",
        title: [`qsmxt validate: ${bidsSummary(r)}`, ...r.runs.map((x) => `${x.key}: ${x.echoes} echoes, TE ${x.echo_times_s.map((t) => +(t * 1000).toFixed(2)).join("/")} ms, ${x.field_strength_t} T${x.magnitude ? "" : ", no magnitude"}`), ...r.problems.map((p) => `⚠ ${p}`)].join("\n"),
      };
    }
    if (found.status === "failed") return { text: `DICOM · ⚠ ${found.error ?? "unreadable"}`, tone: "warn" };
    const r = found.report!;
    return {
      text: `DICOM · ${dicomSummary(r)}`, tone: "ok",
      title: [`qsmxt dicom-convert --dry-run: ${r.series.length} series`, ...r.series.map((s) => `${s.description} [${s.type}] ${s.echoes} echo(es) → ${s.bids_name ?? ""}`), ...r.warnings.map((w) => `⚠ ${w}`)].join("\n"),
    };
  }

  menu(entry: Entry): MenuItem[] {
    const abs = this.abs(entry);
    const h = this.host;
    if (!entry.dir) {
      if (!/\.nii(\.gz)?$/i.test(entry.name)) return [];
      const items: MenuItem[] = [
        ["View", "", () => h.openFile(abs)],
        ["Overlay on…", "", () => h.overlay(abs)],
        ["Show metadata", "", () => h.metadata(abs)],
      ];
      const bids = this.bidsOf(abs);
      return items;
    }
    const found = h.recogniser.found.get(abs);
    const images = h.vfs.lookup(abs)?.kind === "dir" ? looseNifti(h.vfs.lookup(abs) as DirNode, abs) : [];
    const inDataset = [...h.recogniser.found.values()].some((f) => f.kind !== "nifti" && abs.startsWith(`${f.path}/`));
    if (found?.kind === "nifti" || (!found && images.length && !inDataset)) return [["Create BIDS dataset…", "", () => h.createBids("nifti", [abs], niftiTarget(h.vfs, abs))]];
    if (!found) return [];
    if (found.kind === "results") {
      return [["View results", "", () => h.viewResults(abs)], ["Download results (zip)", "", () => h.download(abs)]];
    }
    if (found.kind === "dicom") {
      const target = bidsTarget(h.vfs, abs);
      return [
        ["Create BIDS dataset…", "", () => h.createBids("dicom", [abs], target)],
        ["Convert to BIDS (as QSMxT classifies it)", "", () => void h.command(convert(abs, target))],
        ["Convert and run QSM (fast · RTS)", "", () => void this.convertAndRun(abs, target)],
      ];
    }
    return [
      ["Open in TUI", "", () => h.tui(abs)],
      ...(h.runPipeline ? [["Run pipeline…", "", () => h.runPipeline?.(abs, document.querySelector<HTMLElement>(`#tree [data-path="${CSS.escape(entry.path)}"]`) ?? undefined)] as MenuItem] : []),
      ["Validation report", "", () => void h.command(`qsmxt validate ${quote(abs)}`)],
      ["Generate config", "", () => void this.init(abs)],
    ];
  }

  /**
   * The context menu of several entries: NIfTI images and folders of them, or recognised DICOM
   * folders, to create a BIDS dataset from in the TUI.
   */
  menuMany(entries: Entry[]): MenuItem[] {
    const h = this.host;
    const paths = entries.map((e) => this.abs(e));
    const dicom = paths.filter((p) => h.recogniser.found.get(p)?.kind === "dicom");
    if (dicom.length === paths.length) {
      return [[`Create BIDS dataset from these ${dicom.length} DICOM folders…`, "", () => h.createBids("dicom", dicom, dicom.length === 1 ? bidsTarget(h.vfs, dicom[0]) : niftiTarget(h.vfs, commonParent(dicom)))]];
    }
    const inputs = entries.filter((e) => (e.dir && niftiOf(h.vfs, this.abs(e)).length) || (!e.dir && /\.nii(\.gz)?$/i.test(e.name))).map((e) => this.abs(e));
    if (!inputs.length) return [];
    const images = entries.filter((e) => !e.dir).length;
    const what = images === inputs.length ? `${images} images` : `${inputs.length} items`;
    return [[`Create BIDS dataset from these ${what}…`, "", () => h.createBids("nifti", inputs, niftiTarget(h.vfs, commonParent(inputs)))]];
  }

  /** The BIDS dataset QSMxT recognised that holds the file at `path`. */
  bidsOf(path: string): string | undefined {
    return [...this.host.recogniser.found.values()]
      .filter((f) => f.kind === "bids" && f.status === "done" && path.startsWith(`${f.path}/`))
      .sort((a, b) => b.path.length - a.path.length)[0]?.path;
  }

  /** What a recognised item is, and what can be done with it: the Welcome tab's "Your data" cards. */
  card(f: Found): DataCard {
    const h = this.host;
    const path = name(f.path);
    if (f.kind === "results") {
      const actions: CardAction[] = [
        { label: "View results", run: () => h.viewResults(f.path), primary: true },
        { label: "Download results", run: () => h.download(f.path) },
        ...(h.deleteData ? [{ label: "Delete…", run: () => h.deleteData?.(f.path), danger: true }] : []),
      ];
      // How many of the dataset's runs have finished results here (each leaves a pipeline state).
      // A run that stopped part-way leaves a state too, not "complete": it is not counted.
      const finished = [...h.vfs.walk(`${f.path}/workflow`)].filter(([p, node]) => {
        if (!p.endsWith("/.pipeline_state.json")) return false;
        try {
          return (JSON.parse(new TextDecoder().decode(node.data.subarray(0, node.size))) as { status?: string }).status === "complete";
        } catch {
          return false;
        }
      }).length;
      const dataset = h.recogniser.found.get(f.path.replace(/\/derivatives\/qsmxt$/, ""));
      const total = dataset?.kind === "bids" ? dataset.report?.runs.length : undefined;
      const detail = finished ? `${total && total > 1 ? `${finished} of ${total} runs` : `${finished} run${finished === 1 ? "" : "s"}`} written by qsmxt run` : "Written by qsmxt run";
      return { path, kind: "QSMxT results", detail, tone: "ok", actions };
    }
    const kind = f.kind === "bids" ? "BIDS dataset" : f.kind === "dicom" ? "DICOM folder" : "Loose NIfTI";
    const remove: CardAction[] = h.deleteData ? [{ label: "Delete…", run: () => h.deleteData?.(f.path), danger: true }] : [];
    if (f.status === "arriving") return { path, kind, detail: h.recogniser.busyWord, tone: "busy", actions: [] };
    if (f.status === "checking") return { path, kind, detail: f.kind === "bids" ? "Checking with qsmxt validate…" : "QSMxT is looking at it…", tone: "busy", actions: [] };
    if (f.kind === "bids") {
      const report = () => void h.command(`qsmxt validate ${quote(f.path)}`);
      const actions: CardAction[] = [
        { label: this.tuiState?.bids_dir === f.path ? "Back to the TUI" : "Open in TUI", run: () => h.tui(f.path), primary: true },
        ...(f.status !== "failed" && h.runPipeline ? [{ label: "Run pipeline…", run: (anchor?: HTMLElement) => h.runPipeline?.(f.path, anchor) }] : []),
        { label: "Validation report", run: report, menuOnly: true },
        ...remove,
      ];
      if (f.status === "failed") {
        const problems = f.report?.problems.length ?? 0;
        return { path, kind, detail: `⚠ ${problems > 1 ? `${problems} problems` : f.error ?? "not ready for QSM"} · Details`, tone: "warn", actions, details: report };
      }
      return { path, kind, detail: `${bidsSummary(f.report) ?? ""} · QSM-ready ✓`, tone: "ok", actions };
    }
    if (f.kind === "dicom") {
      if (f.status === "failed") return { path, kind, detail: `⚠ ${f.error ?? "no DICOM series QSMxT can use"}`, tone: "warn", actions: remove };
      const patients = Math.max(0, ...(f.report?.series.map((x) => x.subjects) ?? [0]));
      const series = f.report?.series.length ?? 0;
      const counts = `${patients > 1 ? ` · ${patients} patients` : ""}${series > 1 ? ` · ${series} series` : ""}`;
      return { path, kind, detail: `${f.files} files${counts} · ${dicomSummary(f.report) ?? "DICOM"}`, tone: "ok",
        actions: [{ label: "Create BIDS dataset…", run: () => h.createBids("dicom", [f.path], bidsTarget(h.vfs, f.path)), primary: true },
          ...remove] };
    }
    if (f.status === "failed") return { path, kind, detail: `⚠ ${f.error ?? "no phase images"}`, tone: "warn", actions: remove };
    return { path, kind, detail: niftiCounts(f.report).text, tone: "info",
      actions: [{ label: subjectCount(h.vfs, f.path) ? `Create BIDS dataset from all ${subjectCount(h.vfs, f.path)} subfolders…` : "Create BIDS dataset…", run: () => h.createBids("nifti", [f.path], niftiTarget(h.vfs, f.path)), primary: true },
        ...remove] };
  }

  /** The BIDS datasets ready for QSM. */
  readyDatasets(): string[] {
    return [...this.host.recogniser.found.values()].filter((f) => f.kind === "bids" && f.status === "done").map((f) => f.path);
  }

  private async convertAndRun(dicom: string, target: string): Promise<void> {
    const code = await this.host.command(convert(dicom, target));
    if (code !== 0) return;
    await this.host.command(runQsm(target, PRESETS[0][1]));
  }

  private async init(dir: string): Promise<void> {
    const path = `${dir}/pipeline_config.toml`;
    const code = await this.host.command(`qsmxt init -o ${quote(path)}`);
    if (code === 0) this.host.openFile(path, true);
  }

  /** From the TUI's `tui_state` events, and undefined when it stops. */
  tuiChanged(state: TuiState | undefined): void {
    const before = this.tuiState?.bids_dir;
    this.tuiState = state;
    this.render();
    if (state?.bids_dir !== before) for (const listener of this.tuiListeners) listener();
  }

  private tuiListeners: (() => void)[] = [];

  /** Calls `listener` when the TUI's dataset changes (the Welcome cards' "Back to the TUI"). */
  onTuiChange(listener: () => void): void {
    this.tuiListeners.push(listener);
  }

  /** The banner's text now, without its buttons (the Welcome tab shows it). */
  get text(): string {
    if (this.element.hidden) return "";
    return [...this.element.querySelectorAll("span")].map((s) => s.textContent).join(" ").trim();
  }

  /** From the run's events. */
  runChanged(state: RunState): void {
    this.run = state;
    this.running = !state.finished;
    this.dismissed = false;
    this.render();
  }

  /** The banner: the one next step that fits what is in /data now. */
  render(): void {
    const e = this.element;
    const parts: (string | [string, () => void])[] = [];
    let tone = "info";
    const found = [...this.host.recogniser.found.values()].sort((a, b) => b.changed - a.changed);
    const run = this.run;
    if (run && this.running) {
      const step = [...run.steps].reverse().find((s) => s.seconds === undefined) ?? run.steps[run.steps.length - 1];
      tone = "busy";
      // Which run of several, and its step: "run 2 of 3 (sub-2 · acq-x): Rescaling phase…".
      const at = step ? run.runs.indexOf(step.run) : -1;
      const which = run.runs.length > 1 && at >= 0 ? ` · run ${at + 1} of ${run.runs.length} (${step!.run.replace(/_/g, " · ")})` : run.runs.length === 1 ? ` · ${run.runs[0].replace(/_/g, " · ")}` : "";
      parts.push(`Running QSM${which}${step ? `: ${(step.seconds === undefined && step.what) || step.label}…` : "…"}`, ["Show the run", () => this.host.showRun()]);
    } else if (run?.finished && !this.dismissed) {
      const f = run.finished;
      tone = f.ok ? "ok" : "warn";
      const done = run.runs.filter((r) => runStatus(run, r) === "done").length;
      const unfinished = run.runs.filter((r) => runStatus(run, r) !== "done");
      if (f.stopped) {
        parts.push(`${f.error === "Stopped by you" ? "Stopped by you" : "QSM stopped before it finished"}${run.runs.length > 1 ? ` · ${done} of ${run.runs.length} runs done` : ""}`);
        if (this.host.rerun && unfinished.length) parts.push(["Re-run", () => this.host.rerun?.(run, unfinished)]);
        parts.push(["Show the run", () => this.host.showRun()]);
      } else if (!f.ok && run.runs.length > 1 && done) {
        // Some runs done, some failed: what there is, and where to see why.
        parts.push(`${done} of ${run.runs.length} runs done, ${run.runs.length - done} failed (${seconds(f.seconds)}):`, ["Show the run", () => this.host.showRun()]);
        parts.push(["Download results", () => this.host.download(run.outputDir)]);
      } else if (f.ok) {
        parts.push(`Done in ${seconds(f.seconds)}:`);
        const chi = chiMap(run);
        if (chi) parts.push(["View χ map", () => this.host.showRun()]);
        if (f.methods) parts.push(["Methods text", () => this.host.openFile(f.methods!, "view")]);
        parts.push(["Download results", () => this.host.download(run.outputDir)]);
      } else {
        parts.push(`QSM stopped: ${f.error ?? "see the terminal"}`, ["Show the run", () => this.host.showRun()]);
      }
    } else if (this.host.recogniser.busy) {
      // Files are arriving: one steady line until they settle, then the next step.
      tone = "busy";
      parts.push(this.host.recogniser.busy);
    } else {
      const next = this.nextStep(found);
      if (next) {
        tone = next.tone;
        parts.push(...next.parts);
      }
    }
    if (!parts.length) {
      e.hidden = true;
      return;
    }
    e.hidden = false;
    e.className = `banner ${tone}`;
    e.replaceChildren(...parts.map((p) => {
      if (typeof p === "string") {
        const span = document.createElement("span");
        span.textContent = p;
        return span;
      }
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = p[0];
      b.addEventListener("click", p[1]);
      return b;
    }));
    if (run?.finished && !this.running) {
      const close = document.createElement("button");
      close.type = "button";
      close.className = "banner-close";
      close.textContent = "×";
      close.title = "Dismiss";
      close.addEventListener("click", () => { this.dismissed = true; this.render(); });
      e.append(close);
    }
  }

  private nextStep(found: Found[]): { tone: string; parts: (string | [string, () => void])[] } | undefined {
    const h = this.host;
    const results = new Set(found.filter((f) => f.kind === "results").map((f) => f.path.replace(/\/derivatives\/qsmxt$/, "")));
    // What a download's or upload's card is still showing has nothing to say here yet.
    const carded = new Set(h.recogniser.pending.map((p) => p.path));
    for (const f of found) {
      if (carded.has(f.path)) continue;
      if (f.kind === "bids") {
        if (f.status === "arriving") continue;
        if (f.status === "checking") return { tone: "busy", parts: [`Checking ${name(f.path)} with qsmxt validate…`] };
        if (f.status === "failed") return { tone: "warn", parts: [`${name(f.path)} is not ready for QSM: ${f.error ?? "see qsmxt validate"}`, ["Details", () => void h.command(`qsmxt validate ${quote(f.path)}`)]] };
        if (results.has(f.path)) continue;
        const inTui = this.tuiState?.bids_dir === f.path;
        return {
          tone: "ok",
          parts: [`BIDS ready: ${name(f.path)} (${bidsSummary(f.report)}). Run QSM?`,
            [inTui ? "Back to the TUI" : "Open in TUI", () => h.tui(f.path)],
            ["Run QSM (fast · RTS)", () => void h.command(runQsm(f.path, PRESETS[0][1]))]],
        };
      }
      if (f.kind === "nifti") {
        if (f.status !== "done") continue;
        const target = niftiTarget(h.vfs, f.path);
        if (h.recogniser.found.get(target)?.kind === "bids") continue;
        const c = niftiCounts(f.report);
        return {
          tone: "info",
          parts: [`These look like unorganised NIfTI files (${c.text} in ${name(f.path)}). Turn them into a BIDS dataset?`,
            [subjectCount(h.vfs, f.path) ? `Create BIDS dataset from all ${subjectCount(h.vfs, f.path)} subfolders…` : "Create BIDS dataset…", () => h.createBids("nifti", [f.path], target)]],
        };
      }
      if (f.kind === "dicom") {
        if (f.status === "arriving") continue;
        if (f.status === "checking") return { tone: "busy", parts: [`Reading the DICOM files in ${name(f.path)}…`] };
        if (f.status === "failed") return { tone: "warn", parts: [`${name(f.path)}: ${f.error ?? "no DICOM series QSMxT can use"}`] };
        const target = bidsTarget(h.vfs, f.path);
        if (h.recogniser.found.get(target)?.kind === "bids") continue;
        return {
          tone: "ok",
          parts: [`Found a ${dicomSummary(f.report)} in ${name(f.path)}. Convert to BIDS?`,
            ["Create BIDS dataset…", () => h.createBids("dicom", [f.path], target)],
            ["Convert and run QSM", () => void this.convertAndRun(f.path, target)]],
        };
      }
    }
    return undefined;
  }
}
