/**
 * The sidebar's Pipelines tab: every pipeline there is to run, in the TUI's sections: Defaults
 * (QSMxT's), Custom pipelines (the library's, and the datasets' own, tagged), and Toolbox
 * pipelines (the built-in reproductions of published toolboxes; those no dataset here can run
 * dimmed, with why). A click shows what a pipeline is (its description and the settings it
 * changes from QSMxT's defaults); a double-click opens it in the TUI; ⋯ runs it on a dataset,
 * or renames, duplicates, exports, deletes or copies it to a dataset. Import pipeline… (or a
 * .toml dropped on the tab) and New pipeline… are in the header.
 */
import { askText } from "../app/ui.ts";
import { importPipeline, readDatasetPipelines, readLibrary, shortNames, type PipelinesHost, type SavedPipeline } from "./pipelines.ts";
import { popupMenu, type MenuEntry } from "./runhead.ts";
import type { Found } from "./recognise.ts";
import type { Vfs } from "./vfs.ts";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

const quoteArg = (s: string) => (/^[\w./@=+:,-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`);

/** A pipeline as the tab lists it. */
interface Item {
  /** What `--pipeline` and `qsmxt pipelines` take: a built-in id, or a saved pipeline's slug. */
  arg: string;
  name: string;
  description: string;
  kind: "default" | "custom" | "toolbox";
  /** A dataset's own copy: that dataset. */
  dataset?: string;
  /** Why no dataset here can run it (a toolbox pipeline). */
  unavailable?: string;
}

export interface PipelinesPanelHost extends PipelinesHost {
  vfs: Vfs;
  /** What the page recognised in /data (the BIDS datasets and their reports). */
  found(): Found[];
}

export class PipelinesPanel {
  readonly element = el("div", "pipelines-panel");
  private readonly input = el("input");
  private readonly list = el("div", "pipelines-list");
  private readonly summary = el("div", "pipelines-summary");
  /** The built-ins, from `qsmxt pipelines list` (once). */
  private builtIns: { id: string; name: string }[] | undefined;
  private selected: string | undefined;

  constructor(private readonly host: PipelinesPanelHost) {
    this.input.type = "file";
    this.input.accept = ".toml,text/plain";
    this.input.hidden = true;
    this.input.addEventListener("change", () => {
      const file = this.input.files?.[0];
      this.input.value = "";
      if (file) void importPipeline(host, file);
    });
    const head = el("div", "pipelines-panel-head");
    const importButton = el("button", "datasets-bar-button quiet", "Import pipeline…");
    importButton.type = "button";
    importButton.title = "Add a pipeline file (.toml) to your pipelines; you can also drop one here";
    importButton.addEventListener("click", () => this.chooseFile());
    const newButton = el("button", "datasets-bar-button", "New pipeline…");
    newButton.type = "button";
    newButton.title = "A new pipeline of your own, starting from one of these";
    newButton.addEventListener("click", () => this.newPipeline(newButton));
    head.append(newButton, importButton);
    this.summary.hidden = true;
    this.element.append(head, this.input, this.list, this.summary);
    // A pipeline file dropped on the tab is imported.
    this.element.addEventListener("dragover", (event) => {
      if (event.dataTransfer?.types.includes("Files")) event.preventDefault();
    });
    this.element.addEventListener("drop", (event) => {
      const file = event.dataTransfer?.files?.[0];
      if (!file || !/\.toml$/i.test(file.name)) return;
      event.preventDefault();
      event.stopPropagation();
      void importPipeline(host, file);
    });
    void this.loadBuiltIns();
  }

  /** Chooses a pipeline file to import. */
  chooseFile(): void {
    this.input.click();
  }

  private async loadBuiltIns(): Promise<void> {
    const r = await this.host.quiet(["pipelines", "list"]);
    const lines = r.stdout.split("\n");
    const start = lines.findIndex((l) => /^Built in/.test(l));
    const out: { id: string; name: string }[] = [];
    for (const line of lines.slice(start + 1)) {
      if (!line.startsWith("  ")) break;
      const m = line.trim().match(/^(\S+)\s{2,}(.+)$/);
      if (m) out.push({ id: m[1], name: m[2].trim() });
    }
    this.builtIns = out;
    this.render();
  }

  private bidsDatasets(): Found[] {
    return this.host.found().filter((f) => f.kind === "bids" && f.status === "done");
  }

  /** Every pipeline, in sections. */
  private items(): Item[] {
    const items: Item[] = [];
    const builtIns = this.builtIns ?? [];
    const defaults = builtIns.find((b) => b.name === "QSMxT defaults");
    items.push({ arg: defaults?.id ?? "qsmxt", name: "QSMxT defaults", description: "QSMxT's own settings", kind: "default" });
    const custom: { p: SavedPipeline; dataset?: string }[] = readLibrary(this.host.vfs).map((p) => ({ p }));
    for (const f of this.bidsDatasets()) for (const p of readDatasetPipelines(this.host.vfs, f.path)) custom.push({ p, dataset: f.path });
    for (const { p, dataset } of custom) items.push({ arg: p.slug, name: p.name, description: p.description, kind: "custom", dataset });
    // Toolbox pipelines: those some dataset here can run, else why not.
    const reports = this.bidsDatasets().flatMap((f) => (f.kind === "bids" && f.report ? f.report.runs : []));
    for (const b of builtIns) {
      if (b === defaults) continue;
      const verdicts = reports.flatMap((r) => r.pipelines.filter((p) => p.id === b.id));
      const ok = !reports.length || verdicts.some((v) => v.ok);
      const reason = verdicts.find((v) => !v.ok)?.reason;
      items.push({ arg: b.id, name: b.name, description: "", kind: "toolbox", unavailable: ok ? undefined : reason ?? "No dataset here can run it" });
    }
    return items;
  }

  private short = new Map<string, string>();

  render(): void {
    const items = this.items();
    const sections: [Item["kind"], string][] = [["default", "Defaults"], ["custom", "Custom pipelines"], ["toolbox", "Toolbox pipelines"]];
    const children: HTMLElement[] = [];
    this.short = shortNames(items.map((i) => i.name));
    for (const [kind, title] of sections) {
      const these = items.filter((i) => i.kind === kind);
      // No custom pipelines yet: no empty section (New pipeline… and Import are in the bar).
      if (!these.length) continue;
      children.push(el("div", "pipelines-section", title));
      for (const item of these) children.push(this.row(item));
    }
    this.list.replaceChildren(...children);
  }

  private row(item: Item): HTMLElement {
    const key = `${item.kind}:${item.dataset ?? ""}:${item.arg}`;
    const row = el("div", `datasets-row${this.selected === key ? " picked" : ""}${item.unavailable ? " unavailable" : ""}`);
    const main = el("button", "datasets-row-main");
    main.type = "button";
    main.title = `${item.name}${item.unavailable ? `\n${item.unavailable}` : ""}\nClick: what it is · double-click: open in the TUI`;
    main.append(el("span", "datasets-row-label pipeline-name", this.short.get(item.name) ?? item.name), el("span", "datasets-row-detail", item.dataset ? `this dataset: ${item.dataset.replace(/^\/data\//, "")}` : item.description));
    main.addEventListener("click", () => {
      this.selected = key;
      this.render();
      void this.showSummary(item);
    });
    main.addEventListener("dblclick", () => this.open(item));
    const more = el("button", "datasets-more", "⋯");
    more.type = "button";
    more.title = "Actions";
    more.addEventListener("click", () => popupMenu(more, this.actions(item, more)));
    main.addEventListener("contextmenu", (event) => {
      event.preventDefault();
      popupMenu(main, this.actions(item, main));
    });
    row.append(main, more);
    return row;
  }

  private open(item: Item): void {
    this.host.tui({ load_pipeline: item.arg, tab: "pipeline" });
  }

  /** What a pipeline is: its description and the settings it changes from QSMxT's defaults. */
  private async showSummary(item: Item): Promise<void> {
    this.summary.hidden = false;
    this.summary.replaceChildren(el("strong", "", item.name), el("p", "muted", "Reading it…"));
    const args = ["pipelines", "show", item.arg, ...(item.dataset ? ["--bids", item.dataset] : [])];
    const r = await this.host.quiet(args);
    const lines = (r.code === 0 ? r.stdout : r.stderr).split("\n").map((l) => l.trimEnd()).filter(Boolean);
    // `qsmxt pipelines show`: its name, its description and where it is, then each setting it
    // changes ("Section  setting  default → value").
    const changes = lines.slice(1).filter((l) => /→/.test(l));
    const key = changes.filter((l) => /mask|unwrap|background|bg_removal|invers|algorithm/i.test(l));
    const parts: HTMLElement[] = [el("strong", "", item.name)];
    if (item.description) parts.push(el("p", "", item.description));
    if (item.unavailable) parts.push(el("p", "pipelines-unavailable", item.unavailable));
    if (r.code !== 0) parts.push(el("p", "run-error", lines.pop() ?? "Could not read it."));
    else if (item.kind === "default") parts.push(el("p", "muted", "QSMxT's own settings."));
    else {
      parts.push(el("p", "muted", `${changes.length} setting${changes.length === 1 ? "" : "s"} differ${changes.length === 1 ? "s" : ""} from QSMxT defaults`));
      const list = el("ul", "pipelines-changes");
      list.append(...(key.length ? key : changes).slice(0, 8).map((l) => el("li", "", l.trim())));
      parts.push(list);
    }
    const open = el("button", "datasets-bar-button", "Open in TUI");
    open.type = "button";
    open.addEventListener("click", () => this.open(item));
    parts.push(open);
    this.summary.replaceChildren(...parts);
  }

  private actions(item: Item, anchor: HTMLElement): MenuEntry[] {
    const h = this.host;
    const bids = (item.dataset ? ["--bids", quoteArg(item.dataset)] : []).join(" ");
    const done = () => h.changed();
    const datasets = this.bidsDatasets();
    const items: MenuEntry[] = [
      ["Run on…", () => popupMenu(anchor, datasets.length
        ? datasets.map((f): MenuEntry => [`Run on ${f.path.replace(/^\/data\//, "")}`, () => h.command(`qsmxt run ${quoteArg(f.path)}${item.kind === "default" ? "" : ` --pipeline ${quoteArg(item.arg)} --variant`}`)])
        : [["No BIDS dataset in /data yet", null]]), { disabled: !!item.unavailable && !datasets.length }],
      ["Open in TUI", () => this.open(item)],
    ];
    const pipelines = async (args: string[], note: string) => {
      const r = await h.quiet(["pipelines", ...args]);
      if (r.code !== 0) return h.note((r.stderr || r.stdout).trim().split("\n").pop() ?? "That did not work", "error");
      h.note(note, "info");
      done();
    };
    const library = item.kind === "custom" && !item.dataset;
    if (library) {
      items.push(["Rename…", () => void (async () => {
        const name = await askText(`Rename “${item.name}” to:`, item.name);
        if (name && name !== item.name) await pipelines(["rename", item.arg, name], `Renamed to “${name}”.`);
      })()]);
    }
    items.push(["Duplicate…", () => void (async () => {
      const name = await askText(`Copy “${item.name}” to your pipelines as:`, `${item.name} copy`);
      if (name) await pipelines(["copy", item.arg, name, ...(item.dataset ? ["--bids", item.dataset] : [])], `Copied as “${name}”.`);
    })()]);
    items.push(["Export", () => void (async () => {
      const path = `/tmp/qsmxt-import/export-${item.arg.replace(/[^\w.-]/g, "_")}.toml`;
      h.vfs.mkdirp("/tmp/qsmxt-import");
      const r = await h.quiet(["pipelines", "export", item.arg, path, ...(item.dataset ? ["--bids", item.dataset] : [])]);
      if (r.code !== 0 || !h.vfs.exists(path)) return h.note((r.stderr || "Export failed").trim(), "error");
      h.download(h.vfs.readFile(path).slice(), `${item.arg}.toml`);
    })()]);
    if (library) {
      if (datasets.length) {
        items.push(["Copy to dataset…", () => popupMenu(anchor, datasets.map((f): MenuEntry => [`Copy to ${f.path.replace(/^\/data\//, "")}`,
          () => void pipelines(["save-to-dataset", item.arg, f.path], `Copied to ${f.path.replace(/^\/data\//, "")}/code/qsmxt/pipelines.`)]))]);
      }
      items.push(["Delete…", () => void (async () => {
        const { ask } = await import("../app/ui.ts");
        if (await ask(`Delete “${item.name}” from your pipelines? Results made with it are kept.`, { confirm: "Delete", danger: true })) {
          await pipelines(["rm", item.arg], `Deleted “${item.name}”.`);
        }
      })(), { danger: true }]);
    }
    void bids;
    return items;
  }

  /** New pipeline…: a start to choose, then a name; it opens in the TUI. */
  private newPipeline(anchor: HTMLElement): void {
    const starts = this.items().filter((i) => !i.unavailable);
    const pick = (item: Item) => void (async () => {
      const name = await askText(`A new pipeline from “${item.name}”, named:`, "");
      if (!name) return;
      const r = await this.host.quiet(["pipelines", "copy", item.arg, name, ...(item.dataset ? ["--bids", item.dataset] : [])]);
      if (r.code !== 0) return this.host.note((r.stderr || r.stdout).trim().split("\n").pop() ?? "That did not work", "error");
      this.host.changed();
      this.host.tui({ load_pipeline: name, tab: "pipeline" });
      this.host.note(`“${name}” is in your pipelines and open in the TUI. Save it from there as you change it.`, "info");
    })();
    const entries: MenuEntry[] = [["Start from", null]];
    for (const [kind, title] of [["default", "Defaults"], ["custom", "Custom pipelines"], ["toolbox", "Toolbox pipelines"]] as const) {
      const these = starts.filter((i) => i.kind === kind);
      if (!these.length) continue;
      entries.push([title, null], ...these.map((i): MenuEntry => [i.name, () => pick(i)]));
    }
    popupMenu(anchor, entries);
  }
}
