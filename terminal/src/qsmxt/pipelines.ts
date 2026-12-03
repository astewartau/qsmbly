/**
 * Saved pipelines on the page: the library (`QSMXT_PIPELINES_DIR`, kept in /data/.qsmxt so it is
 * stored with the files), read from its folder as the TUI and `qsmxt pipelines` read it, and
 * changed through `qsmxt pipelines` itself. A Pipelines section (the Datasets tab) lists them with
 * Load in TUI, Rename, Duplicate, Export, Delete, and Import / Save the TUI's settings; Run ▸ runs
 * a dataset, or the subjects and runs chosen, with one of them (`--pipeline`), or a built-in, or
 * the TUI's settings, at once.
 */
import { ask, askText } from "../app/ui.ts";
import { popupMenu } from "./runhead.ts";
import type { QuietResult, ValidateReport } from "./recognise.ts";
import type { Vfs } from "./vfs.ts";

/** Where the page keeps the library (stored with /data). */
export const LIBRARY = "/data/.qsmxt/pipelines";

function el<K extends keyof HTMLElementTagNameMap>(tag: K, className = "", text = ""): HTMLElementTagNameMap[K] {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text) element.textContent = text;
  return element;
}

const quoteArg = (s: string) => (/^[\w./@=+:,-]+$/.test(s) ? s : `'${s.replace(/'/g, "'\\''")}'`);

export interface SavedPipeline {
  slug: string;
  name: string;
  description: string;
  modified: string;
}

/** The library's pipelines, from their files' `[saved_pipeline]` tables. */
export function readLibrary(vfs: Vfs): SavedPipeline[] {
  let entries: [string, unknown][] = [];
  try {
    entries = vfs.list(LIBRARY);
  } catch {
    return [];
  }
  const out: SavedPipeline[] = [];
  for (const [file] of entries) {
    if (!file.endsWith(".toml")) continue;
    let text = "";
    try {
      text = new TextDecoder().decode(vfs.readFile(`${LIBRARY}/${file}`));
    } catch {
      continue;
    }
    const table = text.match(/^\[saved_pipeline\]\s*\n([\s\S]*?)(?=^\[|$(?![\s\S]))/m)?.[1] ?? "";
    const field = (key: string) => {
      const m = table.match(new RegExp(`^${key}\\s*=\\s*"((?:[^"\\\\]|\\\\.)*)"`, "m"));
      return m ? m[1].replace(/\\"/g, '"').replace(/\\\\/g, "\\") : "";
    };
    const slug = file.replace(/\.toml$/, "");
    out.push({ slug, name: field("name") || slug, description: field("description"), modified: field("modified") });
  }
  return out.sort((a, b) => a.name.localeCompare(b.name));
}

export interface PipelinesHost {
  vfs: Vfs;
  /** `qsmxt <args>` out of sight. */
  quiet(args: string[]): Promise<QuietResult>;
  /** Runs a command line in a job tab of its own. */
  command(line: string): void;
  note(text: string, kind?: "info" | "error"): void;
  /** Hands the TUI a message (starting it if needed). */
  tui(message: Record<string, unknown>): void;
  /** The TUI's settings written to `path`; false when they could not be. */
  saveTuiSettings(path: string): Promise<boolean>;
  download(bytes: Uint8Array, name: string): void;
  /** Lists changed: redraw what shows them. */
  changed(): void;
}

/** `qsmxt pipelines <args>`, saying what went wrong; whether it worked. */
async function pipelines(host: PipelinesHost, args: string[], done: string): Promise<boolean> {
  const r = await host.quiet(["pipelines", ...args]);
  if (r.code !== 0) {
    host.note((r.stderr || r.stdout).trim().split("\n").pop() || `qsmxt pipelines ${args[0]} failed`, "error");
    return false;
  }
  host.note(done, "info");
  host.changed();
  return true;
}

/** Adds a pipeline file to the library, asking for a name when the file has none. */
export async function importPipeline(host: PipelinesHost, file: File): Promise<void> {
  const path = `/tmp/qsmxt-import/${file.name.replace(/[^\w.-]/g, "_")}`;
  host.vfs.mkdirp("/tmp/qsmxt-import");
  host.vfs.writeFile(path, new Uint8Array(await file.arrayBuffer()));
  const named = /^\[saved_pipeline\][\s\S]*?^name\s*=/m.test(new TextDecoder().decode(host.vfs.readFile(path)));
  const name = named ? undefined : await askText("This settings file has no pipeline name. Save it as:", file.name.replace(/\.toml$/, "").replace(/[_-]+/g, " "));
  if (!named && !name) return;
  await pipelines(host, ["import", path, ...(name ? ["--name", name] : [])], `Added ${name ?? file.name} to your pipelines.`);
}

/** The TUI's settings saved in the library under a name asked for. */
export async function saveTuiAsPipeline(host: PipelinesHost): Promise<void> {
  const name = await askText("Save the TUI's settings as a pipeline named:", "");
  if (!name) return;
  const path = `/tmp/qsmxt-import/tui-${Date.now().toString(36)}.toml`;
  host.vfs.mkdirp("/tmp/qsmxt-import");
  if (!(await host.saveTuiSettings(path))) return host.note("The TUI did not write its settings.", "error");
  await pipelines(host, ["import", path, "--name", name], `Saved “${name}” to your pipelines.`);
}

/** One pipeline's actions. */
function actions(host: PipelinesHost, p: SavedPipeline): [string, () => void][] {
  return [
    ["Load in TUI", () => host.tui({ load_pipeline: p.slug, tab: "pipeline" })],
    ["Rename…", () => void (async () => {
      const name = await askText(`Rename “${p.name}” to:`, p.name);
      if (name && name !== p.name) await pipelines(host, ["rename", p.slug, name], `Renamed to “${name}”.`);
    })()],
    ["Duplicate…", () => void (async () => {
      const name = await askText(`Copy “${p.name}” as:`, `${p.name} copy`);
      if (name) await pipelines(host, ["copy", p.slug, name], `Copied as “${name}”.`);
    })()],
    ["Export", () => void (async () => {
      const path = `/tmp/qsmxt-import/export-${p.slug}.toml`;
      host.vfs.mkdirp("/tmp/qsmxt-import");
      const r = await host.quiet(["pipelines", "export", p.slug, path]);
      if (r.code !== 0 || !host.vfs.exists(path)) return host.note((r.stderr || "Export failed").trim(), "error");
      host.download(host.vfs.readFile(path).slice(), `${p.slug}.toml`);
    })()],
    ["Delete…", () => void (async () => {
      if (await ask(`Delete “${p.name}” from your pipelines? Results made with it are kept.`, { confirm: "Delete", danger: true })) {
        await pipelines(host, ["rm", p.slug], `Deleted “${p.name}”.`);
      }
    })()],
  ];
}

/** The Pipelines section: the library's pipelines, Import and Save the TUI's settings. */
export class PipelinesSection {
  readonly element = el("div", "pipelines");
  private open = false;
  private readonly input = el("input");

  constructor(private readonly host: PipelinesHost) {
    try {
      this.open = sessionStorage.getItem("qsmxt-pipelines-open") === "1";
    } catch {}
    this.input.type = "file";
    this.input.accept = ".toml,text/plain";
    this.input.hidden = true;
    this.input.addEventListener("change", () => {
      const file = this.input.files?.[0];
      this.input.value = "";
      if (file) void importPipeline(host, file);
    });
    this.render();
  }

  /** Chooses a pipeline file to import. */
  chooseFile(): void {
    this.input.click();
  }

  render(): void {
    const list = readLibrary(this.host.vfs);
    const head = el("div", "pipelines-head");
    const twisty = el("button", "datasets-twisty", this.open ? "▾" : "▸");
    twisty.type = "button";
    twisty.addEventListener("click", () => this.toggle());
    const title = el("button", "pipelines-title", `Pipelines (${list.length})`);
    title.type = "button";
    title.title = "Your saved pipelines (kept with your files, in /data/.qsmxt)";
    title.addEventListener("click", () => this.toggle());
    const more = el("button", "datasets-more", "⋯");
    more.type = "button";
    more.title = "Import or save a pipeline";
    more.addEventListener("click", () => popupMenu(more, [
      ["Import pipeline…", () => this.chooseFile()],
      ["Save the TUI's settings as…", () => void saveTuiAsPipeline(this.host)],
    ]));
    head.append(twisty, title, more);
    const children: HTMLElement[] = [head, this.input];
    if (this.open) {
      if (!list.length) children.push(el("p", "datasets-empty", "None yet: save the TUI's settings as one (⋯), or import a pipeline file."));
      for (const p of list) {
        const row = el("div", "datasets-row");
        const main = el("button", "datasets-row-main");
        main.type = "button";
        main.title = `${p.name}${p.description ? `\n${p.description}` : ""}\nClick: its actions`;
        main.append(el("span", "datasets-row-label", p.name), el("span", "datasets-row-detail", p.description));
        main.addEventListener("click", () => popupMenu(main, actions(this.host, p)));
        main.addEventListener("contextmenu", (event) => {
          event.preventDefault();
          popupMenu(main, actions(this.host, p));
        });
        row.append(main);
        children.push(row);
      }
    }
    this.element.replaceChildren(...children);
  }

  private toggle(): void {
    this.open = !this.open;
    try {
      sessionStorage.setItem("qsmxt-pipelines-open", this.open ? "1" : "0");
    } catch {}
    this.render();
  }
}

/**
 * Run ▸: the pipelines to run `bids` with (its runs `includes`, or all): the library's, the
 * built-ins this dataset can run, and the TUI's settings. One goes at once.
 */
export function runMenu(host: PipelinesHost, anchor: HTMLElement, bids: string, includes: string[], report?: ValidateReport, tuiRunning = false): void {
  const include = includes.length ? ` --include ${includes.map(quoteArg).join(" ")}` : "";
  const run = (pipeline: string[]) => host.command(`qsmxt run ${quoteArg(bids)} ${pipeline.join(" ")}${include}`.replace(/\s+/g, " ").trim());
  const items: [string, () => void][] = [["QSMxT defaults", () => run([])]];
  for (const p of readLibrary(host.vfs)) items.push([p.name, () => run(["--pipeline", quoteArg(p.slug)])]);
  const builtIns = new Map<string, string>();
  for (const r of report?.runs ?? []) for (const p of r.pipelines) if (p.ok && p.name !== "QSMxT defaults") builtIns.set(p.id, p.name);
  for (const [id, name] of builtIns) items.push([`${name} (built in)`, () => run(["--pipeline", quoteArg(id)])]);
  if (tuiRunning) {
    items.push(["The TUI's settings", () => void (async () => {
      const path = `/tmp/qsmxt-import/tui-run-${Date.now().toString(36)}.toml`;
      host.vfs.mkdirp("/tmp/qsmxt-import");
      if (await host.saveTuiSettings(path)) run(["--config", quoteArg(path)]);
      else host.note("The TUI did not write its settings.", "error");
    })()]);
  }
  popupMenu(anchor, items);
}
