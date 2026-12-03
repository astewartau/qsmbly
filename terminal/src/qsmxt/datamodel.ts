/**
 * What the page knows about a dataset's runs beyond the recogniser's reports, read from /data:
 * which runs have QSMxT results (done or failed, from each run's `.pipeline_state.json`), and
 * which have a mask edited by hand (`derivatives/qsmxt-mask`, what `--use-custom-masks qsmxt-mask`
 * reads). Shared by the Datasets sidebar, the Welcome cards, the run view and the QC grid.
 *
 * Results are keyed by dataset, variant and run, so a sweep's variants (each a derivatives folder
 * of its own) can sit beside the plain results without another model.
 */
import type { Vfs } from "./vfs.ts";

export type RunResult = "done" | "failed";

/** Where QSMxT's results for a dataset are: the plain run's folder, or a variant's. */
export interface ResultsSource {
  dataset: string;
  /** Undefined for the plain results (`derivatives/qsmxt`). */
  variant?: string;
  deriv: string;
}

/** The results folders of `bids`: the plain one, when it is there. */
export function resultsSources(vfs: Vfs, bids: string): ResultsSource[] {
  const plain = `${bids}/derivatives/qsmxt`;
  return vfs.exists(plain) ? [{ dataset: bids, deriv: plain }] : [];
}

/** Each run's result in `deriv`, by run key. */
export function runResults(vfs: Vfs, deriv: string): Map<string, RunResult> {
  const out = new Map<string, RunResult>();
  let paths: string[] = [];
  try {
    paths = [...vfs.walk(`${deriv}/workflow`)].map(([p]) => p).filter((p) => p.endsWith("/.pipeline_state.json"));
  } catch {
    return out;
  }
  for (const path of paths) {
    try {
      const state = JSON.parse(new TextDecoder().decode(vfs.readFile(path))) as { run_key?: string; status?: string; completed_steps?: object };
      if (!state.run_key) continue;
      // `complete` once every step ran; a run that stopped (failed, or was stopped) stays `pending`.
      out.set(state.run_key, state.status === "complete" ? "done" : "failed");
    } catch {}
  }
  return out;
}

/** The masks edited by hand for `bids`'s runs, by run key. */
export function customMasks(vfs: Vfs, bids: string): Map<string, string> {
  const out = new Map<string, string>();
  try {
    for (const [path] of vfs.walk(`${bids}/derivatives/qsmxt-mask`)) {
      const m = path.match(/\/([^/]+)_mask\.nii(\.gz)?$/);
      if (m) out.set(m[1], path);
    }
  } catch {}
  return out;
}

/** A run key's parts: `sub-3_ses-1_acq-x_MEGRE` → subject 3, session 1, the rest. */
export function keyParts(key: string): { subject: string; session?: string; rest: string } {
  const parts = key.split("_");
  const subject = parts.find((p) => p.startsWith("sub-"))?.slice(4) ?? key;
  const session = parts.find((p) => p.startsWith("ses-"))?.slice(4);
  const rest = parts.filter((p) => !p.startsWith("sub-") && !p.startsWith("ses-")).join(" · ") || "run";
  return { subject, session, rest };
}
