/**
 * Why the workspace could not start, in words a user can act on.
 *
 * main.js starts the engine worker and asks it for the schema and defaults; when that fails, the
 * error comes from the browser (the worker's script did not load), from the WebAssembly bundle
 * (no memory for it, or files of two versions mixed during an update) or from the engine itself.
 * {@link startupProblem} names which, and the boot panel (js/boot.js) shows it with a Reload
 * button.
 */

/** The engine worker's script, or a module it imports, did not load. */
export class WorkerLoadFailed extends Error {
  /** @param {string} [detail] what the browser said, if anything */
  constructor(detail) {
    super(detail ? `The engine worker did not load: ${detail}` : 'The engine worker did not load');
    this.name = 'WorkerLoadFailed';
  }
}

/**
 * @typedef {{ title: string, detail: string, error: string }} StartupProblem
 */

const MEMORY = /out of memory|could not allocate|allocation failed|cannot allocate|Array buffer allocation|WebAssembly\.Memory\(\)/i;
const MIXED = /LinkError|CompileError|Import #\d|imported function|is not a function|does not provide an export|Unexpected token|magic word|expected magic/i;

/**
 * What went wrong when the workspace could not start, and what the user can do.
 * @param {unknown} error
 * @param {{ isolated?: boolean }} [context] whether the page is cross-origin isolated
 * @returns {StartupProblem}
 */
export function startupProblem(error, { isolated = true } = {}) {
  const message = error instanceof Error ? error.message : String(error);
  const name = error instanceof Error ? error.name : '';
  const isolation = isolated
    ? ''
    : ' This browser also blocks the isolation QSMbly uses for multi-core runs (private browsing can do this).';
  if (error instanceof WorkerLoadFailed || name === 'WorkerLoadFailed') {
    return {
      title: 'QSMbly’s engine did not download',
      detail: `Check the connection, then reload the page.${isolation}`,
      error: message,
    };
  }
  if (name === 'RangeError' || MEMORY.test(message)) {
    return {
      title: 'Not enough memory on this device to start the engine',
      detail: 'Close other tabs or apps, then reload the page. A computer with more memory may be needed.',
      error: message,
    };
  }
  if (name === 'LinkError' || name === 'CompileError' || MIXED.test(message)) {
    return {
      title: 'An update is loading',
      detail: 'Some of QSMbly’s files are from the new version and some from the old. Reload the page.',
      error: message,
    };
  }
  return {
    title: 'The workspace could not start',
    detail: `Reload the page. If it happens again, please report the message below.${isolation}`,
    error: message,
  };
}
