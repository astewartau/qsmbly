/**
 * Entry point of the new workspace (next.html). Until it runs on the engine (U2), it shows the
 * engine's recorded answers about the example data (fixtures/) and synthetic volumes.
 */
import '@preact/signals'; // lets components re-render on the signals they read
import { render } from 'preact';
import { html } from './html.js';
import { App } from './components/App.js';
import { createSession } from './store/session.js';
import { VolumeStore } from './store/volumes.js';
import { loadFixtures, recordedPlanner, putPhantom } from './fixtures.js';
import { recordedSettingsView } from './settings-view.js';
import { loadRecordedExports, recordedProviders } from './exports.js';

const root = /** @type {HTMLElement} */ (document.getElementById('app'));

function storage() {
  try {
    return globalThis.localStorage ?? null;
  } catch {
    return null;
  }
}

try {
  const fixtures = await loadFixtures();
  const store = new VolumeStore();
  const session = createSession({
    defaults: fixtures.browserConfig,
    // Recorded plans until the workspace plans through the bindings (U2).
    planner: recordedPlanner(fixtures.plans, fixtures.browserConfig),
    // The seam for the engine's settings_view: recorded views until the bindings export it.
    settingsView: recordedSettingsView(fixtures.views, fixtures.browserConfig),
    storage: storage(),
    schedule: (run) => requestAnimationFrame(() => run()),
  });
  // ── The Pipeline and Command tabs' seams (exports.js): the run's graph, its command, its
  // settings file and reading one back. TEMPORARY: the engine's recorded answers; swap these
  // four for the worker's requests when the bindings export them.
  const providers = recordedProviders(await loadRecordedExports(), fixtures.browserConfig);
  // ──
  session.facts.value = fixtures.facts;
  putPhantom(fixtures.facts, store);
  session.ui.viewing.value = 'Chi';

  render(html`<${App} session=${session} store=${store} fixtures=${fixtures} providers=${providers} />`, root);
  // For the smoke tests and for poking at it from the console.
  Object.assign(globalThis, { qsmblyNext: { session, store, fixtures, providers } });
} catch (e) {
  root.textContent = `The workspace could not start: ${e instanceof Error ? e.message : e}`;
  throw e;
}
