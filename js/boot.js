/**
 * Start-up guard for both pages: says what is happening while QSMbly loads, and why when it
 * cannot start, instead of leaving a blank page or a button that does nothing.
 *
 * A classic script loaded in <head> before the page's modules, so it runs even when a module (or
 * a file it imports) fails to download. Until the page calls `qsmblyBoot.started()`:
 *
 * - a script of this site that fails to load, an uncaught error and an unhandled rejection show
 *   a panel with the reason and a Reload button;
 * - on next.html (`data-page="next"`), a panel says the page is still starting after a while,
 *   with what the browser allows (cross-origin isolation, service workers, memory);
 * - on index.html (`data-page="index"`), tapping Launch shows that QSMbly is still loading, and
 *   launches it as soon as it has started.
 *
 * The page reports its own failures with `qsmblyBoot.fail(title, detail, error)`.
 */
(function () {
  var script = document.currentScript;
  var page = (script && script.dataset.page) || '';
  var LAUNCHERS = ['landingLaunch', 'landingNavLaunch', 'landingLaunchTour'];
  var SLOW_MS = 20000;
  var started = false;
  var failed = false;
  /** @type {string | null} */
  var launchWanted = null;
  var panel = null;

  function css() {
    var style = document.createElement('style');
    style.textContent = [
      '.qb-panel{position:fixed;left:50%;bottom:24px;transform:translateX(-50%);z-index:2147483000;',
      'box-sizing:border-box;width:min(520px,calc(100vw - 32px));padding:16px 18px;border-radius:10px;',
      'background:#ffffff;color:#1b1f24;border:1px solid #d7dbe0;box-shadow:0 8px 30px rgba(0,0,0,.25);',
      'font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}',
      '.qb-panel h2{margin:0 0 6px;font-size:15px;font-weight:600}',
      '.qb-panel p{margin:0 0 8px}',
      '.qb-panel .qb-error,.qb-panel .qb-facts{font:12px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;',
      'color:#5b6570;word-break:break-word;margin:0 0 8px}',
      '.qb-panel button{font:inherit;padding:6px 14px;border-radius:6px;border:0;cursor:pointer;',
      'background:#2f6fdf;color:#fff}',
      '.qb-busy h2::before{content:"";display:inline-block;width:10px;height:10px;margin-right:8px;',
      'border:2px solid currentColor;border-right-color:transparent;border-radius:50%;',
      'animation:qb-spin .8s linear infinite;vertical-align:-1px}',
      '@keyframes qb-spin{to{transform:rotate(360deg)}}',
      '@media (prefers-color-scheme:dark){.qb-panel{background:#1f242c;color:#e6e9ee;border-color:#323a45}',
      '.qb-panel .qb-error,.qb-panel .qb-facts{color:#9aa4b0}}',
    ].join('');
    document.head.appendChild(style);
  }

  /** What the browser allows that QSMbly relies on, in one line. */
  function facts() {
    var parts = [];
    parts.push(window.crossOriginIsolated ? 'isolated' : 'not isolated');
    parts.push('serviceWorker' in navigator
      ? (navigator.serviceWorker.controller ? 'service worker active' : 'no service worker')
      : 'service workers unavailable');
    if (navigator.deviceMemory) parts.push('about ' + navigator.deviceMemory + ' GB memory');
    if (navigator.hardwareConcurrency) parts.push(navigator.hardwareConcurrency + ' cores');
    return parts.join(' · ');
  }

  /**
   * @param {string} title
   * @param {string} detail
   * @param {{ error?: string, busy?: boolean, reload?: boolean, facts?: boolean }} [opts]
   */
  function show(title, detail, opts) {
    opts = opts || {};
    if (!document.body) {
      document.addEventListener('DOMContentLoaded', function () { show(title, detail, opts); });
      return;
    }
    if (!panel) {
      css();
      panel = document.createElement('div');
      panel.setAttribute('role', 'alert');
      document.body.appendChild(panel);
    }
    panel.className = 'qb-panel' + (opts.busy ? ' qb-busy' : '');
    panel.textContent = '';
    var h = document.createElement('h2');
    h.textContent = title;
    panel.appendChild(h);
    if (detail) {
      var p = document.createElement('p');
      p.textContent = detail;
      panel.appendChild(p);
    }
    if (opts.error) {
      var e = document.createElement('p');
      e.className = 'qb-error';
      e.textContent = opts.error;
      panel.appendChild(e);
    }
    if (opts.facts) {
      var f = document.createElement('p');
      f.className = 'qb-facts';
      f.textContent = facts();
      panel.appendChild(f);
    }
    if (opts.reload) {
      var b = document.createElement('button');
      b.type = 'button';
      b.textContent = 'Reload';
      b.addEventListener('click', function () { location.reload(); });
      panel.appendChild(b);
    }
  }

  function hide() {
    if (panel) panel.remove();
    panel = null;
  }

  /** The first failure is the one to show: later ones follow from it. */
  function fail(title, detail, error) {
    if (started || failed) return;
    failed = true;
    show(title, detail, { error: error, reload: true, facts: true });
  }

  /** A script of this site, not a third party's (analytics, the ecosystem bar). */
  function ours(src) {
    try {
      return new URL(src, location.href).origin === location.origin;
    } catch (e) {
      return false;
    }
  }

  window.addEventListener('error', function (event) {
    if (started) return;
    var target = event.target;
    if (target && target !== window && target.tagName === 'SCRIPT') {
      // Only the page's own modules and scripts under js/ (not third parties', nor the ecosystem
      // bar, which a local server may serve from this origin).
      if (!ours(target.src) || !(target.type === 'module' || /\/js\//.test(target.src))) return;
      fail('QSMbly did not finish downloading',
        'Part of the page did not load. Check the connection, then reload the page.',
        target.src.split('/').pop());
      return;
    }
    if (event.message) {
      // The isolation shim reports its own trouble, and the page runs without it (one core).
      if (event.filename && (!ours(event.filename) || /coi-serviceworker/.test(event.filename))) return;
      var where = event.filename ? ' (' + event.filename.split('/').pop() + ':' + event.lineno + ')' : '';
      fail('QSMbly could not start', 'Reload the page. If it happens again, please report the message below.',
        event.message + where);
    }
  }, true);

  window.addEventListener('unhandledrejection', function (event) {
    if (started) return;
    var reason = event.reason;
    var message = reason && reason.message ? reason.message : String(reason);
    // A dynamic import of one of this site's modules that did not download.
    if (/Failed to fetch dynamically imported module|error loading dynamically imported module|Importing a module script failed/i.test(message)) {
      fail('QSMbly did not finish downloading',
        'Part of the page did not load. Check the connection, then reload the page.', message);
      return;
    }
    fail('QSMbly could not start', 'Reload the page. If it happens again, please report the message below.', message);
  });

  if (page === 'index') {
    // The landing page's buttons are wired by the app module; until it has started, say so.
    document.addEventListener('click', function (event) {
      if (started) return;
      var target = event.target && event.target.closest ? event.target.closest('a,button') : null;
      if (!target || LAUNCHERS.indexOf(target.id) < 0) return;
      event.preventDefault();
      event.stopImmediatePropagation();
      if (failed) return;
      launchWanted = target.id;
      show('QSMbly is still loading', 'It opens as soon as it is ready.', { busy: true });
    }, true);
  }

  if (page === 'next') {
    setTimeout(function () {
      if (started || failed) return;
      show('QSMbly is still starting', 'This is taking longer than usual. It may be a slow connection; if nothing changes, reload the page.',
        { busy: true, reload: true, facts: true });
    }, SLOW_MS);
  }

  window.qsmblyBoot = {
    /** The page is up: its own handlers take over from here. */
    started: function () {
      if (started) return;
      started = true;
      hide();
      if (launchWanted) {
        var button = document.getElementById(launchWanted);
        launchWanted = null;
        if (button) button.click();
      }
    },
    fail: fail,
    /** For the page's own start-up text. */
    facts: facts,
  };
})();
