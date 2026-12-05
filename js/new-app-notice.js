/**
 * "QSMbly has changed": a notice shown over the new app (app/, QSMxT's page run in the browser) the
 * first time it opens, with a link to the previous app (old/), until "Don't show again" is ticked.
 *
 * build-pages.yml adds this script to app/index.html, which comes from QSMxT unchanged otherwise.
 * It runs before the app has started and needs nothing from it: the app shows its page (and so
 * this notice, a child of <body>) once it is set up. An in-page dialog, never a native one.
 */
(function () {
  var KEY = 'qsmbly-new-app-notice-dismissed';
  try {
    if (localStorage.getItem(KEY)) return;
  } catch {
    // Storage blocked: show the notice each time rather than never.
  }

  var style = document.createElement('style');
  style.textContent = [
    '.qb-notice{position:fixed;inset:0;z-index:2147483000;display:grid;place-items:center;padding:16px;',
    'background:rgba(5,7,10,.62);font:14px/1.5 "Inter Variable",system-ui,-apple-system,"Segoe UI",sans-serif}',
    '.qb-notice-box{box-sizing:border-box;width:min(480px,100%);padding:22px 24px 18px;border-radius:12px;',
    'background:#181b22;color:#e6e8ec;border:1px solid #2a2f3a;box-shadow:0 18px 50px rgba(0,0,0,.5)}',
    '.qb-notice h2{margin:0 0 10px;font-size:18px;font-weight:600}',
    '.qb-notice p{margin:0 0 10px;color:#c3c8d1}',
    '.qb-notice a{color:#60a5fa}',
    '.qb-notice-foot{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-top:16px}',
    '.qb-notice label{display:flex;align-items:center;gap:8px;color:#9aa4b0;cursor:pointer}',
    '.qb-notice button{font:inherit;font-weight:600;padding:8px 18px;border:0;border-radius:8px;',
    'background:#3b82f6;color:#fff;cursor:pointer}',
    '.qb-notice button:hover{background:#2563eb}',
  ].join('');

  var notice = document.createElement('div');
  notice.className = 'qb-notice';
  notice.setAttribute('role', 'dialog');
  notice.setAttribute('aria-modal', 'true');
  notice.setAttribute('aria-labelledby', 'qb-notice-title');
  notice.innerHTML = [
    '<div class="qb-notice-box">',
    '<h2 id="qb-notice-title">QSMbly has changed</h2>',
    '<p>QSMbly now runs QSMxT itself in your browser: the same pipelines, terminal and TUI, and the',
    ' same outputs as QSMxT on a computer. Your data still stays on your device.</p>',
    '<p>The previous QSMbly is still available at <a href="../old/#app">QSMbly (previous version)</a>.</p>',
    '<div class="qb-notice-foot">',
    '<label><input type="checkbox"> Don\'t show again</label>',
    '<button type="button">Continue</button>',
    '</div></div>',
  ].join('');

  /** @type {HTMLInputElement} */
  var dontShow = /** @type {HTMLInputElement} */ (notice.querySelector('input'));
  var button = /** @type {HTMLButtonElement} */ (notice.querySelector('button'));

  function close() {
    if (dontShow.checked) {
      try {
        localStorage.setItem(KEY, '1');
      } catch {
        // Not remembered; it shows again next time.
      }
    }
    notice.remove();
  }

  button.addEventListener('click', close);
  notice.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') close();
  });

  function show() {
    document.head.appendChild(style);
    document.body.appendChild(notice);
    button.focus();
  }
  if (document.body) show();
  else document.addEventListener('DOMContentLoaded', show);
})();
