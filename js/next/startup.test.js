import { startupProblem, WorkerLoadFailed } from './startup.js';

describe('why the workspace could not start', () => {
  test('a worker that did not load is a download problem, with the isolation note when the page is not isolated', () => {
    const p = startupProblem(new WorkerLoadFailed(), { isolated: false });
    expect(p.title).toMatch(/did not download/);
    expect(p.detail).toMatch(/private browsing/);
    expect(startupProblem(new WorkerLoadFailed()).detail).not.toMatch(/private browsing/);
  });

  test('a bundle that gets no memory says the device is short of memory', () => {
    const e = new RangeError('WebAssembly.Memory(): could not allocate memory');
    expect(startupProblem(e).title).toMatch(/Not enough memory/);
    const posted = new Error('Out of memory: Cannot allocate Wasm memory for new instance');
    expect(startupProblem(posted).title).toMatch(/Not enough memory/);
  });

  test('files of two versions say an update is loading', () => {
    const e = new Error('WebAssembly.instantiate(): Import #3 "./qsm_wasm_bg.js" "__wbg_x": function import requires a callable');
    e.name = 'LinkError';
    expect(startupProblem(e).title).toMatch(/update is loading/);
  });

  test('anything else keeps the engine\'s message', () => {
    const p = startupProblem(new Error('settings: bad schema'));
    expect(p.title).toBe('The workspace could not start');
    expect(p.error).toBe('settings: bad schema');
  });
});
