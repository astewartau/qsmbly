import { readFileSync } from 'node:fs';
import { recordedProviders, formatCommand, commandParts } from './exports.js';
import { setPath } from './store/session.js';

const fixture = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const browser = fixture('config-browser.json');
const facts = fixture('facts-example.json');
const recorded = fixture('graphs.json');
const providers = recordedProviders(recorded, browser);
const configOf = (edits) => edits.reduce((c, [p, v]) => setPath(c, p, v), browser);
const ids = (graph) => graph.nodes.map((n) => n.id);

describe('formatCommand', () => {
  test('puts <output_dir> after <bids_dir> and each flag on a line of its own', () => {
    expect(formatCommand('qsmxt run <bids_dir> --qsm-algorithm tgv --do-swi'))
      .toBe('qsmxt run <bids_dir> <output_dir> \\\n  --qsm-algorithm tgv \\\n  --do-swi');
  });

  test('leaves a command that already names the output alone', () => {
    expect(formatCommand('qsmxt run <bids_dir> <output_dir>')).toBe('qsmxt run <bids_dir> <output_dir>');
    expect(formatCommand('')).toBe('');
  });

  test('keeps quoted values whole', () => {
    expect(commandParts("qsmxt run <bids_dir> --orientation-group 'acq a' --cosmos-magnitude-weighting"))
      .toEqual([['qsmxt', 'run', '<bids_dir>'], ['--orientation-group', "'acq a'"], ['--cosmos-magnitude-weighting']]);
  });
});

describe('recordedProviders', () => {
  test('the browser profile: its graph, Mermaid, command and settings file, exactly', async () => {
    const graph = await providers.graph(browser, facts);
    expect(graph.approximate).toBeUndefined();
    expect(ids(graph.graph)).toEqual(['load', 'scale_phase', 'magnitude', 'mask', 'unwrap', 'bgremove', 'invert', 'reference', 'output_space']);
    expect(graph.graph.items.length).toBeGreaterThan(0);
    expect(graph.mermaid).toMatch(/^flowchart/);
    expect(await providers.command(browser)).toEqual({ command: 'qsmxt run <bids_dir>' });
    const { toml, approximate } = await providers.toml(browser);
    expect(approximate).toBeUndefined();
    expect(toml).toContain('[inversion]');
    expect(toml).toContain('algorithm = "vsharp"');
  });

  test('a recorded choice: the engine\'s answers for it', async () => {
    const tgv = configOf([['inversion.algorithm', 'tgv']]);
    const { graph } = await providers.graph(tgv, facts);
    expect(ids(graph)).not.toContain('bgremove');
    expect(await providers.command(tgv)).toEqual({ command: 'qsmxt run <bids_dir> --qsm-algorithm tgv' });
    expect((await providers.toml(tgv)).toml).toContain('algorithm = "tgv"');
  });

  test('two passes', async () => {
    const { graph } = await providers.graph(configOf([['masking.two_pass', true]]), facts);
    expect(graph.two_pass).toBe(true);
    expect(graph.nodes.some((n) => n.branch === 'reliable')).toBe(true);
  });

  test('the scan matters: SWI without magnitude is a graph of its own', async () => {
    const swi = configOf([['pipeline.do_swi', true]]);
    const withMagnitude = await providers.graph(swi, facts);
    const without = await providers.graph(swi, { ...facts, has_magnitude: false });
    expect(ids(withMagnitude.graph)).toContain('swi');
    expect(ids(without.graph)).not.toEqual(ids(withMagnitude.graph));
  });

  test('choices never recorded together: the nearest graph, and the command composed from each, marked approximate', async () => {
    const both = configOf([['inversion.algorithm', 'rts'], ['field_mapping.unwrapping_algorithm', 'laplacian']]);
    const graph = await providers.graph(both, facts);
    expect(graph.approximate).toBe(true);
    const command = await providers.command(both);
    expect(command.approximate).toBe(true);
    const [head, ...flags] = commandParts(command.command);
    expect(head).toEqual(['qsmxt', 'run', '<bids_dir>']);
    expect(flags.sort()).toEqual([['--qsm-algorithm', 'rts'], ['--unwrapping-algorithm', 'laplacian']]);
  });

  test('turning a recorded choice back off drops its flags', async () => {
    const off = configOf([['inversion.algorithm', 'rts'], ['pipeline.do_swi', true]]);
    const command = await providers.command(setPath(off, 'pipeline.do_swi', false));
    expect(command.command).toBe('qsmxt run <bids_dir> --qsm-algorithm rts');
  });

  test('a setting no recorded config changes makes the answer approximate', async () => {
    const tweaked = setPath(browser, 'bg_removal.vsharp.max_radius', 9);
    expect((await providers.graph(tweaked, facts)).approximate).toBe(true);
    expect((await providers.toml(tweaked)).approximate).toBe(true);
  });
});

describe('importToml', () => {
  const ok = recorded.imports.filter((i) => !('error' in i));
  const broken = recorded.imports.filter((i) => 'error' in i);

  test('a recorded settings file becomes its config', async () => {
    const tgv = /** @type {any} */ (ok.find((i) => i.changes.some(([p, v]) => p === 'inversion.algorithm' && v === 'tgv')));
    const { config, warnings } = await providers.importToml(tgv.text);
    expect(config.inversion.algorithm).toBe('tgv');
    expect(warnings).toEqual([]);
  });

  test('line endings and surrounding space do not matter', async () => {
    const { config } = await providers.importToml(`\n${ok[0].text.replace(/\n/g, '\r\n')}  \n`);
    expect(config).toEqual(browser);
  });

  test('an old setting is read with a warning', async () => {
    const old = /** @type {any} */ (ok.find((i) => i.warnings.length));
    const { warnings } = await providers.importToml(old.text);
    expect(warnings[0]).toMatch(/deprecated/);
  });

  test('a broken file is refused with the engine\'s reason', async () => {
    expect(broken.length).toBeGreaterThanOrEqual(2);
    await expect(providers.importToml('this is not toml {{{')).rejects.toThrow(/TOML parse error/);
    const unknown = /** @type {any} */ (broken.find((i) => /no-such-method/.test(i.text)));
    await expect(providers.importToml(unknown.text)).rejects.toThrow(/unknown variant `no-such-method`/);
  });

  test('a file it did not record is refused in plain words', async () => {
    await expect(providers.importToml('[inversion]\nalgorithm = "rts"\n')).rejects.toThrow(/reads back only the settings files it wrote/);
  });
});
