import { readFileSync } from 'node:fs';
import { methodsLinks, linked, methodsParagraph, methodsMarkdown, methodsPlainText, referenceRuns } from './methods.js';
import { recordedProviders } from './exports.js';

const fixture = (name) => JSON.parse(readFileSync(new URL(`./fixtures/${name}`, import.meta.url), 'utf8'));
const browser = fixture('config-browser.json');
const facts = fixture('facts-example.json');
const recorded = fixture('graphs.json');
const providers = recordedProviders(recorded, browser);

/** A config with `edits` applied to the browser profile. */
function configWith(edits) {
  const c = structuredClone(browser);
  for (const [path, value] of edits) {
    const keys = path.split('.');
    let o = c;
    for (const k of keys.slice(0, -1)) o = o[k];
    o[keys[keys.length - 1]] = value;
  }
  return c;
}

describe('the recorded methods', () => {
  test('every step a sentence names is a box of the same entry\'s graph', async () => {
    for (const e of recorded.entries) {
      const config = configWith(e.edits);
      const scan = { ...facts, ...e.scan };
      const { graph } = await providers.graph(config, scan);
      const { methods } = await providers.methods(config, scan);
      const ids = new Set(graph.nodes.map((n) => n.id));
      for (const s of methods.sentences) for (const id of s.steps) expect(ids.has(id)).toBe(true);
    }
  });

  test('the references are the works the sentences cite, each with its text', async () => {
    const { methods } = await providers.methods(configWith([['pipeline.do_swi', true]]), facts);
    const cited = [...new Set(methods.sentences.flatMap((s) => s.citations))];
    expect(methods.references.map((r) => r.key)).toEqual(cited);
    for (const r of methods.references) expect(r.text).toMatch(/\(\d{4}\)/);
  });

  test('an unrecorded config gets the nearest recorded methods, marked approximate', async () => {
    const exact = await providers.methods(configWith([['inversion.algorithm', 'tgv']]), facts);
    expect(exact.approximate).toBeUndefined();
    expect(methodsParagraph(exact.methods)).toContain('Total Generalized Variation');
    const near = await providers.methods(configWith([['inversion.algorithm', 'tgv'], ['bg_removal.vsharp.max_radius', 9]]), facts);
    expect(near.approximate).toBe(true);
    expect(methodsParagraph(near.methods)).toContain('Total Generalized Variation');
  });
});

describe('methodsLinks', () => {
  const methods = {
    sentences: [
      { text: 'Opening.', steps: [], citations: ['a'] },
      { text: 'Mask.', steps: ['mask'], citations: [] },
      { text: 'Both passes.', steps: ['invert', 'invert-reliable'], citations: ['b'] },
      { text: 'Mask again.', steps: ['mask'], citations: [] },
    ],
    references: [{ key: 'a', text: 'A' }, { key: 'b', text: 'B' }],
  };
  const graph = /** @type {any} */ ({ nodes: [{ id: 'mask' }, { id: 'invert' }], edges: [], items: [], two_pass: false });

  test('maps boxes to sentences and back, keeping only the boxes drawn', () => {
    const links = methodsLinks(methods, graph);
    expect(links.stepsOf).toEqual([[], ['mask'], ['invert'], ['mask']]);
    expect(links.sentencesOf.get('mask')).toEqual([1, 3]);
    expect(links.sentencesOf.get('invert')).toEqual([2]);
    expect(links.sentencesOf.has('invert-reliable')).toBe(false);
    expect(methodsLinks(methods, null).stepsOf.every((s) => s.length === 0)).toBe(true);
  });

  test('lights up a box\'s sentences, or a sentence\'s boxes', () => {
    const links = methodsLinks(methods, graph);
    expect(linked(links, { step: 'mask' })).toEqual({ steps: new Set(['mask']), sentences: new Set([1, 3]) });
    expect(linked(links, { sentence: 2 })).toEqual({ steps: new Set(['invert']), sentences: new Set([2]) });
    expect(linked(links, { sentence: 0 })).toEqual({ steps: new Set(), sentences: new Set([0]) });
    expect(linked(links, {})).toEqual({ steps: new Set(), sentences: new Set() });
  });
});

describe('the text for copying', () => {
  test('Markdown is the engine\'s text: the sentences joined, the references listed', async () => {
    const { methods } = await providers.methods(browser, facts);
    const md = methodsMarkdown(methods);
    expect(md.startsWith(`# Methods\n\n${methods.sentences[0].text} ${methods.sentences[1].text}`)).toBe(true);
    expect(md).toContain('\n\n## References\n\n- ');
    expect(md.endsWith('\n')).toBe(true);
  });

  test('plain text has no Markdown', () => {
    const methods = {
      sentences: [{ text: 'One.', steps: [], citations: ['k'] }, { text: 'Two.', steps: [], citations: [] }],
      references: [{ key: 'k', text: 'Doe, J. (2020). "Title." *Journal*, 1:2. https://doi.org/10.1/x' }],
    };
    expect(methodsPlainText(methods)).toBe('One. Two.\n\nReferences\n\nDoe, J. (2020). "Title." Journal, 1:2. https://doi.org/10.1/x\n');
    expect(methodsPlainText({ sentences: methods.sentences, references: [] })).toBe('One. Two.\n');
  });

  test('a reference splits into text, emphasis and links', () => {
    expect(referenceRuns('A. *J*, 3. https://doi.org/10.1/x')).toEqual([
      { text: 'A. ' }, { text: 'J', em: true }, { text: ', 3. ' }, { text: 'https://doi.org/10.1/x', href: 'https://doi.org/10.1/x' },
    ]);
  });
});
