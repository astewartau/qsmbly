/**
 * The seams for the Pipeline and Command tabs: the run's graph (qsmxt-engine
 * `pipeline_graph::pipeline_graph` and `PipelineGraph::to_mermaid`), its methods text sentence by
 * sentence (`methods::methods_structured`, for "QSMbly"), its `qsmxt run` command
 * (`generate_command`), its settings file (`PipelineConfig::to_toml_selected`) and reading a
 * settings file back (`PipelineConfig::from_toml_migrating`).
 *
 * The tabs only ever call a {@link Providers}. Until the workspace runs on the engine, the one in
 * use is {@link recordedProviders}: the engine's answers for the configs it recorded
 * (fixtures/graphs.json, written by scripts/next-schema-fixtures.mjs). Swapping in the engine is
 * one change in main.js. The bindings already have `generate_command_wasm` and
 * `config_json_to_toml_selected_wasm`; the graph, the methods and reading a settings file need
 * bindings of `pipeline_graph`, `methods_structured` and `from_toml_migrating`.
 *
 * TEMPORARY: recordedProviders. For a config the engine did not record it answers with the
 * nearest recorded one (the command: the recorded flags of each changed choice, put together) and
 * says so (`approximate`); it reads back only the settings files it recorded. Delete it when the
 * bindings land.
 *
 * @typedef {Record<string, any>} PipelineConfig
 * @typedef {import('./protocol.js').ScanFacts} ScanFacts
 *
 * @typedef {'main' | 'reliable'} Branch
 *
 * @typedef {object} GraphNode - qsmxt-engine `pipeline_graph::Node`
 * @property {string} id - the step's name (`mask`, `invert-reliable`)
 * @property {string} label
 * @property {string | null} algorithm
 * @property {string | null} algorithm_label
 * @property {string[]} settings - in the methods text's words
 * @property {Branch | null} branch - a two-pass run's per-pass steps
 * @property {string | null} enabled_by - the setting that asked for the step (an optional step)
 * @property {string | null} only_when - when the step does anything, if that is not known yet
 * @property {string[]} models
 * @property {string[]} reads - item keys
 * @property {string[]} writes
 *
 * @typedef {{ from: string, to: string, items: string[] }} GraphEdge
 *
 * @typedef {object} GraphItem - qsmxt-engine `pipeline_graph::ItemInfo`
 * @property {string} key
 * @property {string} label
 * @property {string | null} units
 * @property {string} kind
 * @property {string | null} bids_name
 * @property {boolean} published
 *
 * @typedef {object} PipelineGraph - qsmxt-engine `pipeline_graph::PipelineGraph`
 * @property {GraphNode[]} nodes - in run order
 * @property {GraphEdge[]} edges
 * @property {GraphItem[]} items
 * @property {boolean} two_pass
 *
 * @typedef {object} MethodsSentence - qsmxt-engine `methods::Sentence`
 * @property {string} text
 * @property {string[]} steps - the graph's boxes it describes, by node id (none, or several)
 * @property {string[]} citations - reference keys
 *
 * @typedef {{ key: string, text: string }} MethodsReference - `text` is Markdown
 *
 * @typedef {object} Methods - qsmxt-engine `methods::Methods`
 * @property {MethodsSentence[]} sentences - joined by spaces, they are the paragraph
 * @property {MethodsReference[]} references - in the order the sentences first cite them
 *
 * @typedef {{ graph: PipelineGraph, mermaid: string, approximate?: boolean }} GraphResult
 * @typedef {{ methods: Methods, approximate?: boolean }} MethodsResult
 * @typedef {{ command: string, approximate?: boolean }} CommandResult
 * @typedef {{ toml: string, approximate?: boolean }} TomlResult
 * @typedef {{ config: PipelineConfig, warnings: string[] }} ImportResult
 *
 * @typedef {object} Providers
 * @property {(config: PipelineConfig, facts: ScanFacts) => Promise<GraphResult>} graph
 * @property {(config: PipelineConfig, facts: ScanFacts) => Promise<MethodsResult>} methods - the
 *   methods text of a run of `config` on the scan, each sentence with the graph's boxes it describes
 * @property {(config: PipelineConfig) => Promise<CommandResult>} command - `qsmxt run <bids_dir> …`
 * @property {(config: PipelineConfig) => Promise<TomlResult>} toml - the settings file
 * @property {(text: string) => Promise<ImportResult>} importToml - rejects with the reason a file
 *   cannot be read
 *
 * @typedef {object} RecordedEntry
 * @property {string} [name]
 * @property {[string, unknown][]} edits - on the browser profile
 * @property {Partial<ScanFacts>} [scan]
 * @property {boolean} two_pass
 * @property {number[]} nodes - into `nodes`
 * @property {[string, string, number][]} edges - from, to, items (into `lists`)
 * @property {number[]} mermaid - lines
 * @property {number[]} methods - sentences (into `sentences`)
 * @property {string} command
 * @property {number[]} toml - [start, deleted, ...added lines]: the span of `base` it replaces
 *
 * @typedef {object} RecordedExports - fixtures/graphs.json
 * @property {Record<string, GraphItem>} items
 * @property {GraphNode[]} nodes
 * @property {string[][]} lists
 * @property {string[]} lines
 * @property {MethodsSentence[]} sentences
 * @property {Record<string, string>} references - each cited work's text, by key
 * @property {number[]} base - the browser profile's settings file
 * @property {RecordedEntry[]} entries - entries[0] is the browser profile's
 * @property {({ text: string, error: string } | { text: string, changes: [string, unknown][], warnings: string[] })[]} imports
 */
import { getPath, setPath, configChanges } from './store/session.js';

/**
 * @param {string} [base] - where fixtures/ is
 * @returns {Promise<RecordedExports>}
 */
export async function loadRecordedExports(base = new URL('./fixtures/', import.meta.url).href) {
  const res = await fetch(new URL('graphs.json', base));
  if (!res.ok) throw new Error(`fixture graphs.json: HTTP ${res.status}`);
  return res.json();
}

const same = (a, b) => JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
/** @param {[string, unknown][]} edits */
const key = (edits) => edits.map(([p, v]) => `${p}=${JSON.stringify(v ?? null)}`).sort().join('&');

/**
 * Split a `qsmxt run` command into its words and its flags: `[['qsmxt', 'run', '<bids_dir>'],
 * ['--qsm-algorithm', 'tgv'], …]`. Quoted values stay whole.
 * @param {string} command
 * @returns {string[][]}
 */
export function commandParts(command) {
  const words = command.match(/'[^']*'|"[^"]*"|\S+/g) ?? [];
  /** @type {string[][]} */
  const parts = [[]];
  for (const w of words) {
    if (w.startsWith('--')) parts.push([w]);
    else parts[parts.length - 1].push(w);
  }
  return parts.filter((p) => p.length);
}

/**
 * The command as shown and copied: `<output_dir>` after `<bids_dir>`, and one flag per line.
 * @param {string} command - as `generate_command` writes it
 * @returns {string}
 */
export function formatCommand(command) {
  const [head, ...flags] = commandParts(command);
  if (!head) return '';
  const first = head.includes('<output_dir>') ? head : head.flatMap((w) => (w === '<bids_dir>' ? [w, '<output_dir>'] : [w]));
  return [first, ...flags].map((p) => p.join(' ')).join(' \\\n  ');
}

/**
 * {@link Providers} over recorded answers (TEMPORARY, see the module comment).
 * @param {RecordedExports} recorded
 * @param {PipelineConfig} defaults - the browser profile they were recorded against
 * @returns {Providers}
 */
export function recordedProviders(recorded, defaults) {
  const paths = [...new Set(recorded.entries.flatMap((e) => e.edits.map(([p]) => p)))];
  const lines = (indices) => indices.map((i) => recorded.lines[i]);
  const base = lines(recorded.base);
  const fileOf = (/** @type {RecordedEntry} */ e) => {
    const [start, deleted, ...added] = e.toml;
    const out = [...base];
    out.splice(start, deleted, ...lines(added));
    return out.join('\n');
  };
  /** @param {RecordedEntry} e @returns {PipelineGraph} */
  const graphOf = (e) => {
    const nodes = e.nodes.map((i) => recorded.nodes[i]);
    const edges = e.edges.map(([from, to, k]) => ({ from, to, items: recorded.lists[k] }));
    const keys = [...new Set(nodes.flatMap((n) => [...n.reads, ...n.writes]))];
    return { nodes, edges, items: keys.map((k) => recorded.items[k]).filter(Boolean), two_pass: e.two_pass };
  };

  /**
   * The recorded entry for a config: exactly, else the one with the most of its changes (and none
   * it lacks), and whether that is only an approximation.
   * @param {PipelineConfig} config
   * @param {Partial<ScanFacts> | null} [facts]
   */
  const lookup = (config, facts = null) => {
    const changes = paths.map((p) => /** @type {[string, unknown]} */ ([p, getPath(config, p) ?? null])).filter(([p, v]) => !same(v, getPath(defaults, p)));
    const wanted = key(changes);
    const fits = (/** @type {RecordedEntry} */ e) => Object.entries(e.scan ?? {}).every(([k, v]) => facts?.[k] === v)
      && (facts?.has_magnitude !== false || e.scan?.has_magnitude === false);
    // Settings no recorded config changes (an advanced value, say) make any answer approximate.
    const elsewhere = configChanges(config, defaults).some((c) => !paths.includes(c.path));
    const exact = recorded.entries.find((e) => fits(e) && key(e.edits) === wanted)
      ?? recorded.entries.find((e) => key(e.edits) === wanted);
    if (exact) return { entry: exact, changes, approximate: elsewhere };
    const subset = (/** @type {RecordedEntry} */ e) => e.edits.every(([p, v]) => changes.some(([q, w]) => q === p && same(v, w)));
    const near = recorded.entries.filter(subset).sort((a, b) => b.edits.length - a.edits.length)[0] ?? recorded.entries[0];
    return { entry: near, changes, approximate: true };
  };

  return {
    async graph(config, facts) {
      const { entry, approximate } = lookup(config, facts);
      return { graph: graphOf(entry), mermaid: lines(entry.mermaid).join('\n'), ...(approximate ? { approximate } : {}) };
    },
    async methods(config, facts) {
      const { entry, approximate } = lookup(config, facts);
      const sentences = entry.methods.map((i) => recorded.sentences[i]);
      const keys = [...new Set(sentences.flatMap((st) => st.citations))];
      return { methods: { sentences, references: keys.map((k) => ({ key: k, text: recorded.references[k] })) }, ...(approximate ? { approximate } : {}) };
    },
    async command(config) {
      const { entry, changes, approximate } = lookup(config);
      if (key(entry.edits) === key(changes)) return { command: entry.command, ...(approximate ? { approximate } : {}) };
      // The flags each changed choice adds to the browser profile's command, or takes away.
      const text = (/** @type {string[]} */ p) => p.join(' ');
      const [head, ...flags] = commandParts(recorded.entries[0].command);
      const before = flags.map(text);
      let out = [...before];
      for (const change of changes) {
        const single = recorded.entries.find((e) => !e.scan && key(e.edits) === key([change]));
        if (!single) continue;
        const own = commandParts(single.command).slice(1).map(text);
        out = [...out.filter((f) => own.includes(f) || !before.includes(f)), ...own.filter((f) => !out.includes(f))];
      }
      return { command: [text(head), ...out].join(' '), approximate: true };
    },
    async toml(config) {
      const { entry, approximate } = lookup(config);
      return { toml: fileOf(entry), ...(approximate ? { approximate } : {}) };
    },
    async importToml(text) {
      const norm = (/** @type {string} */ t) => t.replace(/\r\n/g, '\n').trim();
      const found = recorded.imports.find((i) => norm(i.text) === norm(text));
      if (!found) {
        throw new Error('This preview reads back only the settings files it wrote itself. Other QSMxT settings files can be imported once the workspace runs on the engine.');
      }
      if ('error' in found) throw new Error(found.error);
      return { config: found.changes.reduce((c, [p, v]) => setPath(c, p, v), defaults), warnings: found.warnings };
    },
  };
}
