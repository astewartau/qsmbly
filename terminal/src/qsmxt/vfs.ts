/**
 * The file system QSMxT runs on: an in-memory tree on the page's main thread. The WASI host
 * (process.ts) serves the wasm threads' file calls from it, and the page's explorer, viewers,
 * uploads and downloads use it directly, so both always see the same files.
 */

export interface FileNode {
  kind: "file";
  ino: number;
  /** Bytes `0..size` are the file; the rest is room to grow. */
  data: Uint8Array;
  size: number;
  mtime: number;
}

export interface DirNode {
  kind: "dir";
  ino: number;
  children: Map<string, VNode>;
  mtime: number;
}

export type VNode = FileNode | DirNode;

export class VfsError extends Error {
  constructor(readonly code: "ENOENT" | "EEXIST" | "ENOTDIR" | "EISDIR" | "ENOTEMPTY" | "EINVAL", message: string) {
    super(message);
  }
}

let nextIno = 1;

export function newFile(bytes: Uint8Array = new Uint8Array(0)): FileNode {
  return { kind: "file", ino: nextIno++, data: bytes, size: bytes.length, mtime: Date.now() };
}

export function newDir(): DirNode {
  return { kind: "dir", ino: nextIno++, children: new Map(), mtime: Date.now() };
}

/** `path`'s components, with `.` dropped and `..` applied. */
export function splitPath(path: string): string[] {
  const parts: string[] = [];
  for (const part of path.split("/")) {
    if (!part || part === ".") continue;
    if (part === "..") parts.pop();
    else parts.push(part);
  }
  return parts;
}

/** `path` made absolute against `cwd`, normalised. */
export function resolvePath(cwd: string, path: string): string {
  return `/${splitPath(path.startsWith("/") ? path : `${cwd}/${path}`).join("/")}`;
}

/** Makes room for `size` bytes in `file`, keeping its contents. */
export function reserve(file: FileNode, size: number): void {
  if (size <= file.data.length) return;
  const grown = new Uint8Array(Math.max(size, Math.min(file.data.length * 2, file.data.length + 256 * 1024 * 1024), 4096));
  grown.set(file.data.subarray(0, file.size));
  file.data = grown;
}

export class Vfs {
  readonly root: DirNode = newDir();
  private listeners = new Set<(path: string) => void>();

  /** Called (with the changed path) after anything changes. */
  onChange(listener: (path: string) => void): () => void {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  }

  changed(path: string): void {
    for (const listener of this.listeners) listener(path);
  }

  lookup(path: string, from: DirNode = this.root): VNode | undefined {
    let node: VNode = from;
    for (const part of splitPath(path)) {
      if (node.kind !== "dir") return undefined;
      const child = node.children.get(part);
      if (!child) return undefined;
      node = child;
    }
    return node;
  }

  /** The directory that holds `path` and the last component's name. */
  parentOf(path: string, from: DirNode = this.root): [DirNode, string] {
    const parts = splitPath(path);
    const name = parts.pop();
    if (name === undefined) throw new VfsError("EINVAL", `${path}: no name`);
    const parent = this.lookup(parts.join("/"), from);
    if (!parent) throw new VfsError("ENOENT", `${path}: no such directory`);
    if (parent.kind !== "dir") throw new VfsError("ENOTDIR", `${path}: not a directory`);
    return [parent, name];
  }

  exists(path: string): boolean {
    return this.lookup(path) !== undefined;
  }

  stat(path: string): VNode {
    const node = this.lookup(path);
    if (!node) throw new VfsError("ENOENT", `${path}: no such file or directory`);
    return node;
  }

  mkdirp(path: string): DirNode {
    let node: DirNode = this.root;
    for (const part of splitPath(path)) {
      let child = node.children.get(part);
      if (!child) {
        child = newDir();
        node.children.set(part, child);
        node.mtime = Date.now();
      }
      if (child.kind !== "dir") throw new VfsError("ENOTDIR", `${path}: not a directory`);
      node = child;
    }
    this.changed(path);
    return node;
  }

  /** Creates or replaces a file, and the folders it is in. Keeps `bytes` without copying. */
  writeFile(path: string, bytes: Uint8Array): void {
    const parts = splitPath(path);
    const name = parts.pop()!;
    const dir = this.mkdirp(parts.join("/"));
    const existing = dir.children.get(name);
    if (existing?.kind === "dir") throw new VfsError("EISDIR", `${path}: is a directory`);
    if (existing) {
      existing.data = bytes;
      existing.size = bytes.length;
      existing.mtime = Date.now();
    } else {
      dir.children.set(name, newFile(bytes));
      dir.mtime = Date.now();
    }
    this.changed(path);
  }

  /** A file's bytes (a view: copy it before keeping it past the next write). */
  readFile(path: string): Uint8Array {
    const node = this.stat(path);
    if (node.kind !== "file") throw new VfsError("EISDIR", `${path}: is a directory`);
    return node.data.subarray(0, node.size);
  }

  list(path: string): [string, VNode][] {
    const node = this.stat(path);
    if (node.kind !== "dir") throw new VfsError("ENOTDIR", `${path}: not a directory`);
    return [...node.children];
  }

  remove(path: string): void {
    const [parent, name] = this.parentOf(path);
    if (!parent.children.delete(name)) throw new VfsError("ENOENT", `${path}: no such file or directory`);
    parent.mtime = Date.now();
    this.changed(path);
  }

  rename(from: string, to: string): void {
    // Into itself (`mv a a/b`) the folder would be cut off from the tree and lost.
    const [a, b] = [resolvePath("/", from), resolvePath("/", to)];
    if (b === a || b.startsWith(`${a}/`)) throw new VfsError("EINVAL", `${to}: cannot move ${from} into itself`);
    const [source, name] = this.parentOf(from);
    const node = source.children.get(name);
    if (!node) throw new VfsError("ENOENT", `${from}: no such file or directory`);
    const [target, newName] = this.parentOf(to);
    const existing = target.children.get(newName);
    if (existing?.kind === "dir" && existing.children.size) throw new VfsError("ENOTEMPTY", `${to}: directory not empty`);
    source.children.delete(name);
    target.children.set(newName, node);
    source.mtime = target.mtime = Date.now();
    this.changed(to);
  }

  /** Every file under `path` (absolute paths), depth first. */
  *walk(path = "/"): Generator<[string, FileNode]> {
    const node = this.lookup(path);
    if (!node) return;
    if (node.kind === "file") {
      yield [path, node];
      return;
    }
    for (const [name, child] of node.children) yield* this.walk(`${path === "/" ? "" : path}/${name}`);
  }
}
