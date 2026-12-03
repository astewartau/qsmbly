/**
 * Just enough NIfTI for drawing slices without WebGL (the QC grid): the header's grid, scaling and
 * orientation, and the voxels as numbers, reoriented to RAS by the nearest axes (no resampling).
 * NIfTI-1 and NIfTI-2, gzipped or not.
 */
import { gunzipSync } from "fflate";

export interface Volume {
  /** RAS-ordered size. */
  dims: [number, number, number];
  /** The voxels, scaled, in RAS order (x fastest). */
  data: Float32Array;
  /** Voxel size in mm, RAS-ordered. */
  pixdim: [number, number, number];
}

const READERS: Record<number, [number, (v: DataView, o: number, le: boolean) => number]> = {
  2: [1, (v, o) => v.getUint8(o)],
  4: [2, (v, o, le) => v.getInt16(o, le)],
  8: [4, (v, o, le) => v.getInt32(o, le)],
  16: [4, (v, o, le) => v.getFloat32(o, le)],
  64: [8, (v, o, le) => v.getFloat64(o, le)],
  256: [1, (v, o) => v.getInt8(o)],
  512: [2, (v, o, le) => v.getUint16(o, le)],
  768: [4, (v, o, le) => v.getUint32(o, le)],
};

/** The volume in `bytes` (its first 3D frame). */
export function readNifti(bytes: Uint8Array): Volume {
  const raw = bytes[0] === 0x1f && bytes[1] === 0x8b ? gunzipSync(bytes) : bytes;
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  let le = view.getInt32(0, true) === 348 || view.getInt32(0, true) === 540;
  const size = view.getInt32(0, le);
  if (size !== 348 && size !== 540) {
    le = !le;
    if (view.getInt32(0, le) !== 348 && view.getInt32(0, le) !== 540) throw new Error("not a NIfTI file");
  }
  const two = view.getInt32(0, le) === 540;
  const dim = (i: number) => (two ? Number(view.getBigInt64(16 + 8 * i, le)) : view.getInt16(40 + 2 * i, le));
  const n = [dim(1), dim(2), Math.max(1, dim(3))];
  const datatype = two ? view.getInt16(12, le) : view.getInt16(70, le);
  const pix = (i: number) => Math.abs(two ? view.getFloat64(104 + 8 * i, le) : view.getFloat32(76 + 4 * i, le)) || 1;
  const voxOffset = two ? Number(view.getBigInt64(168, le)) : view.getFloat32(108, le);
  let slope = two ? view.getFloat64(176, le) : view.getFloat32(112, le);
  const inter = two ? view.getFloat64(184, le) : view.getFloat32(116, le);
  if (!slope || !Number.isFinite(slope)) slope = 1;
  const sformCode = two ? view.getInt32(348, le) : view.getInt16(254, le);
  // The voxel axes' directions: the sform's columns (else the voxel axes as they are).
  const srow = (r: number, c: number) => (two ? view.getFloat64(400 + 32 * r + 8 * c, le) : view.getFloat32(280 + 16 * r + 4 * c, le));
  const perm = [0, 1, 2];
  const flip = [false, false, false];
  if (sformCode > 0) {
    const used = new Set<number>();
    for (let i = 0; i < 3; i++) {
      let best = -1;
      let bestValue = -1;
      for (let a = 0; a < 3; a++) {
        if (used.has(a)) continue;
        const v = Math.abs(srow(a, i));
        if (v > bestValue) [best, bestValue] = [a, v];
      }
      used.add(best);
      perm[i] = best;
      flip[i] = srow(best, i) < 0;
    }
  }
  const reader = READERS[datatype];
  if (!reader) throw new Error(`NIfTI datatype ${datatype} is not read here`);
  const [bytesPer, get] = reader;
  const dims: [number, number, number] = [0, 0, 0];
  const pixdim: [number, number, number] = [1, 1, 1];
  for (let i = 0; i < 3; i++) {
    dims[perm[i]] = n[i];
    pixdim[perm[i]] = pix(i + 1);
  }
  const data = new Float32Array(dims[0] * dims[1] * dims[2]);
  const strideRas = [1, dims[0], dims[0] * dims[1]];
  const start = Math.round(voxOffset) || (two ? 544 : 352);
  // Each native index's place along its RAS axis, once per axis.
  const offsets = [0, 1, 2].map((ax) => Int32Array.from({ length: n[ax] }, (_, c) => (flip[ax] ? n[ax] - 1 - c : c) * strideRas[perm[ax]]));
  const [ox, oy, oz] = offsets;
  const whole = start + bytesPer * n[0] * n[1] * n[2] <= raw.byteLength;
  let o = start;
  for (let k = 0; k < n[2]; k++) {
    for (let j = 0; j < n[1]; j++) {
      const base = oy[j] + oz[k];
      for (let i = 0; i < n[0]; i++, o += bytesPer) {
        data[base + ox[i]] = whole || o + bytesPer <= raw.byteLength ? get(view, o, le) * slope + inter : 0;
      }
    }
  }
  return { dims, data, pixdim };
}

export type Plane = "axial" | "coronal" | "sagittal";

/**
 * One slice of `v` at `fraction` (0–1) through it, as rows top to bottom: superior or anterior
 * up, the subject's right on the right.
 */
export function slice(v: Volume, plane: Plane, fraction: number): { width: number; height: number; values: Float32Array; aspect: number } {
  const [nx, ny, nz] = v.dims;
  const at = (n: number) => Math.min(n - 1, Math.max(0, Math.round(fraction * (n - 1))));
  const value = (x: number, y: number, z: number) => v.data[x + nx * (y + ny * z)];
  if (plane === "axial") {
    const z = at(nz);
    const values = new Float32Array(nx * ny);
    for (let r = 0; r < ny; r++) for (let c = 0; c < nx; c++) values[r * nx + c] = value(c, ny - 1 - r, z);
    return { width: nx, height: ny, values, aspect: v.pixdim[1] / v.pixdim[0] };
  }
  if (plane === "coronal") {
    const y = at(ny);
    const values = new Float32Array(nx * nz);
    for (let r = 0; r < nz; r++) for (let c = 0; c < nx; c++) values[r * nx + c] = value(c, y, nz - 1 - r);
    return { width: nx, height: nz, values, aspect: v.pixdim[2] / v.pixdim[0] };
  }
  const x = at(nx);
  const values = new Float32Array(ny * nz);
  for (let r = 0; r < nz; r++) for (let c = 0; c < ny; c++) values[r * ny + c] = value(x, c, nz - 1 - r);
  return { width: ny, height: nz, values, aspect: v.pixdim[2] / v.pixdim[1] };
}
