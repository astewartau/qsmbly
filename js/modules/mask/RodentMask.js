/**
 * Rodent brain-masking helpers for the UI: whether a scan looks like rodent data, and the
 * voxel scaling Mouse BET hands to qsm-core.
 *
 * Nothing here touches the command preview or the methods text. Both mouse paths are ordinary
 * qsmxt mask ops — `bet:<fi>:scale=<s>` and `rs2-net` — so qsmxt-config generates their
 * description and citations like any other op.
 *
 * BET's surface model is tuned for the human brain in millimetres: it searches 7 mm / 3 mm
 * along each vertex normal for the local min/max intensity and bounds the surface curvature
 * between 3.33 mm and 10 mm radii (see qsm-core's bet/evolution.rs, after FSL-BET2). A mouse
 * brain is ~10 x 15 x 8 mm, so those distances span the whole head: the search runs straight
 * through the skull and the curvature limits over-smooth the surface.
 *
 * The standard preclinical workaround (e.g. `fslchpixdim` x10 before `bet`) is to inflate the
 * voxel sizes so the brain reaches roughly human dimensions. The mask BET returns is on the same
 * voxel grid either way, so nothing needs scaling back.
 */

export const MOUSE_BET_DEFAULTS = {
  fractionalIntensity: 0.5,
  iterations: 1000,
  subdivisions: 4,
  erosions: 1,
  voxelScale: 10,
};

// Largest field of view (mm) still treated as a rodent scan. Mouse head coils image ~20-30 mm,
// rat ~40 mm; a human brain alone is >140 mm across.
const RODENT_MAX_FOV_MM = 60;

/** Physical extent of the volume along each axis, in mm. */
export function fieldOfViewMm(dims, voxelSize) {
  if (!dims || !voxelSize) return null;
  return dims.slice(0, 3).map((n, i) => n * (voxelSize[i] || 1));
}

/**
 * True when the field of view is too small to hold a human brain, i.e. BET's human-scale
 * defaults will fail and the voxel-scaled mouse variant should be used instead.
 */
export function looksLikeRodentFov(dims, voxelSize) {
  const fov = fieldOfViewMm(dims, voxelSize);
  if (!fov || fov.some(v => !Number.isFinite(v) || v <= 0)) return false;
  return Math.max(...fov) < RODENT_MAX_FOV_MM;
}

/** Voxel sizes to hand BET: the real ones multiplied by `scale` (>0, default 1 = unchanged). */
export function scaleVoxelSize(voxelSize, scale) {
  const s = Number.isFinite(scale) && scale > 0 ? scale : 1;
  return voxelSize.map(v => v * s);
}
