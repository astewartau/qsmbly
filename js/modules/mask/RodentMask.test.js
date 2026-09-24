/**
 * Tests for RodentMask module
 */

import { MOUSE_BET_DEFAULTS, fieldOfViewMm, looksLikeRodentFov, scaleVoxelSize } from './RodentMask.js';

describe('RodentMask', () => {
  describe('fieldOfViewMm', () => {
    it('multiplies dims by voxel size per axis', () => {
      expect(fieldOfViewMm([100, 200, 50], [0.1, 0.1, 0.2])).toEqual([
        expect.closeTo(10), expect.closeTo(20), expect.closeTo(10),
      ]);
    });

    it('returns null without geometry', () => {
      expect(fieldOfViewMm(null, [1, 1, 1])).toBeNull();
      expect(fieldOfViewMm([1, 1, 1], null)).toBeNull();
    });
  });

  describe('looksLikeRodentFov', () => {
    it('flags a mouse head scan', () => {
      expect(looksLikeRodentFov([256, 192, 64], [0.1, 0.1, 0.3])).toBe(true);
    });

    it('does not flag a human head scan', () => {
      expect(looksLikeRodentFov([256, 256, 160], [1, 1, 1])).toBe(false);
      expect(looksLikeRodentFov([164, 205, 80], [1.2, 1.2, 1.6])).toBe(false);
    });

    it('does not flag missing or invalid geometry', () => {
      expect(looksLikeRodentFov(null, null)).toBe(false);
      expect(looksLikeRodentFov([NaN, 10, 10], [1, 1, 1])).toBe(false);
    });
  });

  describe('scaleVoxelSize', () => {
    it('scales each axis', () => {
      expect(scaleVoxelSize([0.1, 0.1, 0.3], 10)).toEqual([
        expect.closeTo(1), expect.closeTo(1), expect.closeTo(3),
      ]);
    });

    it('leaves voxel sizes unchanged for a missing or invalid scale', () => {
      expect(scaleVoxelSize([0.1, 0.2, 0.3], undefined)).toEqual([0.1, 0.2, 0.3]);
      expect(scaleVoxelSize([0.1, 0.2, 0.3], 0)).toEqual([0.1, 0.2, 0.3]);
      expect(scaleVoxelSize([0.1, 0.2, 0.3], -5)).toEqual([0.1, 0.2, 0.3]);
    });

    it('brings a mouse brain into BET\'s human-scale range with the default factor', () => {
      // ~10 mm mouse brain at 0.1 mm -> 100 voxels -> ~100 mm once scaled
      const [vs] = scaleVoxelSize([0.1, 0.1, 0.1], MOUSE_BET_DEFAULTS.voxelScale);
      expect(100 * vs).toBeCloseTo(100);
    });
  });
});
