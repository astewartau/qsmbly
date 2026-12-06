/**
 * Jest Configuration for QSM-WASM
 */
export default {
  testEnvironment: 'node',
  roots: ['<rootDir>/js'],
  testMatch: ['**/*.test.js'],
  moduleFileExtensions: ['js'],
  transform: {},
  collectCoverageFrom: [
    'js/**/*.js',
    '!js/**/index.js'
  ],
  coverageDirectory: 'coverage',
  verbose: true
};
