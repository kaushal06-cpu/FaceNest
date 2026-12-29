/**
 * Single source of truth for the displayed and saved FaceNest app version.
 * Uses VITE_APP_VERSION when injected at build time (e.g. CI commit/tag),
 * falling back to the current release identifier.
 */
const envVersion =
  typeof import.meta !== 'undefined' &&
  (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_APP_VERSION;

export const APP_VERSION: string =
  envVersion && envVersion.trim().length > 0 ? envVersion.trim() : '1.0.0-rc1';
