#!/usr/bin/env node
/**
 * Pre-commit & repository guard to block committing files under private or
 * temporary media directories (e.g., aistudio, uploads, screenshots).
 *
 * Usage:
 *   node scripts/check-private-paths.mjs         # checks staged files (falls back to working tree if not in git)
 *   node scripts/check-private-paths.mjs --all   # checks all files in the working tree
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';

const FORBIDDEN_DIRS = new Set([
  'aistudio',
  'uploads',
  'screenshots',
  'private_photos',
  'private-photos',
  'personal_photos',
  'personal-photos',
  'test_uploads',
  'test-uploads',
  'user_uploads',
  'user-uploads',
  '.facenest-test-data',
]);

const SKIP_DIRS = new Set(['.git', 'node_modules', 'dist', 'build', 'dev-dist', 'coverage']);

export function isForbiddenPath(filePath) {
  const normalized = filePath.replace(/\\/g, '/').replace(/^\.\//, '');
  const parts = normalized.split('/').filter(Boolean);
  // Check directory segments only (everything except the final filename)
  for (let i = 0; i < parts.length - 1; i += 1) {
    if (FORBIDDEN_DIRS.has(parts[i].toLowerCase())) {
      return parts[i];
    }
  }
  return null;
}

function listStagedFiles() {
  try {
    const out = execFileSync(
      'git',
      ['diff', '--cached', '--name-only', '--diff-filter=ACMR'],
      { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }
    );
    return out
      .split('\n')
      .map((line) => line.trim())
      .filter(Boolean);
  } catch {
    return null;
  }
}

function walkWorkingTree(dir, baseDir, out) {
  const entries = fs.readdirSync(dir, { withFileTypes: true });
  for (const entry of entries) {
    const full = path.join(dir, entry.name);
    const rel = path.relative(baseDir, full).replace(/\\/g, '/');
    if (entry.isDirectory()) {
      if (FORBIDDEN_DIRS.has(entry.name.toLowerCase())) {
        // Record a representative entry so blocked directories are flagged even if empty
        out.push(`${rel}/`);
        continue;
      }
      if (SKIP_DIRS.has(entry.name)) continue;
      walkWorkingTree(full, baseDir, out);
    } else {
      out.push(rel);
    }
  }
}

function checkDirOrFile(filePath) {
  const normalized = filePath.replace(/\\/g, '/').replace(/^\.\//, '');
  if (normalized.endsWith('/')) {
    const parts = normalized.split('/').filter(Boolean);
    for (const part of parts) {
      if (FORBIDDEN_DIRS.has(part.toLowerCase())) return part;
    }
    return null;
  }
  return isForbiddenPath(normalized);
}

const forceAll = process.argv.includes('--all');
let paths = forceAll ? null : listStagedFiles();
let mode = 'staged files';

if (paths === null) {
  mode = 'working tree';
  paths = [];
  walkWorkingTree(process.cwd(), process.cwd(), paths);
}

const violations = [];
for (const p of paths) {
  const matchedDir = checkDirOrFile(p);
  if (matchedDir) {
    violations.push({ path: p, matchedDir });
  }
}

if (violations.length > 0) {
  console.error(`\nBlocked ${violations.length} path(s) in restricted folder(s) (${mode}):`);
  for (const v of violations) {
    console.error(`  - ${v.path}  (matched "${v.matchedDir}/")`);
  }
  console.error(
    '\nRemove or unstage personal photos/screenshots/uploads before committing.\n' +
      'Intentional test fixtures belong in src/assets/images/.\n'
  );
  process.exit(1);
}

console.log(`OK: no files found in restricted folders (${mode}, checked ${paths.length} path(s)).`);
