/**
 * Static Build Script for Cloudflare Pages Deployment (`npm run build`)
 *
 * Produces two self-contained, love-bomb-proof static sites:
 *   - dist/codes/       -> deploy to 4words.app (uses repo-root functions/api/search.js)
 *   - dist/foundation/  -> deploy to 4words.foundation
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const DIST_CODES = path.join(ROOT, 'dist/codes');
const DIST_FOUNDATION = path.join(ROOT, 'dist/foundation');

function shortHash(filePaths) {
  const h = crypto.createHash('sha256');
  for (const p of filePaths) {
    h.update(fs.readFileSync(p));
  }
  return h.digest('hex').slice(0, 10);
}

function copyDir(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    const s = path.join(src, entry.name);
    const d = path.join(dst, entry.name);
    if (entry.isDirectory()) copyDir(s, d);
    else fs.copyFileSync(s, d);
  }
}

function cleanDir(dir) {
  fs.rmSync(dir, { recursive: true, force: true });
  fs.mkdirSync(dir, { recursive: true });
}

// 1. Build dist/codes (4words.app)
cleanDir(DIST_CODES);
copyDir(path.join(ROOT, 'public'), DIST_CODES);
copyDir(path.join(ROOT, 'src/core'), path.join(DIST_CODES, 'core'));

const dataDst = path.join(DIST_CODES, 'data');
fs.mkdirSync(dataDst, { recursive: true });
const dataFiles = [
  'prep.txt',
  'adj.txt',
  'verb.txt',
  'verb_intr.txt',
  'noun.txt',
  'phonemes.tsv',
  'tier_mask.bin',
  'neural_tables.bin',
];
for (const fname of dataFiles) {
  fs.copyFileSync(path.join(ROOT, 'data/generated', fname), path.join(dataDst, fname));
}

// Automatically content-hash bust CSS, JS, /core/* modules, and offline wordlists on every deploy so
// mobile/desktop browsers never hold onto stale app.js, core modules, or wordlist caches!
const coreDirDst = path.join(DIST_CODES, 'core');
const coreFiles = fs.readdirSync(coreDirDst).filter((f) => f.endsWith('.js')).sort();
const coreHash = shortHash(coreFiles.map((f) => path.join(coreDirDst, f)));
for (const fname of coreFiles) {
  const fp = path.join(coreDirDst, fname);
  const src = fs
    .readFileSync(fp, 'utf8')
    .replace(/(from\s+['"]\.\/[^'"]+\.js)(['"])/g, `$1?v=${coreHash}$2`);
  fs.writeFileSync(fp, src, 'utf8');
}

const dataHash = shortHash(dataFiles.map((f) => path.join(dataDst, f)));
const appJsPath = path.join(DIST_CODES, 'app.js');
const appJsContent = fs
  .readFileSync(appJsPath, 'utf8')
  .replace(/const DATA_VERSION = '[^']+';/, `const DATA_VERSION = '${dataHash}';`)
  .replace(/(from\s+['"]\/core\/[^'"]+\.js)(['"])/g, `$1?v=${coreHash}$2`);
fs.writeFileSync(appJsPath, appJsContent, 'utf8');

const cssHash = shortHash([path.join(DIST_CODES, 'style.css')]);
const jsHash = shortHash([appJsPath]);
const indexHtmlPath = path.join(DIST_CODES, 'index.html');
const indexHtmlContent = fs
  .readFileSync(indexHtmlPath, 'utf8')
  .replace('href="/style.css"', `href="/style.css?v=${cssHash}"`)
  .replace('src="/app.js"', `src="/app.js?v=${jsHash}"`);
fs.writeFileSync(indexHtmlPath, indexHtmlContent, 'utf8');

const codesHeaders = `/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin

/app.js
  Cache-Control: public, max-age=0, must-revalidate

/style.css
  Cache-Control: public, max-age=0, must-revalidate

/core/*
  Cache-Control: public, max-age=0, must-revalidate

/data/*
  Cache-Control: public, max-age=86400, stale-while-revalidate=604800
`;
fs.writeFileSync(path.join(DIST_CODES, '_headers'), codesHeaders, 'utf8');

// 2. Build dist/foundation (4words.foundation)
cleanDir(DIST_FOUNDATION);
copyDir(path.join(ROOT, 'foundation'), DIST_FOUNDATION);
const fCssHash = shortHash([path.join(DIST_FOUNDATION, 'style.css')]);
const fVideoPath = path.join(DIST_FOUNDATION, '4words-demo.mp4');
const fVideoHash = fs.existsSync(fVideoPath) ? shortHash([fVideoPath]) : '';
const fIndexPath = path.join(DIST_FOUNDATION, 'index.html');
let fIndexContent = fs
  .readFileSync(fIndexPath, 'utf8')
  .replace('href="/style.css"', `href="/style.css?v=${fCssHash}"`);
if (fVideoHash) {
  fIndexContent = fIndexContent.replace(/\/4words-demo\.mp4/g, `/4words-demo.mp4?v=${fVideoHash}`);
}
fs.writeFileSync(fIndexPath, fIndexContent, 'utf8');

const foundationHeaders = `/*
  X-Content-Type-Options: nosniff
  X-Frame-Options: DENY
  Referrer-Policy: strict-origin-when-cross-origin
  Cache-Control: public, max-age=3600, stale-while-revalidate=86400

/style.css
  Cache-Control: public, max-age=0, must-revalidate

/4words-demo.mp4
  Cache-Control: public, max-age=86400, stale-while-revalidate=604800
`;
fs.writeFileSync(path.join(DIST_FOUNDATION, '_headers'), foundationHeaders, 'utf8');

// Report bundle size
let totalBytes = 0;
for (const fname of dataFiles) {
  totalBytes += fs.statSync(path.join(dataDst, fname)).size;
}
console.log(`Built dist/codes/      (offline data payload: ${(totalBytes / 1024 / 1024).toFixed(2)} MB raw)`);
console.log(`Built dist/foundation/ (static foundation site)`);
