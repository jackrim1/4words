/**
 * Local Map Server for 4words Geo-Addressing Prototype (Testnet v0.1-alpha)
 * Zero external npm dependencies — uses Node 22 built-ins + src/core/* ES modules.
 */

import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { FourWordsCodec } from './src/core/codec.js';
import {
  DELTA_LAT_DEG,
  N_LAT,
  latLonToRowCol,
  nLon,
} from './src/core/grid.js';
import { TierMask } from './src/core/mask.js';
import { NeuralStorybookPacker } from './src/core/packer.js';
import { parsePhrase } from './src/core/parser.js';
import { failsafeGeocode } from './src/search_failsafe.js';
import { failsafeRoute, normalizeMode } from './src/route_failsafe.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.join(__dirname, 'data/generated');
const CORE_DIR = path.join(__dirname, 'src/core');
const ICON_CACHE_DIR = path.join(__dirname, 'data/cache/icons');
const PUBLIC_DIR = path.join(__dirname, 'public');

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.tsv': 'text/tab-separated-values; charset=utf-8',
  '.bin': 'application/octet-stream',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.webmanifest': 'application/manifest+json; charset=utf-8',
};

export function loadCodec() {
  const readList = (name) => fs.readFileSync(path.join(GEN_DIR, name), 'utf8').trim().split('\n');
  const preps = readList('prep.txt');
  const adjs = readList('adj.txt');
  const verbs = readList('verb.txt');
  const verbsIntr = readList('verb_intr.txt');
  const nouns = readList('noun.txt');
  const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));
  const packer = new NeuralStorybookPacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));
  const phonemesPath = path.join(GEN_DIR, 'phonemes.tsv');
  const phonemes = fs.existsSync(phonemesPath) ? fs.readFileSync(phonemesPath, 'utf8') : null;
  return new FourWordsCodec({ preps, adjs, verbs, verbsIntr, nouns, mask, packer, phonemes });
}

function serializeAddress(addr) {
  if (!addr) return null;
  return {
    phrase: addr.phrase,
    words: addr.words,
    template: addr.template ?? null,
    templateName: addr.templateName ?? null,
    indices: addr.indices,
    tier: addr.tier,
    tierName: addr.tierName,
    box: addr.box,
    gridId: addr.gridId !== null ? addr.gridId.toString() : null,
    phraseId: addr.phraseId !== null ? addr.phraseId.toString() : null,
    overridden: Boolean(addr.overridden),
    repairType: addr.repairType ?? null,
    distanceM: addr.distanceM ?? null,
    bbox: addr.bbox,
  };
}

function tryParseLatLon(q) {
  const m = q.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const lat = Number(m[1]);
  const lon = Number(m[2]);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return null;
  return { lat, lon };
}

function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function articleFor(word) {
  return /^[aeiou]/i.test(word) ? 'an' : 'a';
}

export function buildScenePrompt(words, template = 1) {
  const [w0, w1, w2, w3] = words;
  let scene;
  if (template === 2) {
    scene = `${articleFor(w0)} ${w0} ${w1} ${w2} ${articleFor(w3)} ${w3}`;
  } else if (template === 3) {
    scene = `${articleFor(w0)} ${w0} ${w1} ${w2} that ${w3}`;
  } else if (template === 4) {
    scene = `${articleFor(w0)} ${w0} ${w1} ${w2} ${articleFor(w3)} ${w3}`;
  } else if (template === 5) {
    scene = `${articleFor(w0)} ${w0} ${w1} ${articleFor(w2)} ${w2} ${w3}`;
  } else {
    scene = `${articleFor(w0)} ${w0} ${w1} ${articleFor(w2)} ${w2} ${w3}`;
  }
  return (
    `minimalist flat editorial spot icon illustration of ${scene}, ` +
    `muted earthy pastel colors, soft warm cream background, clean simple shapes, ` +
    `charming storybook badge style, centered composition, no text, no letters, no watermark`
  );
}

function deterministicSeed(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h & 0x7fffffff;
}

const inFlightIcons = new Map();

async function generateViaFluxSpace(prompt, seed) {
  const callResp = await fetch('https://black-forest-labs-flux-1-schnell.hf.space/gradio_api/call/infer', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data: [prompt, seed, false, 512, 512, 4] }),
    signal: AbortSignal.timeout(15000),
  });
  if (!callResp.ok) {
    throw new Error(`FLUX Space submit HTTP ${callResp.status}`);
  }
  const { event_id: eventId } = await callResp.json();
  if (!eventId) throw new Error('FLUX Space returned no event_id');

  const sseResp = await fetch(
    `https://black-forest-labs-flux-1-schnell.hf.space/gradio_api/call/infer/${encodeURIComponent(eventId)}`,
    { signal: AbortSignal.timeout(30000) }
  );
  if (!sseResp.ok) {
    throw new Error(`FLUX Space stream HTTP ${sseResp.status}`);
  }
  const sseText = await sseResp.text();
  if (sseText.includes('event: error')) {
    throw new Error('FLUX Space quota or inference error');
  }
  const dataMatch = sseText.match(/event:\s*complete[\s\S]*?data:\s*(\[[\s\S]*?\])\s*(?:\n|$)/);
  if (!dataMatch) {
    throw new Error('FLUX Space did not return a complete image payload');
  }
  const payload = JSON.parse(dataMatch[1]);
  const fileUrl = payload?.[0]?.url;
  if (!fileUrl) throw new Error('FLUX Space payload missing image URL');

  const imgResp = await fetch(fileUrl, { signal: AbortSignal.timeout(15000) });
  if (!imgResp.ok) throw new Error(`FLUX image download HTTP ${imgResp.status}`);
  const bytes = Buffer.from(await imgResp.arrayBuffer());
  const contentType = imgResp.headers.get('content-type') || 'image/webp';
  return { bytes, contentType, provider: 'FLUX.1-schnell' };
}

async function generateViaAiHorde(prompt, seed) {
  const submitResp = await fetch('https://aihorde.net/api/v2/generate/async', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      apikey: '0000000000',
      'Client-Agent': 'FourWordsGeoPrototype:0.1:local',
    },
    body: JSON.stringify({
      prompt,
      models: ['Quiet Goodnight XL', 'DreamShaper XL', 'ZavyChromaXL'],
      params: {
        width: 512,
        height: 512,
        steps: 20,
        sampler_name: 'k_euler_a',
        cfg_scale: 7,
        seed: String(seed),
      },
    }),
    signal: AbortSignal.timeout(12000),
  });
  if (!submitResp.ok) throw new Error(`AI Horde submit HTTP ${submitResp.status}`);
  const { id } = await submitResp.json();
  if (!id) throw new Error('AI Horde returned no job id');

  for (let attempt = 0; attempt < 22; attempt++) {
    await new Promise((r) => setTimeout(r, 1500));
    const stResp = await fetch(`https://aihorde.net/api/v2/generate/status/${encodeURIComponent(id)}`, {
      signal: AbortSignal.timeout(10000),
    });
    if (!stResp.ok) continue;
    const st = await stResp.json();
    if (st.faulted) throw new Error('AI Horde job faulted');
    if (st.done && st.generations?.[0]?.img) {
      const imgField = st.generations[0].img;
      if (imgField.startsWith('http')) {
        const dl = await fetch(imgField, { signal: AbortSignal.timeout(15000) });
        if (!dl.ok) throw new Error(`AI Horde image download HTTP ${dl.status}`);
        return {
          bytes: Buffer.from(await dl.arrayBuffer()),
          contentType: dl.headers.get('content-type') || 'image/webp',
          provider: 'AI Horde',
        };
      }
      return {
        bytes: Buffer.from(imgField, 'base64'),
        contentType: 'image/webp',
        provider: 'AI Horde',
      };
    }
  }
  throw new Error('AI Horde timed out');
}

async function generateIllustrationDefault(words, variant = 0) {
  const slug = words.join('-') + (variant ? `-v${variant}` : '');
  fs.mkdirSync(ICON_CACHE_DIR, { recursive: true });
  const cachePath = path.join(ICON_CACHE_DIR, `${slug}.webp`);
  if (fs.existsSync(cachePath)) {
    return {
      bytes: fs.readFileSync(cachePath),
      contentType: 'image/webp',
      provider: 'cache',
    };
  }

  if (inFlightIcons.has(slug)) {
    return inFlightIcons.get(slug);
  }

  const prompt = buildScenePrompt(words);
  const seed = deterministicSeed(`${slug}:fourwords-icon`);

  const job = (async () => {
    let result;
    try {
      result = await generateViaFluxSpace(prompt, seed);
    } catch (fluxErr) {
      try {
        result = await generateViaAiHorde(prompt, seed);
      } catch (hordeErr) {
        throw new Error(`Free generators busy (${fluxErr.message}; ${hordeErr.message})`);
      }
    }
    try {
      fs.writeFileSync(cachePath, result.bytes);
    } catch {
      // Ignore cache write errors
    }
    return result;
  })();

  inFlightIcons.set(slug, job);
  try {
    return await job;
  } finally {
    inFlightIcons.delete(slug);
  }
}

// In-memory geocode & route caches mirroring Cloudflare Edge Cache behavior locally
const geocodeCache = new Map();
const routeCache = new Map();

function parseCoordParam(raw, min, max) {
  if (raw === null || raw === '') return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) return null;
  return n;
}

async function searchPlacesLocal(query, opts = {}) {
  const key = `${query.toLowerCase().trim()}|${opts.lat ?? ''}|${opts.lon ?? ''}`;
  if (geocodeCache.has(key)) return { ...geocodeCache.get(key), cacheHit: true };
  const res = await failsafeGeocode(query, opts);
  if (!res.degraded) {
    if (geocodeCache.size > 500) geocodeCache.clear();
    geocodeCache.set(key, res);
  }
  return { ...res, cacheHit: false };
}

async function routeLocal(from, to, mode = 'driving') {
  const norm = normalizeMode(mode);
  const key = `${from.lat.toFixed(4)},${from.lon.toFixed(4)}|${to.lat.toFixed(4)},${to.lon.toFixed(4)}|${norm}`;
  if (routeCache.has(key)) return { ...routeCache.get(key), cacheHit: true };
  const res = await failsafeRoute(from, to, norm);
  if (!res.degraded) {
    if (routeCache.size > 300) routeCache.clear();
    routeCache.set(key, res);
  }
  return { ...res, cacheHit: false };
}

export function createAppServer(
  codec,
  {
    fetchPlaces = searchPlacesLocal,
    fetchRoute = routeLocal,
    generateIllustration = generateIllustrationDefault,
  } = {}
) {
  return http.createServer(async (req, res) => {
    try {
      const reqUrl = new URL(req.url || '/', 'http://localhost');
      const pathname = reqUrl.pathname;

      // --- API routes ---
      if (pathname === '/api/health') {
        return sendJson(res, 200, {
          ok: true,
          version: '0.3.0-alpha',
          wordlists: {
            preps: codec.preps.length,
            adjs: codec.adjs.length,
            verbs: codec.verbs.length,
            verbsIntr: codec.verbsIntr.length,
            nouns: codec.nouns.length,
          },
          tierTotals: {
            1: codec.mask.tierTotals[1].toString(),
            2: codec.mask.tierTotals[2].toString(),
            3: codec.mask.tierTotals[3].toString(),
            4: codec.mask.tierTotals[4].toString(),
          },
        });
      }

      if (pathname === '/api/encode') {
        const lat = Number(reqUrl.searchParams.get('lat'));
        const lon = Number(reqUrl.searchParams.get('lon'));
        if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
          return sendJson(res, 400, { error: 'Invalid lat/lon parameters' });
        }
        const addr = codec.encode(lat, lon);
        return sendJson(res, 200, serializeAddress(addr));
      }

      if (pathname === '/api/decode') {
        const phrase = reqUrl.searchParams.get('phrase') || '';
        const focusLat = reqUrl.searchParams.get('lat');
        const focusLon = reqUrl.searchParams.get('lon');
        const focus =
          focusLat !== null && focusLon !== null && Number.isFinite(Number(focusLat)) && Number.isFinite(Number(focusLon))
            ? { lat: Number(focusLat), lon: Number(focusLon) }
            : null;
        const parsed = parsePhrase(codec, phrase, focus);
        return sendJson(res, 200, {
          status: parsed.status,
          tokens: parsed.tokens,
          primary: serializeAddress(parsed.primary),
          suggestions: parsed.suggestions.map(serializeAddress),
        });
      }

      if (pathname === '/api/random') {
        const tier = Number(reqUrl.searchParams.get('tier') || '1');
        if (tier !== 1 && tier !== 2 && tier !== 3 && tier !== 4) {
          return sendJson(res, 400, {
            error: 'tier must be 1 (Prime Populated), 2 (Global Urban), 3 (Rural Habited), or 4 (Wilderness/Ocean)',
          });
        }
        return sendJson(res, 200, serializeAddress(codec.randomInTier(tier)));
      }

      // [EXPERIMENTAL TEST FEATURE] Opt-in AI scene icon generator (not called automatically by UI)
      if (pathname === '/api/illustrate') {
        const raw = (reqUrl.searchParams.get('phrase') || '').trim();
        const variant = Math.max(0, Math.min(99, Number(reqUrl.searchParams.get('v') || '0') || 0));
        const words = raw
          .toLowerCase()
          .split(/[^a-z]+/)
          .filter(Boolean);
        if (words.length !== 4 || !words.every((w) => /^[a-z]{3,12}$/.test(w))) {
          return sendJson(res, 400, { error: 'Expected 4 valid lowercase words in phrase' });
        }
        try {
          const { bytes, contentType, provider } = await generateIllustration(words, variant);
          res.writeHead(200, {
            'Content-Type': contentType,
            'Cache-Control': 'public, max-age=86400',
            'X-Icon-Provider': provider,
          });
          res.end(bytes);
          return;
        } catch (err) {
          return sendJson(res, 503, { error: err.message || 'Illustration service unavailable' });
        }
      }

      if (pathname === '/api/grid') {
        const south = Number(reqUrl.searchParams.get('south'));
        const north = Number(reqUrl.searchParams.get('north'));
        const west = Number(reqUrl.searchParams.get('west'));
        const east = Number(reqUrl.searchParams.get('east'));
        if (![south, north, west, east].every(Number.isFinite)) {
          return sendJson(res, 400, { error: 'Invalid viewport bounds' });
        }
        const sw = latLonToRowCol(Math.max(-89.9999, south), west);
        const ne = latLonToRowCol(Math.min(89.9999, north), east);
        const rowMin = Math.max(0, Math.min(sw.row, ne.row));
        const rowMax = Math.min(N_LAT - 1, Math.max(sw.row, ne.row));
        const rowCount = rowMax - rowMin + 1;
        if (rowCount > 120) {
          return sendJson(res, 200, { tooWide: true, latLines: [], lonLines: [] });
        }

        const latLines = [];
        for (let r = rowMin; r <= rowMax + 1; r++) {
          latLines.push(r === N_LAT ? 90.0 : -90.0 + r * DELTA_LAT_DEG);
        }

        // Exact per-row vertical edges using each row's true N_LON(r) so every 4m cell aligns pixel-perfectly
        const rowBands = [];
        let totalVerts = 0;
        for (let r = rowMin; r <= rowMax; r++) {
          const cols = nLon(r);
          const lonStep = 360.0 / cols;
          const cMin = Math.max(0, Math.floor((west + 180.0) / lonStep));
          const cMax = Math.min(cols, Math.ceil((east + 180.0) / lonStep));
          if (cMax - cMin > 160) {
            return sendJson(res, 200, { tooWide: true, latLines: [], rowBands: [] });
          }
          const lons = [];
          for (let c = cMin; c <= cMax; c++) {
            lons.push(c === cols ? 180.0 : -180.0 + c * lonStep);
          }
          totalVerts += lons.length;
          if (totalVerts > 12000) {
            return sendJson(res, 200, { tooWide: true, latLines: [], rowBands: [] });
          }
          rowBands.push({
            south: -90.0 + r * DELTA_LAT_DEG,
            north: r === N_LAT - 1 ? 90.0 : -90.0 + (r + 1) * DELTA_LAT_DEG,
            lons,
          });
        }

        return sendJson(res, 200, { tooWide: false, latLines, rowBands });
      }

      if (pathname === '/api/route') {
        const fromLat = parseCoordParam(reqUrl.searchParams.get('fromLat'), -90, 90);
        const fromLon = parseCoordParam(reqUrl.searchParams.get('fromLon'), -180, 180);
        const toLat = parseCoordParam(reqUrl.searchParams.get('toLat'), -90, 90);
        const toLon = parseCoordParam(reqUrl.searchParams.get('toLon'), -180, 180);
        const mode = normalizeMode(reqUrl.searchParams.get('mode'));

        if (fromLat === null || fromLon === null || toLat === null || toLon === null) {
          return sendJson(res, 400, { error: 'Invalid fromLat/fromLon/toLat/toLon parameters' });
        }

        const route = await fetchRoute({ lat: fromLat, lon: fromLon }, { lat: toLat, lon: toLon }, mode);
        return sendJson(res, 200, route);
      }

      if (pathname === '/api/search') {
        const q = (reqUrl.searchParams.get('q') || '').trim();
        if (!q) return sendJson(res, 200, { query: q, mode: 'empty', results: [] });

        const focusLat = reqUrl.searchParams.get('lat');
        const focusLon = reqUrl.searchParams.get('lon');
        const focus =
          focusLat !== null && focusLon !== null && Number.isFinite(Number(focusLat)) && Number.isFinite(Number(focusLon))
            ? { lat: Number(focusLat), lon: Number(focusLon) }
            : null;

        // 1. Check raw "lat, lon"
        const coord = tryParseLatLon(q);
        if (coord) {
          const encoded = codec.encode(coord.lat, coord.lon);
          return sendJson(res, 200, {
            query: q,
            mode: 'coordinates',
            results: [
              {
                kind: 'coordinates',
                title: `${coord.lat.toFixed(6)}, ${coord.lon.toFixed(6)}`,
                subtitle: 'Direct WGS84 coordinates',
                lat: coord.lat,
                lon: coord.lon,
                address: serializeAddress(encoded),
              },
            ],
          });
        }

        // 2. Check Stage 5 4-word phrase (exact, transposed, or 1-char typo)
        const parsed = parsePhrase(codec, q, focus);
        if (parsed.primary) {
          const items = [parsed.primary, ...parsed.suggestions].map((addr, idx) => ({
            kind: 'phrase',
            title: addr.phrase,
            subtitle:
              idx === 0 && parsed.status === 'exact'
                ? 'Exact 4-word match'
                : addr.repairType === 'spoken_articles'
                  ? 'Matched spoken sentence (articles ignored)'
                  : addr.repairType === 'transposition' || addr.repairType === 'transposition_noun_swap'
                    ? 'Auto-repaired word order'
                    : addr.repairType === 'noun_swap'
                      ? 'Swapped subject/object noun candidate'
                      : addr.repairType?.startsWith('phonetic_')
                        ? '1-phoneme speech recovery match'
                        : 'Fuzzy typo match',
            lat: addr.bbox.centerLat,
            lon: addr.bbox.centerLon,
            address: serializeAddress(addr),
          }));
          return sendJson(res, 200, {
            query: q,
            mode: parsed.status,
            results: items,
          });
        }

        // 3. Failsafe place search (Photon primary -> Nominatim fallback)
        // Attaches 4words address for API callers while staying 100% compatible with Cloudflare Pages Function
        let geo = { provider: 'none', results: [], fallbackUsed: false, degraded: false };
        let geocodeError = null;
        try {
          const out = await fetchPlaces(q, focus ? { lat: focus.lat, lon: focus.lon } : {});
          if (Array.isArray(out)) {
            geo = { provider: 'mock', results: out, fallbackUsed: false, degraded: false };
          } else {
            geo = out;
          }
        } catch (err) {
          geocodeError = err.message;
          geo.degraded = true;
        }

        const results = (geo.results || []).map((p) => {
          const lat = Number(p.lat);
          const lon = Number(p.lon);
          const encoded = codec.encode(lat, lon);
          const title = p.title || p.name || String(p.display_name || q).split(',')[0].trim();
          const subtitle = p.subtitle ?? (p.display_name ? String(p.display_name).split(',').slice(1).join(',').trim() : '');
          return {
            kind: 'place',
            title,
            subtitle,
            category: p.category || p.type || 'place',
            lat,
            lon,
            address: serializeAddress(encoded),
          };
        });

        return sendJson(res, 200, {
          query: q,
          mode: 'places',
          provider: geo.provider,
          fallbackUsed: Boolean(geo.fallbackUsed),
          degraded: Boolean(geo.degraded),
          geocodeError,
          results,
        });
      }

      // --- Static client-side core modules (/core/*) & offline data (/data/*) ---
      // Mirrors Cloudflare Pages dist/codes/ static layout 1-to-1!
      let fullPath = null;
      if (pathname.startsWith('/core/')) {
        const candidate = path.resolve(CORE_DIR, pathname.slice('/core/'.length));
        if (candidate.startsWith(CORE_DIR)) fullPath = candidate;
      } else if (pathname.startsWith('/data/')) {
        const candidate = path.resolve(GEN_DIR, pathname.slice('/data/'.length));
        if (candidate.startsWith(GEN_DIR)) fullPath = candidate;
      } else {
        const safeRel = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
        const candidate = path.resolve(PUBLIC_DIR, safeRel);
        if (candidate.startsWith(PUBLIC_DIR)) fullPath = candidate;
      }

      // Clean SPA fallback for 4words URLs like /lunch.clouded.hearty.bonobo (no # needed)
      if (!fullPath || !fs.existsSync(fullPath) || fs.statSync(fullPath).isDirectory()) {
        const slug = decodeURIComponent(pathname).replace(/^\/+|\/+$/g, '');
        if (/^[a-z]{3,12}\.[a-z]{3,12}\.[a-z]{3,12}\.[a-z]{3,12}$/i.test(slug)) {
          fullPath = path.join(PUBLIC_DIR, 'index.html');
        } else {
          res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8' });
          res.end('Not Found');
          return;
        }
      }

      const ext = path.extname(fullPath);
      res.writeHead(200, { 'Content-Type': MIME_TYPES[ext] || 'application/octet-stream' });
      fs.createReadStream(fullPath).pipe(res);
    } catch (err) {
      sendJson(res, 500, { error: err.message || 'Internal server error' });
    }
  });
}

// Run server directly when invoked as `node server.js`
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const PORT = Number(process.env.PORT || 3456);
  const t0 = performance.now();
  const codec = loadCodec();
  const server = createAppServer(codec);
  server.listen(PORT, '127.0.0.1', () => {
    const ms = (performance.now() - t0).toFixed(0);
    console.log(`4words Testnet v0.3-alpha map server ready in ${ms}ms`);
    console.log(`  Open: http://127.0.0.1:${PORT}`);
  });
}
