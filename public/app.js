/**
 * 4words Interactive Map Explorer — 100% Client-Side Engine + Mobile-Native UX + Geolocation
 *
 * Runs FourWordsCodec, TierMask, WGS84 zoned grid, and Stage 5 parser directly in the browser
 * from ~140 KB brotli static assets (/core/* + /data/*). Zero backend required for encoding,
 * decoding, 4m grid rendering, GPS locating, or map tapping!
 */

import { FourWordsCodec } from '/core/codec.js';
import { DELTA_LAT_DEG, N_LAT, haversineMeters, latLonToRowCol, nLon } from '/core/grid.js';
import { TierMask } from '/core/mask.js';
import { NeuralStorybookPacker } from '/core/packer.js';
import { normalizeTokens, parsePhrase, stripSpokenArticles } from '/core/parser.js';
import { searchOfflineLandmarks } from '/offline_places.js';
import {
  createFailoverMonitor,
  getMapProviderChain,
} from '/tiles.js';

const DATA_VERSION = '0.3.0';

// DOM refs
const searchForm = document.getElementById('search-form');
const searchInput = document.getElementById('search-input');
const clearBtn = document.getElementById('clear-btn');
const resultsCard = document.getElementById('results-card');
const searchStatus = document.getElementById('search-status');
const searchDiagnostic = document.getElementById('search-diagnostic');
const resultsList = document.getElementById('results-list');
const inspector = document.getElementById('inspector');
const sheetHandle = document.getElementById('sheet-handle');
const repairBanner = document.getElementById('repair-banner');
const phraseText = document.getElementById('phrase-text');
const placeCaption = document.getElementById('place-caption');
const metaCoord = document.getElementById('meta-coord');
const metaSize = document.getElementById('meta-size');
const metaGrid = document.getElementById('meta-grid');
const copyBtn = document.getElementById('copy-btn');
const directionsBtn = document.getElementById('directions-btn');
const shareBtn = document.getElementById('share-btn');
const zoomCellBtn = document.getElementById('zoom-cell-btn');
const illustrateBtn = document.getElementById('illustrate-btn');
const failoverToast = document.getElementById('failover-toast');
const layersFab = document.getElementById('layers-fab');
const layerSwitcher = document.getElementById('layer-switcher');
const locateBtn = document.getElementById('locate-btn');

// Directions UI refs
const openDirBarBtn = document.getElementById('open-dir-bar-btn');
const directionsCard = document.getElementById('directions-card');
const directionsForm = document.getElementById('directions-form');
const dirCloseBtn = document.getElementById('dir-close-btn');
const dirOriginInput = document.getElementById('dir-origin');
const dirDestInput = document.getElementById('dir-dest');
const dirUseGpsBtn = document.getElementById('dir-use-gps');
const dirSwapBtn = document.getElementById('dir-swap-btn');
const dirStatus = document.getElementById('dir-status');
const dirSummary = document.getElementById('dir-summary');
const dirMetrics = document.getElementById('dir-metrics');
const dirEta = document.getElementById('dir-eta');
const dirDist = document.getElementById('dir-dist');
const dirProvider = document.getElementById('dir-provider');
const dirGmapsLink = document.getElementById('dir-gmaps-link');
const dirStepsToggle = document.getElementById('dir-steps-toggle');
const dirStepsList = document.getElementById('dir-steps-list');
const dirModeBtns = document.querySelectorAll('.dir-mode-btn');

// Opt-in iconic cartoon illustration refs (right-side create/preview/redraw panel)
const illustrateLabel = document.getElementById('illustrate-label');
const iconFrame = document.getElementById('icon-frame');
const sceneIcon = document.getElementById('scene-icon');
const iconLoader = document.getElementById('icon-loader');
const iconRegen = document.getElementById('icon-regen');
const iconRegenLabel = document.getElementById('icon-regen-label');
const iconModal = document.getElementById('icon-modal');
const iconModalCard = document.getElementById('icon-modal-card');
const modalImg = document.getElementById('modal-img');
const modalLoader = document.getElementById('modal-loader');
const modalCaption = document.getElementById('modal-caption');
const modalSub = document.getElementById('modal-sub');
const modalRegenBtn = document.getElementById('modal-regen-btn');
const modalSaveBtn = document.getElementById('modal-save-btn');
const modalCloseBtn = document.getElementById('modal-close-btn');

if (typeof navigator.share === 'function') {
  shareBtn.classList.remove('hidden');
}

let codec = null;
let map = null;
let failoverMonitor = null;
let currentAddress = null;
let searchMarkers = [];
let activePopup = null;
let iconAbort = null;
let currentIconVariant = 0;
let currentIconEntry = null;
const iconCache = new Map(); // key ("phrase|t|v") -> { blobUrl, provider, mime }
const MAX_ICON_CACHE = 24;
let toastTimer = null;

// Geolocation state
let userPosition = null; // { lat, lon, accuracy, timestamp }
let geoWatchId = null;
let userInteracted = false;
let locateInFlight = false;

// Directions state
let directionsOpen = false;
let dirMode = 'driving'; // 'driving' | 'walking' | 'cycling'
let dirOrigin = null; // { lat, lon, label, isGps? }
let dirDest = null; // { lat, lon, label, isGps? }
let dirRoute = null; // Normalized route payload from /api/route
let dirActiveField = null; // 'origin' | 'dest' | null
let dirAbort = null;
let dirRequestSeq = 0;

function formatDotPhrase(addr) {
  if (!addr) return '';
  if (Array.isArray(addr.words) && addr.words.length > 0) {
    return addr.words.join('.');
  }
  return String(addr.phrase || '')
    .trim()
    .replace(/\s+/g, '.');
}

function formatDotPhraseHtml(addr) {
  const words =
    Array.isArray(addr?.words) && addr.words.length > 0
      ? addr.words
      : String(addr?.phrase || '')
          .trim()
          .split(/\s+/)
          .filter(Boolean);
  return words.map((w) => escapeHtml(w)).join('.<wbr>');
}

function buildGoogleMapsUrl({ origin = null, destination = null, mode = 'driving' }) {
  if (!destination || !Number.isFinite(destination.lat) || !Number.isFinite(destination.lon)) {
    return 'https://www.google.com/maps';
  }
  const gMode = mode === 'cycling' ? 'bicycling' : mode === 'walking' ? 'walking' : 'driving';
  const params = new URLSearchParams({
    api: '1',
    destination: `${destination.lat.toFixed(6)},${destination.lon.toFixed(6)}`,
    travelmode: gMode,
  });
  if (origin && Number.isFinite(origin.lat) && Number.isFinite(origin.lon)) {
    params.set('origin', `${origin.lat.toFixed(6)},${origin.lon.toFixed(6)}`);
  }
  return `https://www.google.com/maps/dir/?${params.toString()}`;
}

function formatDuration(seconds) {
  const s = Math.max(0, Math.round(Number(seconds) || 0));
  if (s < 60) return '1 min';
  const mins = Math.round(s / 60);
  if (mins < 60) return `${mins} min`;
  const h = Math.floor(mins / 60);
  const m = mins % 60;
  return m > 0 ? `${h} hr ${m} min` : `${h} hr`;
}

function formatDistance(meters) {
  const m = Math.max(0, Number(meters) || 0);
  if (m < 1000) return `${Math.round(m)} m`;
  if (m < 10000) return `${(m / 1000).toFixed(1)} km`;
  return `${Math.round(m / 1000)} km`;
}

const EMPTY_FC = { type: 'FeatureCollection', features: [] };

function isMobileViewport() {
  return window.innerWidth <= 720;
}

function escapeHtml(str) {
  return String(str)
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function showToast(msg, durationMs = 3600) {
  failoverToast.textContent = msg;
  failoverToast.classList.remove('hidden');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => failoverToast.classList.add('hidden'), durationMs);
}

/**
 * Keep --sheet-height CSS variable synced with the actual bottom sheet height on mobile
 * so floating action buttons and attribution glide cleanly right above the sheet.
 */
function syncSheetHeightVar() {
  if (!inspector || inspector.classList.contains('hidden')) {
    document.documentElement.style.setProperty('--sheet-height', '16px');
    return;
  }
  const h = Math.ceil(inspector.getBoundingClientRect().height);
  if (h > 0) {
    document.documentElement.style.setProperty('--sheet-height', `${h}px`);
  }
}

/**
 * Keep --br-controls-height synced with MapLibre's bottom-right control stack (+/-/attribution)
 * so the desktop Locate Me FAB always sits cleanly above it without ever overlapping.
 */
function syncBottomRightControlsVar() {
  const br = document.querySelector('.maplibregl-ctrl-bottom-right');
  if (!br) return;
  const h = Math.ceil(br.getBoundingClientRect().height);
  if (h > 0) {
    document.documentElement.style.setProperty('--br-controls-height', `${h}px`);
  }
}

if (typeof ResizeObserver !== 'undefined') {
  const ro = new ResizeObserver(syncSheetHeightVar);
  ro.observe(inspector);
}
window.addEventListener('resize', () => {
  syncSheetHeightVar();
  syncBottomRightControlsVar();
});

function setSheetCollapsed(collapsed) {
  inspector.classList.toggle('collapsed', collapsed);
  requestAnimationFrame(syncSheetHeightVar);
}

function getFlyToPadding() {
  if (!isMobileViewport()) return { top: 40, bottom: 40, left: 40, right: 40 };
  const sheetH = inspector.classList.contains('hidden')
    ? 24
    : Math.ceil(inspector.getBoundingClientRect().height);
  return {
    top: 112,
    bottom: Math.min(sheetH + 24, Math.floor(window.innerHeight * 0.45)),
    left: 20,
    right: 20,
  };
}

/**
 * Load the v0.3 offline wordlists, 4-tier sharp 2km spatial mask, 4-bit neural DP tables, and phonemes.
 */
async function loadClientCodec() {
  const q = `?v=${DATA_VERSION}`;
  const [prepsTxt, adjsTxt, verbsTxt, verbsIntrTxt, nounsTxt, phonemesTxt, maskBuf, tablesBuf] =
    await Promise.all([
      fetch(`/data/prep.txt${q}`).then((r) => r.text()),
      fetch(`/data/adj.txt${q}`).then((r) => r.text()),
      fetch(`/data/verb.txt${q}`).then((r) => r.text()),
      fetch(`/data/verb_intr.txt${q}`).then((r) => r.text()),
      fetch(`/data/noun.txt${q}`).then((r) => r.text()),
      fetch(`/data/phonemes.tsv${q}`).then((r) => (r.ok ? r.text() : '')),
      fetch(`/data/tier_mask.bin${q}`).then((r) => r.arrayBuffer()),
      fetch(`/data/neural_tables.bin${q}`).then((r) => r.arrayBuffer()),
    ]);

  const preps = prepsTxt.trim().split('\n');
  const adjs = adjsTxt.trim().split('\n');
  const verbs = verbsTxt.trim().split('\n');
  const verbsIntr = verbsIntrTxt.trim().split('\n');
  const nouns = nounsTxt.trim().split('\n');
  const mask = new TierMask(maskBuf);
  const packer = new NeuralStorybookPacker(tablesBuf);
  return new FourWordsCodec({ preps, adjs, verbs, verbsIntr, nouns, mask, packer, phonemes: phonemesTxt });
}

let gridBufferBounds = null;
let gridVisible = false;
let gridRafPending = false;

/**
 * Build a single MultiLineString Feature for the exact 4m x 4m WGS84 zoned grid,
 * padded ~1.8x around the current viewport so panning is pure 60fps GPU movement
 * without popping or repeated Web Worker GeoJSON uploads.
 */
function buildBufferedGridGeoJson() {
  if (!map || map.getZoom() < 17.2) {
    gridBufferBounds = null;
    gridVisible = false;
    return EMPTY_FC;
  }

  const b = map.getBounds();
  const latSpan = Math.max(1e-5, b.getNorth() - b.getSouth());
  const lonSpan = Math.max(1e-5, b.getEast() - b.getWest());
  const padLat = latSpan * 0.45;
  const padLon = lonSpan * 0.45;

  const south = Math.max(-89.9999, b.getSouth() - padLat);
  const north = Math.min(89.9999, b.getNorth() + padLat);
  const west = Math.max(-180, b.getWest() - padLon);
  const east = Math.min(180, b.getEast() + padLon);

  const sw = latLonToRowCol(south, west);
  const ne = latLonToRowCol(north, east);
  const rowMin = Math.max(0, Math.min(sw.row, ne.row));
  const rowMax = Math.min(N_LAT - 1, Math.max(sw.row, ne.row));
  if (rowMax - rowMin > 220) {
    gridBufferBounds = null;
    gridVisible = false;
    return EMPTY_FC;
  }

  const lines = [];
  let minLonAll = 180;
  let maxLonAll = -180;

  let runStartRow = rowMin;
  while (runStartRow <= rowMax) {
    const cols = nLon(runStartRow);
    let runEndRow = runStartRow;
    while (runEndRow + 1 <= rowMax && nLon(runEndRow + 1) === cols) {
      runEndRow++;
    }
    const lonStep = 360.0 / cols;
    const cMin = Math.max(0, Math.floor((west + 180.0) / lonStep));
    const cMax = Math.min(cols, Math.ceil((east + 180.0) / lonStep));
    if (cMax - cMin > 260) {
      gridBufferBounds = null;
      gridVisible = false;
      return EMPTY_FC;
    }

    const rSouth = -90.0 + runStartRow * DELTA_LAT_DEG;
    const rNorth = runEndRow === N_LAT - 1 ? 90.0 : -90.0 + (runEndRow + 1) * DELTA_LAT_DEG;

    for (let c = cMin; c <= cMax; c++) {
      const lon = c === cols ? 180.0 : -180.0 + c * lonStep;
      if (lon < minLonAll) minLonAll = lon;
      if (lon > maxLonAll) maxLonAll = lon;
      lines.push([
        [lon, rSouth],
        [lon, rNorth],
      ]);
    }
    runStartRow = runEndRow + 1;
  }

  for (let r = rowMin; r <= rowMax + 1; r++) {
    const lat = r === N_LAT ? 90.0 : -90.0 + r * DELTA_LAT_DEG;
    lines.push([
      [minLonAll, lat],
      [maxLonAll, lat],
    ]);
  }

  gridBufferBounds = { south, north, west, east };
  gridVisible = true;
  return {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        geometry: { type: 'MultiLineString', coordinates: lines },
      },
    ],
  };
}

function viewportFitsInsideGridBuffer() {
  if (!gridVisible || !gridBufferBounds || !map) return false;
  if (map.getZoom() < 17.2) return false;
  const b = map.getBounds();
  return (
    b.getSouth() >= gridBufferBounds.south &&
    b.getNorth() <= gridBufferBounds.north &&
    b.getWest() >= gridBufferBounds.west &&
    b.getEast() <= gridBufferBounds.east
  );
}

function buildSelectedCellGeoJson(addr) {
  if (!addr?.bbox) return { rect: EMPTY_FC, point: EMPTY_FC };
  const { south, north, west, east, centerLat, centerLon } = addr.bbox;
  return {
    rect: {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          properties: { tier: addr.tier },
          geometry: {
            type: 'Polygon',
            coordinates: [
              [
                [west, south],
                [east, south],
                [east, north],
                [west, north],
                [west, south],
              ],
            ],
          },
        },
      ],
    },
    point: {
      type: 'FeatureCollection',
      features: [
        {
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [centerLon, centerLat] },
        },
      ],
    },
  };
}

function buildUserLocationGeoJson(pos) {
  if (!pos || !Number.isFinite(pos.lat) || !Number.isFinite(pos.lon)) {
    return { dot: EMPTY_FC, ring: EMPTY_FC };
  }

  const dot = {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        geometry: { type: 'Point', coordinates: [pos.lon, pos.lat] },
      },
    ],
  };

  // Approximate accuracy circle polygon (clamped to 4m–2500m for clean rendering)
  const radiusM = Math.max(4, Math.min(Number(pos.accuracy) || 15, 2500));
  const steps = 48;
  const latRad = (pos.lat * Math.PI) / 180;
  const dLat = radiusM / 111320;
  const dLon = radiusM / (111320 * Math.max(0.05, Math.cos(latRad)));
  const ringCoords = [];
  for (let i = 0; i <= steps; i++) {
    const theta = (i / steps) * Math.PI * 2;
    ringCoords.push([pos.lon + dLon * Math.cos(theta), pos.lat + dLat * Math.sin(theta)]);
  }

  const ring = {
    type: 'FeatureCollection',
    features: [
      {
        type: 'Feature',
        geometry: { type: 'Polygon', coordinates: [ringCoords] },
      },
    ],
  };

  return { dot, ring };
}

function buildRouteGeoJson() {
  const lineFeatures = [];
  if (dirRoute?.geometry?.coordinates?.length >= 2) {
    lineFeatures.push({
      type: 'Feature',
      properties: {
        mode: dirRoute.mode || dirMode,
        degraded: Boolean(dirRoute.degraded),
      },
      geometry: dirRoute.geometry,
    });
  }

  const endpointFeatures = [];
  if (dirOrigin && Number.isFinite(dirOrigin.lat) && Number.isFinite(dirOrigin.lon)) {
    endpointFeatures.push({
      type: 'Feature',
      properties: { role: 'origin' },
      geometry: { type: 'Point', coordinates: [dirOrigin.lon, dirOrigin.lat] },
    });
  }
  if (dirDest && Number.isFinite(dirDest.lat) && Number.isFinite(dirDest.lon)) {
    endpointFeatures.push({
      type: 'Feature',
      properties: { role: 'dest' },
      geometry: { type: 'Point', coordinates: [dirDest.lon, dirDest.lat] },
    });
  }

  return {
    line: { type: 'FeatureCollection', features: lineFeatures },
    endpoints: { type: 'FeatureCollection', features: endpointFeatures },
  };
}

/**
 * Attach (or re-attach after a basemap style switch/failover) the WebGL 4m grid,
 * selected cell, and live GPS blue-dot layers.
 * Note: Do NOT gate on map.isStyleLoaded() — in MapLibre GL v4 it returns false while vector tiles stream!
 */
function ensureOverlayLayers() {
  if (!map || !map.getStyle()) return;

  try {
    const isSat = failoverMonitor?.getMode() === 'satellite';
    if (!map.getSource('fourword-grid')) {
      map.addSource('fourword-grid', { type: 'geojson', data: buildBufferedGridGeoJson() });
      map.addLayer({
        id: 'fourword-grid-lines',
        type: 'line',
        source: 'fourword-grid',
        paint: {
          'line-color': isSat ? '#ffffff' : '#3c4043',
          'line-width': 1,
          'line-opacity': isSat ? 0.45 : 0.35,
        },
      });
    }

    const sel = buildSelectedCellGeoJson(currentAddress);
    if (!map.getSource('fourword-selected-rect')) {
      map.addSource('fourword-selected-rect', { type: 'geojson', data: sel.rect });
      map.addLayer({
        id: 'fourword-selected-fill',
        type: 'fill',
        source: 'fourword-selected-rect',
        paint: { 'fill-color': '#1a73e8', 'fill-opacity': 0.24 },
      });
      map.addLayer({
        id: 'fourword-selected-outline',
        type: 'line',
        source: 'fourword-selected-rect',
        paint: { 'line-color': '#1a73e8', 'line-width': 2.5 },
      });
    }

    if (!map.getSource('fourword-selected-point')) {
      map.addSource('fourword-selected-point', { type: 'geojson', data: sel.point });
      map.addLayer({
        id: 'fourword-selected-dot',
        type: 'circle',
        source: 'fourword-selected-point',
        paint: {
          'circle-radius': 4.5,
          'circle-color': '#ea4335',
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2,
        },
      });
    }

    // Directions route polyline + A/B endpoint markers
    const routeData = buildRouteGeoJson();
    if (!map.getSource('fourword-route-line')) {
      map.addSource('fourword-route-line', { type: 'geojson', data: routeData.line });
      map.addLayer({
        id: 'fourword-route-casing',
        type: 'line',
        source: 'fourword-route-line',
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': '#ffffff',
          'line-width': 8,
          'line-opacity': 0.92,
        },
      });
      map.addLayer({
        id: 'fourword-route-solid',
        type: 'line',
        source: 'fourword-route-line',
        filter: ['all', ['!=', ['get', 'mode'], 'walking'], ['!=', ['get', 'degraded'], true]],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['match', ['get', 'mode'], 'cycling', '#0f9d58', '#1a73e8'],
          'line-width': 5,
        },
      });
      map.addLayer({
        id: 'fourword-route-dashed',
        type: 'line',
        source: 'fourword-route-line',
        filter: ['any', ['==', ['get', 'mode'], 'walking'], ['==', ['get', 'degraded'], true]],
        layout: { 'line-cap': 'round', 'line-join': 'round' },
        paint: {
          'line-color': ['case', ['==', ['get', 'degraded'], true], '#5f6368', '#1a73e8'],
          'line-width': 4.5,
          'line-dasharray': [1.6, 1.4],
        },
      });
    }

    if (!map.getSource('fourword-route-endpoints')) {
      map.addSource('fourword-route-endpoints', { type: 'geojson', data: routeData.endpoints });
      map.addLayer({
        id: 'fourword-route-endpoint-circles',
        type: 'circle',
        source: 'fourword-route-endpoints',
        paint: {
          'circle-radius': 7,
          'circle-color': ['match', ['get', 'role'], 'origin', '#188038', '#d93025'],
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.5,
        },
      });
    }

    // Live blue GPS dot & translucent accuracy ring
    const loc = buildUserLocationGeoJson(userPosition);
    if (!map.getSource('fourword-user-ring')) {
      map.addSource('fourword-user-ring', { type: 'geojson', data: loc.ring });
      map.addLayer({
        id: 'fourword-user-ring-fill',
        type: 'fill',
        source: 'fourword-user-ring',
        paint: { 'fill-color': '#1a73e8', 'fill-opacity': 0.14 },
      });
      map.addLayer({
        id: 'fourword-user-ring-stroke',
        type: 'line',
        source: 'fourword-user-ring',
        paint: { 'line-color': '#1a73e8', 'line-width': 1, 'line-opacity': 0.35 },
      });
    }

    if (!map.getSource('fourword-user-dot')) {
      map.addSource('fourword-user-dot', { type: 'geojson', data: loc.dot });
      map.addLayer({
        id: 'fourword-user-dot-halo',
        type: 'circle',
        source: 'fourword-user-dot',
        paint: {
          'circle-radius': 11,
          'circle-color': '#1a73e8',
          'circle-opacity': 0.2,
        },
      });
      map.addLayer({
        id: 'fourword-user-dot-core',
        type: 'circle',
        source: 'fourword-user-dot',
        paint: {
          'circle-radius': 6,
          'circle-color': '#1a73e8',
          'circle-stroke-color': '#ffffff',
          'circle-stroke-width': 2.5,
        },
      });
    }
  } catch {
    // Style still mid-transition; next style.load / load event will attach layers
  }
}

function refreshGridSource(force = false) {
  if (!map) return;
  if (!map.getSource('fourword-grid')) {
    ensureOverlayLayers();
    return;
  }
  const zoomOk = map.getZoom() >= 17.2;
  if (!zoomOk) {
    if (gridVisible || force) {
      gridVisible = false;
      gridBufferBounds = null;
      map.getSource('fourword-grid')?.setData(EMPTY_FC);
    }
    return;
  }
  if (!force && viewportFitsInsideGridBuffer()) return;
  map.getSource('fourword-grid')?.setData(buildBufferedGridGeoJson());
}

function scheduleGridCheck() {
  if (gridRafPending) return;
  gridRafPending = true;
  requestAnimationFrame(() => {
    gridRafPending = false;
    refreshGridSource(false);
  });
}

function refreshSelectedSources() {
  if (!map) return;
  if (!map.getSource('fourword-selected-rect')) ensureOverlayLayers();
  const sel = buildSelectedCellGeoJson(currentAddress);
  map.getSource('fourword-selected-rect')?.setData(sel.rect);
  map.getSource('fourword-selected-point')?.setData(sel.point);
}

function refreshUserLocationSources() {
  if (!map) return;
  if (!map.getSource('fourword-user-dot')) ensureOverlayLayers();
  const loc = buildUserLocationGeoJson(userPosition);
  map.getSource('fourword-user-ring')?.setData(loc.ring);
  map.getSource('fourword-user-dot')?.setData(loc.dot);
}

function refreshRouteSources() {
  if (!map) return;
  if (!map.getSource('fourword-route-line')) ensureOverlayLayers();
  const routeData = buildRouteGeoJson();
  map.getSource('fourword-route-line')?.setData(routeData.line);
  map.getSource('fourword-route-endpoints')?.setData(routeData.endpoints);
}

function iconCacheKey(addr, variant = 0) {
  return `${addr.phrase}|${addr.template || 1}|${variant}`;
}

function setIconCacheEntry(key, entry) {
  if (iconCache.has(key)) iconCache.delete(key);
  iconCache.set(key, entry);
  while (iconCache.size > MAX_ICON_CACHE) {
    const oldestKey = iconCache.keys().next().value;
    const oldest = iconCache.get(oldestKey);
    iconCache.delete(oldestKey);
    if (oldest?.blobUrl && oldest !== currentIconEntry) {
      URL.revokeObjectURL(oldest.blobUrl);
    }
  }
}

function applyIconEntry(entry, addr) {
  currentIconEntry = entry;
  illustrateBtn.classList.add('hidden');
  illustrateBtn.disabled = false;
  iconFrame.classList.remove('hidden', 'loading');
  sceneIcon.src = entry.blobUrl;
  sceneIcon.classList.remove('hidden');
  iconLoader.classList.add('hidden');
  iconRegen.classList.remove('hidden');
  iconRegen.disabled = false;
  iconRegenLabel.textContent = 'Redraw';
  if (!iconModal.classList.contains('hidden')) {
    syncModalIcon(entry, addr);
  }
  requestAnimationFrame(syncSheetHeightVar);
}

function syncModalIcon(entry, addr) {
  if (!entry || !addr) return;
  modalImg.src = entry.blobUrl;
  modalLoader.classList.add('hidden');
  modalRegenBtn.disabled = false;
  const dotPhrase = formatDotPhrase(addr);
  modalCaption.textContent = dotPhrase;
  const ext = entry.mime?.includes('png') ? 'png' : entry.mime?.includes('jpeg') ? 'jpg' : 'webp';
  modalSaveBtn.href = entry.blobUrl;
  modalSaveBtn.download = `${dotPhrase}.${ext}`;
  modalSub.textContent = entry.provider
    ? `4words iconic cartoon · ${entry.provider} · Tap outside to close`
    : '4words iconic cartoon · Tap outside to close';
}

function resetExperimentalIcon(addr = null) {
  if (iconAbort) {
    iconAbort.abort();
    iconAbort = null;
  }
  currentIconVariant = 0;
  currentIconEntry = null;
  iconModal.classList.add('hidden');
  modalLoader.classList.add('hidden');
  modalRegenBtn.disabled = false;

  // Instant 0ms restore if the user already generated this square's cartoon in this session
  if (addr) {
    const cached = iconCache.get(iconCacheKey(addr, 0));
    if (cached) {
      applyIconEntry(cached, addr);
      return;
    }
  }

  iconFrame.classList.add('hidden');
  iconFrame.classList.remove('loading');
  sceneIcon.classList.add('hidden');
  iconLoader.classList.add('hidden');
  iconRegen.classList.add('hidden');
  iconRegen.disabled = false;
  iconRegenLabel.textContent = 'Redraw';
  illustrateBtn.classList.remove('hidden');
  illustrateBtn.disabled = false;
  illustrateLabel.textContent = 'Cartoon';
  requestAnimationFrame(syncSheetHeightVar);
}

function showSelectedCell(
  addr,
  { caption = null, repairNote = null, pan = false, zoom = null, expandSheet = true } = {}
) {
  if (!addr || !addr.bbox) return;
  const changedPhrase = !currentAddress || currentAddress.phrase !== addr.phrase;
  currentAddress = addr;

  refreshSelectedSources();

  inspector.classList.remove('hidden');
  if (expandSheet) setSheetCollapsed(false);

  phraseText.innerHTML = formatDotPhraseHtml(addr);

  if (repairNote) {
    repairBanner.textContent = repairNote;
    repairBanner.classList.remove('hidden');
  } else {
    repairBanner.classList.add('hidden');
  }

  if (caption) {
    placeCaption.textContent = caption;
    placeCaption.classList.remove('hidden');
  } else {
    placeCaption.classList.add('hidden');
  }

  metaCoord.textContent = `${addr.bbox.centerLat.toFixed(5)}, ${addr.bbox.centerLon.toFixed(5)}`;
  metaSize.textContent = `${addr.bbox.widthM.toFixed(1)}m × ${addr.bbox.heightM.toFixed(1)}m`;
  metaGrid.textContent = `#${addr.gridId.toString()}`;

  syncSheetHeightVar();

  if (pan && map) {
    const targetZoom = zoom ?? Math.max(map.getZoom(), 18.2);
    map.flyTo({
      center: [addr.bbox.centerLon, addr.bbox.centerLat],
      zoom: targetZoom,
      padding: getFlyToPadding(),
      duration: 650,
    });
  }

  const targetPath = `/${addr.words.join('.')}`;
  if (window.location.pathname !== targetPath || window.location.hash) {
    history.replaceState(null, '', targetPath);
  }

  if (changedPhrase) resetExperimentalIcon(addr);
}

function formatLocationCaption(accuracy) {
  if (Number.isFinite(accuracy) && accuracy > 0 && accuracy < 1000) {
    return `Your current location · ±${Math.round(accuracy)}m`;
  }
  return 'Your current location';
}

function startPassiveLocationWatch() {
  if (!('geolocation' in navigator) || geoWatchId !== null) return;
  try {
    geoWatchId = navigator.geolocation.watchPosition(
      (pos) => {
        userPosition = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          accuracy: pos.coords.accuracy,
          timestamp: Date.now(),
        };
        locateBtn.classList.add('active');
        refreshUserLocationSources();
      },
      () => {
        // Silent in passive background watch
      },
      { enableHighAccuracy: true, maximumAge: 15000, timeout: 20000 }
    );
  } catch {
    // Ignore watch errors
  }
}

/**
 * Request the user's current GPS position.
 * - isInitial=true: runs silently on first open; never hijacks if the user already tapped/searched,
 *   and never nags with error toasts if permission is denied.
 * - isInitial=false: triggered by tapping the Locate Me FAB; always centers & selects the user's
 *   4m square and shows clear status feedback if denied/unavailable.
 */
function requestUserLocation({ isInitial = false } = {}) {
  if (!('geolocation' in navigator)) {
    if (!isInitial) showToast('Geolocation is not supported by this browser');
    return;
  }

  // If user tapped Locate Me and we already have a very fresh fix, jump immediately while refreshing
  if (!isInitial && userPosition && Date.now() - userPosition.timestamp < 15000 && codec) {
    const addr = codec.encode(userPosition.lat, userPosition.lon);
    showSelectedCell(addr, {
      caption: formatLocationCaption(userPosition.accuracy),
      pan: true,
      zoom: 18.8,
    });
  }

  if (locateInFlight) return;
  locateInFlight = true;
  locateBtn.classList.add('locating');

  navigator.geolocation.getCurrentPosition(
    (pos) => {
      locateInFlight = false;
      locateBtn.classList.remove('locating');
      locateBtn.classList.add('active');

      userPosition = {
        lat: pos.coords.latitude,
        lon: pos.coords.longitude,
        accuracy: pos.coords.accuracy,
        timestamp: Date.now(),
      };
      refreshUserLocationSources();
      startPassiveLocationWatch();

      // If this was the automatic startup request and user already clicked/searched elsewhere,
      // keep the blue GPS dot visible without yanking their camera away!
      if (isInitial && userInteracted) return;

      if (codec) {
        const addr = codec.encode(userPosition.lat, userPosition.lon);
        showSelectedCell(addr, {
          caption: formatLocationCaption(userPosition.accuracy),
          pan: true,
          zoom: 18.8,
        });
      }
    },
    (err) => {
      locateInFlight = false;
      locateBtn.classList.remove('locating');
      if (isInitial) return; // Silent fallback on initial load

      if (err?.code === 1) {
        showToast('Location access denied — enable it in browser settings');
      } else if (err?.code === 3) {
        showToast('Location timed out — try again outdoors');
      } else {
        showToast('Unable to determine your location right now');
      }
    },
    {
      enableHighAccuracy: true,
      timeout: isInitial ? 10000 : 14000,
      maximumAge: isInitial ? 30000 : 5000,
    }
  );
}

function tryParseLatLon(q) {
  const m = q.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?)$/);
  if (!m) return null;
  const lat = Number(m[1]);
  const lon = Number(m[2]);
  if (!Number.isFinite(lat) || !Number.isFinite(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
    return null;
  }
  return { lat, lon };
}

/**
 * Detect explicit 4words syntax (dotted words like "a.b.c.d", leading slash/hash, or full 4words URL).
 * Explicit 4words queries are NEVER sent to external place geocoders (avoiding random unrelated places).
 */
function extractExplicitFourWordInput(raw) {
  const s = String(raw || '').trim();
  const urlMatch = s.match(/^(?:https?:\/\/)?(?:www\.)?4words\.(?:app|codes|foundation)\/#?(.+)$/i);
  if (urlMatch) {
    let tail = urlMatch[1];
    try {
      tail = decodeURIComponent(tail);
    } catch {
      // Keep raw tail if malformed percent-encoding
    }
    return { explicit: true, cleaned: tail.replace(/^\/+|\/+$/g, '') };
  }
  if (/^(?:\/+|#)/.test(s)) {
    const stripped = s.replace(/^(?:\/+|#)+/, '').trim();
    if (stripped.includes('.')) return { explicit: true, cleaned: stripped };
  }
  if (/^[a-z]{2,15}(?:\s*\.\s*[a-z]{2,15}){2,4}\.?$/i.test(s)) {
    return { explicit: true, cleaned: s };
  }
  return { explicit: false, cleaned: s };
}

/**
 * Explain clearly WHY a 4-word input didn't match a mapped square (unknown words, N1==N2, or Surplus Pool).
 */
function buildFourWordDiagnostic(query, { explicit = false } = {}) {
  const { tokens } = stripSpokenArticles(normalizeTokens(query));
  if (!codec) return null;
  if (tokens.length !== 4) {
    if (!explicit) return null;
    return `4words addresses have exactly 4 words separated by dots (e.g. <strong>copper.teapot.under.bridge</strong>). You entered ${tokens.length} word${tokens.length === 1 ? '' : 's'}.`;
  }

  const classified = tokens.map((tok) => codec.classifyToken(tok));
  const unknown = classified.filter((c) => c.slot === null);
  const pillsHtml = classified
    .map((c) =>
      c.slot
        ? `<span class="diag-tok ok">✓ ${escapeHtml(c.tok)} (${c.slot})</span>`
        : `<span class="diag-tok bad">✕ ${escapeHtml(c.tok)}</span>`
    )
    .join('');

  if (unknown.length > 0) {
    const names = unknown.map((u) => `"${escapeHtml(u.tok)}"`).join(', ');
    return (
      `Not in the 4words wordlist (${names} excluded or unknown):` +
      `<div class="diag-tokens">${pillsHtml}</div>`
    );
  }

  const nouns = classified.filter((c) => c.slot === 'noun');
  if (nouns.length === 2 && nouns[0].tok === nouns[1].tok) {
    return (
      `Invalid 4words phrase — the two nouns cannot be the same word ("${escapeHtml(nouns[0].tok)}").` +
      `<div class="diag-tokens">${pillsHtml}</div>`
    );
  }

  const surplusCheck = codec.decode(tokens.join(' '), { allowSurplus: true });
  if (surplusCheck?.isSurplus) {
    return (
      `Valid 4words phrase — currently unassigned (reserved in the Genesis Surplus Pool).` +
      `<div class="diag-tokens">${pillsHtml}</div>`
    );
  }

  return (
    `4words phrases match one of 5 vivid templates (e.g. fox.found.warm.cabin, golden.owl.watched.harbor, warm.amber.candle.glowed, copper.lantern.under.bridge, otter.beside.mossy.pond):` +
    `<div class="diag-tokens">${pillsHtml}</div>`
  );
}

function clearSearchMarkers() {
  for (const m of searchMarkers) m.remove();
  searchMarkers = [];
  if (activePopup) {
    activePopup.remove();
    activePopup = null;
  }
}

function clearSearch() {
  searchInput.value = '';
  clearBtn.classList.add('hidden');
  resultsCard.classList.add('hidden');
  searchDiagnostic.classList.add('hidden');
  searchDiagnostic.innerHTML = '';
  resultsList.innerHTML = '';
  clearSearchMarkers();
}

/**
 * Unified Search:
 *   1. Direct lat, lon (100% offline client-side)
 *   2. 4words phrase with Stage 5 transposition & Levenshtein-1 repair (100% offline client-side)
 *   3. Place search via edge-cached /api/search (Photon -> Nominatim failover) + offline landmark fallback
 */
async function runSearch(query) {
  const q = query.trim();
  if (!q || !codec) {
    clearSearch();
    return;
  }

  userInteracted = true;
  if (isMobileViewport()) searchInput.blur();

  clearBtn.classList.remove('hidden');
  resultsCard.classList.remove('hidden');
  searchDiagnostic.classList.add('hidden');
  searchDiagnostic.innerHTML = '';
  resultsList.innerHTML = '';
  clearSearchMarkers();

  const center = map.getCenter();
  const focus = { lat: center.lat, lon: center.lng };

  // 1. Direct coordinates
  const coord = tryParseLatLon(q);
  if (coord) {
    const addr = codec.encode(coord.lat, coord.lon);
    renderSearchResults('coordinates', 'Coordinates', [
      {
        kind: 'coordinates',
        title: `${coord.lat.toFixed(5)}, ${coord.lon.toFixed(5)}`,
        subtitle: 'Direct WGS84 coordinates',
        lat: coord.lat,
        lon: coord.lon,
        address: addr,
      },
    ], q);
    return;
  }

  // 2. Client-side Stage 5 4words phrase lookup (exact, transposed, or 1-char typo)
  const { explicit: isExplicitFourWord, cleaned: fourWordQuery } = extractExplicitFourWordInput(q);
  const parsed = parsePhrase(codec, fourWordQuery, focus);
  if (parsed.primary) {
    const modeLabel =
      parsed.status === 'exact'
        ? 'Exact 4words match'
        : parsed.status === 'repaired_spoken_articles'
          ? 'Spoken sentence match'
          : parsed.status === 'repaired_transposition'
            ? 'Repaired word order'
            : 'Closest speech/typo matches';
    const items = [parsed.primary, ...parsed.suggestions].map((addr, idx) => ({
      kind: 'phrase',
      title: formatDotPhrase(addr),
      subtitle:
        idx === 0 && parsed.status === 'exact'
          ? 'Exact 4words address'
          : addr.repairType === 'spoken_articles'
            ? 'Matched spoken sentence (articles ignored)'
            : addr.repairType?.includes('transposition')
              ? 'Auto-repaired word order'
              : addr.repairType === 'noun_swap'
                ? 'Swapped noun order'
                : addr.repairType?.startsWith('phonetic_')
                  ? '1-phoneme speech recovery'
                  : 'Fuzzy typo recovery',
      lat: addr.bbox.centerLat,
      lon: addr.bbox.centerLon,
      address: addr,
    }));
    renderSearchResults(parsed.status, modeLabel, items, fourWordQuery);
    return;
  }

  // If the user explicitly typed dotted 4words syntax (e.g. word.word.word.word or a 4words URL),
  // never fall through to external place geocoders — immediately explain why it isn't a grid!
  if (isExplicitFourWord) {
    const diagHtml = buildFourWordDiagnostic(fourWordQuery, { explicit: true });
    searchStatus.textContent = 'Not a mapped 4words grid';
    if (diagHtml) {
      searchDiagnostic.innerHTML = diagHtml;
      searchDiagnostic.classList.remove('hidden');
    }
    return;
  }

  // 3. Place search via edge-cached /api/search (Photon -> Nominatim failover)
  searchStatus.textContent = `Searching "${q}"…`;
  let rawPlaces = [];
  let degraded = false;

  try {
    const params = new URLSearchParams({ q, lat: center.lat.toFixed(1), lon: center.lng.toFixed(1) });
    const resp = await fetch(`/api/search?${params}`, { signal: AbortSignal.timeout(9000) });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    rawPlaces = Array.isArray(data.results) ? data.results : [];
    degraded = Boolean(data.degraded);
    if (data.fallbackUsed && !degraded && rawPlaces.length > 0) {
      showToast('Place search used backup provider', 2800);
    }
  } catch {
    degraded = true;
  }

  // Offline graceful degradation if both upstream geocoders are unreachable
  if (degraded && rawPlaces.length === 0) {
    rawPlaces = searchOfflineLandmarks(q);
    if (rawPlaces.length > 0) {
      showToast('Place search busy — showing offline landmark matches', 3500);
    }
  }

  if (rawPlaces.length === 0) {
    const diagHtml = buildFourWordDiagnostic(q);
    if (diagHtml) {
      searchStatus.textContent = 'Not a mapped 4words address';
      searchDiagnostic.innerHTML = diagHtml;
      searchDiagnostic.classList.remove('hidden');
    } else if (degraded) {
      searchStatus.textContent =
        'Place search is temporarily busy — 4words phrases, lat/lon & map tapping still work offline.';
    } else {
      searchStatus.textContent = `No results found for "${q}"`;
    }
    return;
  }

  // Encode EVERY place result locally in the browser (<1ms total!)
  const items = rawPlaces.map((p) => ({
    kind: 'place',
    title: p.title,
    subtitle: p.subtitle || '',
    lat: p.lat,
    lon: p.lon,
    address: codec.encode(p.lat, p.lon),
  }));

  const label = degraded
    ? `${items.length} offline landmark match${items.length === 1 ? '' : 'es'}`
    : `${items.length} place result${items.length === 1 ? '' : 's'}`;
  renderSearchResults('places', label, items, q);
}

function renderSearchResults(mode, statusLabel, items, originalQuery) {
  searchStatus.textContent = statusLabel;
  resultsList.innerHTML = '';

  items.forEach((item, idx) => {
    const addr = item.address;
    const dotPhrase = formatDotPhrase(addr);
    const pinEl = document.createElement('div');
    pinEl.className = 'search-pin';
    pinEl.title = `${item.title} — ${dotPhrase}`;

    const marker = new maplibregl.Marker({ element: pinEl })
      .setLngLat([item.lon, item.lat])
      .addTo(map);
    searchMarkers.push(marker);

    const li = document.createElement('li');
    li.className = 'result-item' + (idx === 0 ? ' active' : '');
    li.innerHTML = `
      <div class="result-top">
        <span class="result-title">${escapeHtml(item.title)}</span>
      </div>
      ${item.subtitle ? `<div class="result-subtitle">${escapeHtml(item.subtitle)}</div>` : ''}
      <div class="result-phrase">${escapeHtml(dotPhrase)}</div>
    `;

    const selectItem = (zoomTo = 19) => {
      document.querySelectorAll('.result-item.active').forEach((el) => el.classList.remove('active'));
      li.classList.add('active');
      if (isMobileViewport()) {
        resultsCard.classList.add('hidden');
        searchInput.blur();
      }
      const repairNote =
        mode === 'repaired_transposition'
          ? `Word order repaired from "${originalQuery}"`
          : mode === 'repaired_fuzzy'
            ? `Typo recovered from "${originalQuery}"`
            : null;
      showSelectedCell(addr, {
        caption: item.kind === 'place' ? `${item.title}${item.subtitle ? ' · ' + item.subtitle : ''}` : null,
        repairNote,
        pan: true,
        zoom: zoomTo,
      });
      if (activePopup) activePopup.remove();
      activePopup = new maplibregl.Popup({ offset: 14, closeButton: false })
        .setLngLat([item.lon, item.lat])
        .setHTML(
          `<div class="popup-title">${escapeHtml(item.title)}</div>` +
            `<div class="popup-phrase">${escapeHtml(dotPhrase)}</div>`
        )
        .addTo(map);
    };

    li.addEventListener('click', () => selectItem(19));
    pinEl.addEventListener('click', (e) => {
      e.stopPropagation();
      selectItem(Math.max(map.getZoom(), 18.2));
    });

    resultsList.appendChild(li);
  });

  // Auto-focus top result (and collapse dropdown on mobile when there's only 1 unambiguous match)
  if (isMobileViewport() && items.length === 1) {
    resultsCard.classList.add('hidden');
  }
  const first = items[0];
  const repairNote =
    mode === 'repaired_transposition'
      ? `Word order repaired from "${originalQuery}"`
      : mode === 'repaired_fuzzy'
        ? `Typo recovered from "${originalQuery}"`
        : null;
  showSelectedCell(first.address, {
    caption: first.kind === 'place' ? `${first.title}${first.subtitle ? ' · ' + first.subtitle : ''}` : null,
    repairNote,
    pan: true,
    zoom: 18.2,
  });
}

// Form & Controls
searchInput.addEventListener('input', () => {
  clearBtn.classList.toggle('hidden', !searchInput.value.trim());
});
searchInput.addEventListener('focus', () => {
  if (resultsList.children.length > 0) {
    resultsCard.classList.remove('hidden');
  }
});
clearBtn.addEventListener('click', clearSearch);
searchForm.addEventListener('submit', (e) => {
  e.preventDefault();
  runSearch(searchInput.value);
});

document.querySelectorAll('.pill-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (!codec) return;
    userInteracted = true;
    const tier = Number(btn.dataset.tier) || 1;
    const addr = codec.randomInTier(tier);
    clearSearch();
    showSelectedCell(addr, {
      caption: null,
      pan: true,
      zoom: 15,
    });
  });
});

// Mobile Layers FAB & Basemap Switcher
function closeLayerPopover() {
  layerSwitcher.classList.remove('open');
  layersFab.setAttribute('aria-expanded', 'false');
}

layersFab.addEventListener('click', (e) => {
  e.stopPropagation();
  const nextOpen = !layerSwitcher.classList.contains('open');
  layerSwitcher.classList.toggle('open', nextOpen);
  layersFab.setAttribute('aria-expanded', String(nextOpen));
});

document.querySelectorAll('.layer-btn').forEach((btn) => {
  btn.addEventListener('click', () => {
    if (!failoverMonitor) return;
    document.querySelectorAll('.layer-btn').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    failoverMonitor.setMode(btn.dataset.mode);
    closeLayerPopover();
  });
});

document.addEventListener('click', (e) => {
  if (
    layerSwitcher.classList.contains('open') &&
    !layerSwitcher.contains(e.target) &&
    !layersFab.contains(e.target)
  ) {
    closeLayerPopover();
  }
});

// Locate Me FAB
locateBtn.addEventListener('click', () => {
  userInteracted = true;
  closeLayerPopover();
  if (isMobileViewport()) resultsCard.classList.add('hidden');
  requestUserLocation({ isInitial: false });
});

// Mobile Native Bottom Sheet Tap & Swipe Gestures
sheetHandle.addEventListener('click', () => {
  setSheetCollapsed(!inspector.classList.contains('collapsed'));
});

phraseText.addEventListener('click', () => {
  if (isMobileViewport() && inspector.classList.contains('collapsed')) {
    setSheetCollapsed(false);
  }
});

let sheetTouchStartY = null;
inspector.addEventListener(
  'touchstart',
  (e) => {
    if (!isMobileViewport() || e.touches.length !== 1) return;
    sheetTouchStartY = e.touches[0].clientY;
  },
  { passive: true }
);
inspector.addEventListener(
  'touchend',
  (e) => {
    if (sheetTouchStartY === null || !isMobileViewport()) return;
    const dy = e.changedTouches[0].clientY - sheetTouchStartY;
    sheetTouchStartY = null;
    if (dy > 36) setSheetCollapsed(true);
    else if (dy < -36) setSheetCollapsed(false);
  },
  { passive: true }
);

// Copy, Directions, Native Share & Zoom 4m
copyBtn.addEventListener('click', async () => {
  if (!currentAddress) return;
  try {
    await navigator.clipboard.writeText(formatDotPhrase(currentAddress));
    copyBtn.textContent = 'Copied';
    setTimeout(() => (copyBtn.textContent = 'Copy'), 1200);
  } catch {
    copyBtn.textContent = 'Copy failed';
    setTimeout(() => (copyBtn.textContent = 'Copy'), 1200);
  }
});

shareBtn.addEventListener('click', async () => {
  if (!currentAddress || typeof navigator.share !== 'function') return;
  try {
    await navigator.share({
      title: '4words address',
      text: formatDotPhrase(currentAddress),
      url: window.location.href,
    });
  } catch (err) {
    if (err?.name !== 'AbortError') {
      showToast('Could not open share sheet');
    }
  }
});

zoomCellBtn.addEventListener('click', () => {
  if (!currentAddress?.bbox || !map) return;
  map.flyTo({
    center: [currentAddress.bbox.centerLon, currentAddress.bbox.centerLat],
    zoom: 20,
    padding: getFlyToPadding(),
    duration: 500,
  });
});

// ============================================================================
// Directions (Keyless OSM-DE / OSRM routing + 1-click Google Maps deep link)
// ============================================================================

function setDirStatus(message = '', { isError = false } = {}) {
  if (!message) {
    dirStatus.textContent = '';
    dirStatus.classList.add('hidden');
    dirStatus.classList.remove('error');
    return;
  }
  dirStatus.textContent = message;
  dirStatus.classList.toggle('error', isError);
  dirStatus.classList.remove('hidden');
}

function updateDirGmapsLink() {
  if (!dirDest) {
    dirSummary.classList.add('hidden');
    return;
  }
  const url = buildGoogleMapsUrl({ origin: dirOrigin, destination: dirDest, mode: dirMode });
  dirGmapsLink.href = url;
  dirGmapsLink.title = dirOrigin
    ? 'Open these directions in Google Maps'
    : 'Open directions from your current location in Google Maps';
  dirSummary.classList.remove('hidden');
}

function setDirFieldValue(which, endpoint) {
  const input = which === 'origin' ? dirOriginInput : dirDestInput;
  if (which === 'origin') dirOrigin = endpoint;
  else dirDest = endpoint;

  if (endpoint) {
    input.value = endpoint.label;
    input.dataset.resolvedText = endpoint.label;
  } else {
    input.value = '';
    delete input.dataset.resolvedText;
  }
  updateDirGmapsLink();
  refreshRouteSources();
}

function getFreshUserPosition(timeoutMs = 12000) {
  if (userPosition && Date.now() - userPosition.timestamp < 20000) {
    return Promise.resolve(userPosition);
  }
  if (!('geolocation' in navigator)) {
    return Promise.reject(new Error('Geolocation is not supported by this browser'));
  }
  return new Promise((resolve, reject) => {
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        userPosition = {
          lat: pos.coords.latitude,
          lon: pos.coords.longitude,
          accuracy: pos.coords.accuracy,
          timestamp: Date.now(),
        };
        locateBtn.classList.add('active');
        refreshUserLocationSources();
        startPassiveLocationWatch();
        resolve(userPosition);
      },
      (err) => {
        if (err?.code === 1) reject(new Error('Location access denied — type a start or tap the map'));
        else reject(new Error('Could not get GPS fix — type a start or tap the map'));
      },
      { enableHighAccuracy: true, timeout: timeoutMs, maximumAge: 15000 }
    );
  });
}

async function resolveEndpointInput(rawText) {
  const text = String(rawText || '').trim();
  if (!text) return null;

  // 1. Current GPS location keyword
  if (/^(?:my|current|your)\s+location$/i.test(text)) {
    const pos = await getFreshUserPosition();
    return { lat: pos.lat, lon: pos.lon, label: 'My location', isGps: true };
  }

  // 2. Direct lat, lon
  const coord = tryParseLatLon(text);
  if (coord) {
    const label = codec ? formatDotPhrase(codec.encode(coord.lat, coord.lon)) : `${coord.lat.toFixed(5)}, ${coord.lon.toFixed(5)}`;
    return { lat: coord.lat, lon: coord.lon, label };
  }

  // 3. Offline 4words phrase (full Stage 5 spoken/transposition/typo recovery)
  const center = map ? map.getCenter() : { lat: 51.5007, lng: -0.1246 };
  const focus = { lat: center.lat, lon: center.lng };
  const { explicit, cleaned } = extractExplicitFourWordInput(text);
  if (codec) {
    const parsed = parsePhrase(codec, cleaned, focus);
    if (parsed.primary) {
      return {
        lat: parsed.primary.bbox.centerLat,
        lon: parsed.primary.bbox.centerLon,
        label: formatDotPhrase(parsed.primary),
        address: parsed.primary,
      };
    }
    if (explicit) {
      throw new Error(`"${text}" is not a mapped 4words address`);
    }
  }

  // 4. Place lookup via /api/search with offline landmark fallback
  let matches = [];
  try {
    const params = new URLSearchParams({ q: text, lat: focus.lat.toFixed(1), lon: focus.lon.toFixed(1) });
    const resp = await fetch(`/api/search?${params}`, { signal: AbortSignal.timeout(8000) });
    if (resp.ok) {
      const data = await resp.json();
      if (Array.isArray(data.results)) matches = data.results;
    }
  } catch {
    // Fall back to offline landmarks below
  }
  if (matches.length === 0) {
    matches = searchOfflineLandmarks(text);
  }
  if (matches.length === 0) {
    throw new Error(`Could not find "${text}"`);
  }
  const top = matches[0];
  return {
    lat: Number(top.lat),
    lon: Number(top.lon),
    label: top.title || text,
  };
}

function fitMapToRoute(coords) {
  if (!map || !Array.isArray(coords) || coords.length < 2) return;
  let minLon = Infinity;
  let minLat = Infinity;
  let maxLon = -Infinity;
  let maxLat = -Infinity;
  for (const [lon, lat] of coords) {
    if (lon < minLon) minLon = lon;
    if (lon > maxLon) maxLon = lon;
    if (lat < minLat) minLat = lat;
    if (lat > maxLat) maxLat = lat;
  }
  if (!Number.isFinite(minLon)) return;

  let padding;
  if (isMobileViewport()) {
    const cardH = Math.ceil(directionsCard.getBoundingClientRect().height) || 180;
    const sheetH = inspector.classList.contains('hidden')
      ? 24
      : Math.ceil(inspector.getBoundingClientRect().height);
    padding = {
      top: Math.min(cardH + 24, Math.floor(window.innerHeight * 0.44)),
      bottom: Math.min(sheetH + 24, Math.floor(window.innerHeight * 0.3)),
      left: 34,
      right: 34,
    };
  } else {
    padding = {
      top: 64,
      bottom: 72,
      left: Math.min(430, Math.floor(window.innerWidth * 0.42)),
      right: 64,
    };
  }

  map.fitBounds(
    [
      [minLon, minLat],
      [maxLon, maxLat],
    ],
    { padding, maxZoom: 18, duration: 650 }
  );
}

function renderDirRoute(route) {
  dirRoute = route;
  refreshRouteSources();
  updateDirGmapsLink();

  dirEta.textContent = route.degraded ? `~${formatDuration(route.durationS)}` : formatDuration(route.durationS);
  dirDist.textContent = formatDistance(route.distanceM);
  dirProvider.textContent = route.degraded ? 'Direct line' : 'via OSM';
  dirMetrics.classList.remove('hidden');

  const steps = Array.isArray(route.steps) ? route.steps : [];
  dirStepsList.innerHTML = '';
  dirStepsList.classList.add('hidden');
  dirStepsToggle.setAttribute('aria-expanded', 'false');

  if (steps.length > 0 && !route.degraded) {
    dirStepsToggle.textContent = `Steps (${steps.length})`;
    dirStepsToggle.classList.remove('hidden');
    for (const s of steps) {
      const li = document.createElement('li');
      li.className = 'dir-step-item';
      li.innerHTML =
        `<span>${escapeHtml(s.instruction)}</span>` +
        (s.distanceM > 0 ? `<span class="dir-step-dist">${escapeHtml(formatDistance(s.distanceM))}</span>` : '');
      dirStepsList.appendChild(li);
    }
  } else {
    dirStepsToggle.classList.add('hidden');
  }

  if (route.degraded) {
    setDirStatus('No road route available — showing straight-line distance. Open in Google Maps for full navigation.');
  } else {
    setDirStatus('');
  }

  if (isMobileViewport()) setSheetCollapsed(true);
  fitMapToRoute(route.geometry?.coordinates);
}

async function computeAndRenderRoute() {
  if (!dirOrigin || !dirDest) {
    dirRoute = null;
    dirMetrics.classList.add('hidden');
    dirStepsToggle.classList.add('hidden');
    dirStepsList.classList.add('hidden');
    refreshRouteSources();
    updateDirGmapsLink();
    return;
  }

  if (dirAbort) dirAbort.abort();
  const controller = new AbortController();
  dirAbort = controller;
  const seq = ++dirRequestSeq;

  setDirStatus('Finding route…');
  dirMetrics.classList.add('hidden');
  dirStepsToggle.classList.add('hidden');
  dirStepsList.classList.add('hidden');
  updateDirGmapsLink();

  try {
    const params = new URLSearchParams({
      fromLat: dirOrigin.lat.toFixed(6),
      fromLon: dirOrigin.lon.toFixed(6),
      toLat: dirDest.lat.toFixed(6),
      toLon: dirDest.lon.toFixed(6),
      mode: dirMode,
    });
    const resp = await fetch(`/api/route?${params}`, { signal: controller.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    if (seq !== dirRequestSeq) return;
    renderDirRoute(data);
  } catch (err) {
    if (err?.name === 'AbortError' || seq !== dirRequestSeq) return;
    // Offline straight-line fallback directly in browser
    const distanceM = Math.round(haversineMeters(dirOrigin.lat, dirOrigin.lon, dirDest.lat, dirDest.lon));
    const speedMs = dirMode === 'walking' ? 1.35 : dirMode === 'cycling' ? 4.2 : 14.0;
    renderDirRoute({
      provider: 'straight-line',
      mode: dirMode,
      degraded: true,
      distanceM,
      durationS: Math.round(distanceM / speedMs),
      geometry: {
        type: 'LineString',
        coordinates: [
          [dirOrigin.lon, dirOrigin.lat],
          [dirDest.lon, dirDest.lat],
        ],
      },
      steps: [],
    });
  }
}

function openDirections({ destAddress = null } = {}) {
  userInteracted = true;
  directionsOpen = true;
  closeLayerPopover();
  clearSearchMarkers();
  resultsCard.classList.add('hidden');
  searchForm.classList.add('hidden');
  directionsCard.classList.remove('hidden');
  document.body.classList.add('directions-open');

  if (destAddress?.bbox) {
    setDirFieldValue('dest', {
      lat: destAddress.bbox.centerLat,
      lon: destAddress.bbox.centerLon,
      label: formatDotPhrase(destAddress),
      address: destAddress,
    });
  }

  // Auto-fill origin with live GPS if we already have it
  if (!dirOrigin && userPosition) {
    setDirFieldValue('origin', {
      lat: userPosition.lat,
      lon: userPosition.lon,
      label: 'My location',
      isGps: true,
    });
  }

  if (dirOrigin && dirDest) {
    computeAndRenderRoute();
  } else if (dirDest) {
    dirMetrics.classList.add('hidden');
    dirStepsToggle.classList.add('hidden');
    dirStepsList.classList.add('hidden');
    setDirStatus('Tap GPS, type a start, or click the map — or open directly in Google Maps.');
    dirOriginInput.focus();
  } else {
    setDirStatus('Enter a start and destination (4words, place, or tap map).');
    dirDestInput.focus();
  }
}

function closeDirections() {
  if (dirAbort) {
    dirAbort.abort();
    dirAbort = null;
  }
  dirRequestSeq++;
  directionsOpen = false;
  dirActiveField = null;
  dirRoute = null;
  dirOrigin = null;
  dirDest = null;
  dirOriginInput.value = '';
  dirDestInput.value = '';
  delete dirOriginInput.dataset.resolvedText;
  delete dirDestInput.dataset.resolvedText;
  dirMetrics.classList.add('hidden');
  dirStepsToggle.classList.add('hidden');
  dirStepsList.classList.add('hidden');
  dirSummary.classList.add('hidden');
  setDirStatus('');

  directionsCard.classList.add('hidden');
  searchForm.classList.remove('hidden');
  document.body.classList.remove('directions-open');
  refreshRouteSources();
}

directionsBtn.addEventListener('click', () => {
  openDirections({ destAddress: currentAddress });
});

openDirBarBtn.addEventListener('click', () => {
  openDirections({ destAddress: currentAddress });
});

dirCloseBtn.addEventListener('click', closeDirections);

dirOriginInput.addEventListener('focus', () => {
  dirActiveField = 'origin';
});
dirDestInput.addEventListener('focus', () => {
  dirActiveField = 'dest';
});
dirOriginInput.addEventListener('input', () => {
  if (!dirOriginInput.value.trim() && dirOrigin) {
    dirOrigin = null;
    delete dirOriginInput.dataset.resolvedText;
    dirRoute = null;
    dirMetrics.classList.add('hidden');
    dirStepsToggle.classList.add('hidden');
    dirStepsList.classList.add('hidden');
    refreshRouteSources();
    updateDirGmapsLink();
  }
});
dirDestInput.addEventListener('input', () => {
  if (!dirDestInput.value.trim() && dirDest) {
    dirDest = null;
    delete dirDestInput.dataset.resolvedText;
    dirRoute = null;
    dirMetrics.classList.add('hidden');
    dirStepsToggle.classList.add('hidden');
    dirStepsList.classList.add('hidden');
    refreshRouteSources();
    updateDirGmapsLink();
  }
});

dirModeBtns.forEach((btn) => {
  btn.addEventListener('click', () => {
    const next = btn.dataset.dirMode;
    if (!next || next === dirMode) return;
    dirMode = next;
    dirModeBtns.forEach((b) => {
      const active = b.dataset.dirMode === dirMode;
      b.classList.toggle('active', active);
      b.setAttribute('aria-pressed', String(active));
    });
    updateDirGmapsLink();
    if (dirOrigin && dirDest) {
      computeAndRenderRoute();
    }
  });
});

dirUseGpsBtn.addEventListener('click', async () => {
  setDirStatus('Getting your location…');
  try {
    const pos = await getFreshUserPosition();
    setDirFieldValue('origin', { lat: pos.lat, lon: pos.lon, label: 'My location', isGps: true });
    dirActiveField = null;
    if (dirDest) {
      computeAndRenderRoute();
    } else {
      setDirStatus('Now enter a destination or tap the map.');
      dirDestInput.focus();
    }
  } catch (err) {
    setDirStatus(err.message, { isError: true });
  }
});

dirSwapBtn.addEventListener('click', () => {
  const prevOrigin = dirOrigin;
  const prevDest = dirDest;
  const prevOriginText = dirOriginInput.value;
  const prevDestText = dirDestInput.value;
  const prevOriginResolved = dirOriginInput.dataset.resolvedText;
  const prevDestResolved = dirDestInput.dataset.resolvedText;

  dirOrigin = prevDest;
  dirDest = prevOrigin;
  dirOriginInput.value = prevDestText;
  dirDestInput.value = prevOriginText;
  if (prevDestResolved !== undefined) dirOriginInput.dataset.resolvedText = prevDestResolved;
  else delete dirOriginInput.dataset.resolvedText;
  if (prevOriginResolved !== undefined) dirDestInput.dataset.resolvedText = prevOriginResolved;
  else delete dirDestInput.dataset.resolvedText;

  refreshRouteSources();
  updateDirGmapsLink();
  if (dirOrigin && dirDest) {
    computeAndRenderRoute();
  }
});

dirStepsToggle.addEventListener('click', () => {
  const willOpen = dirStepsList.classList.contains('hidden');
  dirStepsList.classList.toggle('hidden', !willOpen);
  dirStepsToggle.setAttribute('aria-expanded', String(willOpen));
});

directionsForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  if (isMobileViewport()) {
    dirOriginInput.blur();
    dirDestInput.blur();
  }
  dirActiveField = null;

  const originText = dirOriginInput.value.trim();
  const destText = dirDestInput.value.trim();

  if (!destText) {
    setDirStatus('Please enter a destination or tap the map.', { isError: true });
    dirDestInput.focus();
    return;
  }

  setDirStatus('Resolving locations…');
  try {
    if (!dirDest || dirDestInput.dataset.resolvedText !== destText) {
      const resolvedDest = await resolveEndpointInput(destText);
      setDirFieldValue('dest', resolvedDest);
    }
    if (originText) {
      if (!dirOrigin || dirOriginInput.dataset.resolvedText !== originText) {
        const resolvedOrigin = await resolveEndpointInput(originText);
        setDirFieldValue('origin', resolvedOrigin);
      }
    } else {
      setDirFieldValue('origin', null);
    }
  } catch (err) {
    setDirStatus(err.message, { isError: true });
    return;
  }

  if (dirOrigin && dirDest) {
    computeAndRenderRoute();
  } else if (dirDest) {
    setDirStatus('Enter a start point to preview route here — or open directly in Google Maps.');
    updateDirGmapsLink();
  }
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    if (!iconModal.classList.contains('hidden')) {
      iconModal.classList.add('hidden');
      return;
    }
    if (directionsOpen) {
      closeDirections();
    }
  }
});

// Opt-in iconic cartoon scene generator (never auto-invoked on place load; appears to the right on click)
async function fetchExperimentalIcon(addr, variant = 0) {
  if (!addr?.phrase) return;
  const key = iconCacheKey(addr, variant);
  const cached = iconCache.get(key);
  if (cached) {
    applyIconEntry(cached, addr);
    return;
  }

  if (iconAbort) iconAbort.abort();
  const controller = new AbortController();
  iconAbort = controller;

  const hadPrevious = Boolean(currentIconEntry && !sceneIcon.classList.contains('hidden'));
  illustrateBtn.classList.add('hidden');
  illustrateBtn.disabled = true;
  iconFrame.classList.remove('hidden');
  iconFrame.classList.add('loading');
  if (!hadPrevious) sceneIcon.classList.add('hidden');
  iconLoader.classList.remove('hidden');
  if (hadPrevious) {
    iconRegen.classList.remove('hidden');
    iconRegen.disabled = true;
    iconRegenLabel.textContent = 'Drawing…';
  } else {
    iconRegen.classList.add('hidden');
  }
  if (!iconModal.classList.contains('hidden')) {
    modalLoader.classList.remove('hidden');
    modalRegenBtn.disabled = true;
  }
  requestAnimationFrame(syncSheetHeightVar);

  try {
    const t = addr.template || 1;
    const resp = await fetch(
      `/api/illustrate?phrase=${encodeURIComponent(addr.phrase)}&t=${t}&v=${variant}`,
      { signal: controller.signal }
    );
    if (!resp.ok) {
      let msg = `HTTP ${resp.status}`;
      try {
        const errData = await resp.json();
        if (errData?.retryAfterSec) {
          msg = `Cartoon generators are busy — try again in ~${errData.retryAfterSec}s`;
        } else if (errData?.error) {
          msg = errData.error;
        }
      } catch {
        // Non-JSON error
      }
      throw new Error(msg);
    }
    const blob = await resp.blob();
    if (controller.signal.aborted) return;

    const entry = {
      blobUrl: URL.createObjectURL(blob),
      provider: resp.headers.get('x-icon-provider') || '',
      mime: blob.type || resp.headers.get('content-type') || 'image/webp',
    };
    setIconCacheEntry(key, entry);
    applyIconEntry(entry, addr);
  } catch (err) {
    if (err.name === 'AbortError') return;
    iconFrame.classList.remove('loading');
    iconLoader.classList.add('hidden');
    modalLoader.classList.add('hidden');
    modalRegenBtn.disabled = false;
    illustrateBtn.disabled = false;
    if (hadPrevious && currentIconEntry) {
      // Preserve the existing cartoon if a redraw failed
      sceneIcon.classList.remove('hidden');
      iconRegen.classList.remove('hidden');
      iconRegen.disabled = false;
      iconRegenLabel.textContent = 'Redraw';
    } else {
      iconFrame.classList.add('hidden');
      iconRegen.classList.add('hidden');
      illustrateBtn.classList.remove('hidden');
      illustrateLabel.textContent = 'Retry';
    }
    showToast(err.message || 'Free cartoon service is temporarily busy — tap Retry.', 4200);
    requestAnimationFrame(syncSheetHeightVar);
  }
}

illustrateBtn.addEventListener('click', () => {
  if (!currentAddress) return;
  fetchExperimentalIcon(currentAddress, currentIconVariant);
});
iconRegen.addEventListener('click', (e) => {
  e.stopPropagation();
  if (!currentAddress) return;
  currentIconVariant = (currentIconVariant + 1) % 20;
  fetchExperimentalIcon(currentAddress, currentIconVariant);
});
function activateIconFrame() {
  if (!currentIconEntry || sceneIcon.classList.contains('hidden') || !currentAddress) return;
  syncModalIcon(currentIconEntry, currentAddress);
  iconModal.classList.remove('hidden');
}
iconFrame.addEventListener('click', activateIconFrame);
iconFrame.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    activateIconFrame();
  }
});
iconModalCard.addEventListener('click', (e) => e.stopPropagation());
iconModal.addEventListener('click', () => iconModal.classList.add('hidden'));
modalCloseBtn.addEventListener('click', () => iconModal.classList.add('hidden'));
modalRegenBtn.addEventListener('click', () => {
  if (!currentAddress) return;
  currentIconVariant = (currentIconVariant + 1) % 20;
  fetchExperimentalIcon(currentAddress, currentIconVariant);
});

// Bootstrap: mount map IMMEDIATELY while codec loads in parallel + request current location on first open
async function init() {
  inspector.classList.remove('hidden');
  syncSheetHeightVar();

  const chain = getMapProviderChain();

  // Start loading the ~140 KB offline codec immediately in parallel with map tiles
  const codecPromise = loadClientCodec();

  map = new maplibregl.Map({
    container: 'map',
    style: chain[0].style,
    center: [-0.1246254, 51.5007292],
    zoom: 18,
    maxZoom: 21,
    attributionControl: false,
  });

  map.addControl(
    new maplibregl.AttributionControl({ compact: true }),
    isMobileViewport() ? 'bottom-left' : 'bottom-right'
  );
  map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'bottom-right');

  // Observe MapLibre bottom-right controls (+/-/attribution) so the Locate FAB never overlaps them
  const brCtrlEl = document.querySelector('.maplibregl-ctrl-bottom-right');
  if (brCtrlEl) {
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(syncBottomRightControlsVar).observe(brCtrlEl);
    }
    requestAnimationFrame(syncBottomRightControlsVar);
  }

  let styleReady = false;
  failoverMonitor = createFailoverMonitor({
    chain,
    initialIndex: 0,
    onSwitch(provider, info) {
      gridBufferBounds = null;
      gridVisible = false;
      map.setStyle(provider.style);
      if (info?.reason) showToast(info.reason, 4000);
    },
  });

  // Startup watchdog: if primary vector style fails to load within 5s, escalate automatically
  const startupWatchdog = setTimeout(() => {
    if (!styleReady) {
      for (let i = 0; i < 4; i++) failoverMonitor.recordError();
    }
  }, 5000);

  map.on('style.load', () => {
    styleReady = true;
    clearTimeout(startupWatchdog);
    ensureOverlayLayers();
    refreshGridSource(true);
    refreshSelectedSources();
    refreshRouteSources();
    refreshUserLocationSources();
  });

  map.on('load', () => {
    ensureOverlayLayers();
    refreshGridSource(true);
    refreshSelectedSources();
    refreshRouteSources();
    refreshUserLocationSources();
  });

  // Smooth rAF-throttled buffer check during pan/zoom (only uploads when nearing 1.8x buffer edge!)
  map.on('move', scheduleGridCheck);
  map.on('zoom', scheduleGridCheck);
  map.on('moveend', () => refreshGridSource(false));
  map.on('zoomend', () => refreshGridSource(false));

  map.on('error', (e) => {
    if (e?.error?.status >= 400 || e?.sourceId || !styleReady) {
      failoverMonitor.recordError();
    }
  });

  map.on('click', (e) => {
    if (!codec) return;
    userInteracted = true;
    closeLayerPopover();
    if (isMobileViewport()) {
      resultsCard.classList.add('hidden');
      searchInput.blur();
    }
    const addr = codec.encode(e.lngLat.lat, e.lngLat.lng);

    if (directionsOpen && (dirActiveField === 'origin' || dirActiveField === 'dest' || !dirOrigin || !dirDest)) {
      const targetField = dirActiveField || (!dirOrigin ? 'origin' : 'dest');
      setDirFieldValue(targetField, {
        lat: addr.bbox.centerLat,
        lon: addr.bbox.centerLon,
        label: formatDotPhrase(addr),
        address: addr,
      });
      dirActiveField = null;
      showSelectedCell(addr, { pan: false, expandSheet: !isMobileViewport() });
      if (dirOrigin && dirDest) {
        computeAndRenderRoute();
      } else {
        setDirStatus(targetField === 'origin' ? 'Now enter a destination or tap the map.' : 'Now pick a start point or open in Google Maps.');
      }
      return;
    }

    showSelectedCell(addr, { pan: false });
  });

  // Codec finishes in ~50-120ms; hydrate initial selection immediately
  codec = await codecPromise;
  let pathSlug = '';
  try {
    pathSlug = decodeURIComponent(window.location.pathname).replace(/^\/+|\/+$/g, '');
  } catch {
    pathSlug = window.location.pathname.replace(/^\/+|\/+$/g, '');
  }
  const legacyHash = decodeURIComponent(window.location.hash.replace(/^#/, '').trim());
  const urlSlug = pathSlug || legacyHash;

  if (urlSlug) {
    const parsed = parsePhrase(codec, urlSlug);
    if (parsed.primary) {
      showSelectedCell(parsed.primary, { pan: true, zoom: 18.2 });
      return;
    }
    // If someone opened an unmapped dotted 4words URL directly, show the clear diagnostic
    const { explicit } = extractExplicitFourWordInput(urlSlug);
    if (explicit) {
      const bigBen = codec.encode(51.5007292, -0.1246254);
      showSelectedCell(bigBen, { caption: 'Big Ben · Westminster, London', pan: false });
      searchInput.value = urlSlug;
      clearBtn.classList.remove('hidden');
      resultsCard.classList.remove('hidden');
      searchStatus.textContent = 'Not a mapped 4words grid';
      const diagHtml = buildFourWordDiagnostic(urlSlug, { explicit: true });
      if (diagHtml) {
        searchDiagnostic.innerHTML = diagHtml;
        searchDiagnostic.classList.remove('hidden');
      }
      return;
    }
  }

  // Show instant fallback (Big Ben) so the map is never blank, then smoothly center on
  // the user's actual GPS location as soon as the browser grants permission.
  const bigBen = codec.encode(51.5007292, -0.1246254);
  showSelectedCell(bigBen, {
    caption: 'Big Ben · Westminster, London',
    pan: false,
  });

  requestUserLocation({ isInitial: true });
}

init();
