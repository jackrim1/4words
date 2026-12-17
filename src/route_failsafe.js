/**
 * Keyless Failsafe Directions / Routing Helper (Zero External Dependencies)
 *
 * Shared by local Node server (`server.js`), browser helpers, and unit tests.
 * Mirrors Cloudflare Pages Function (`functions/api/route.js`).
 *
 * Provider chain (100% free, keyless OpenStreetMap routing):
 *   1. FOSSGIS OSM-DE dedicated OSRM profiles (routed-car / routed-foot / routed-bike)
 *   2. Project OSRM public demo server (router.project-osrm.org)
 *   3. Graceful straight-line fallback (Haversine distance + GeoJSON line) if offline/unroutable
 */

import { haversineMeters } from './core/grid.js';

const OSM_DE_TIMEOUT_MS = 5500;
const OSRM_DEMO_TIMEOUT_MS = 5500;

export const VALID_MODES = new Set(['driving', 'walking', 'cycling']);

export function normalizeMode(mode) {
  const m = String(mode || 'driving').toLowerCase().trim();
  if (m === 'foot' || m === 'walk' || m === 'walking') return 'walking';
  if (m === 'bike' || m === 'bicycle' || m === 'bicycling' || m === 'cycling') return 'cycling';
  return 'driving';
}

/**
 * Build an official one-click Google Maps Directions deep link.
 * Works across desktop web, iOS Google Maps app, and Android Google Maps app.
 */
export function buildGoogleMapsDirectionsUrl({ origin = null, destination, mode = 'driving' }) {
  if (!destination || !Number.isFinite(destination.lat) || !Number.isFinite(destination.lon)) {
    return null;
  }
  const norm = normalizeMode(mode);
  const gMode = norm === 'cycling' ? 'bicycling' : norm;
  const params = new URLSearchParams({
    api: '1',
    destination: `${Number(destination.lat).toFixed(6)},${Number(destination.lon).toFixed(6)}`,
    travelmode: gMode,
  });
  if (origin && Number.isFinite(origin.lat) && Number.isFinite(origin.lon)) {
    params.set('origin', `${Number(origin.lat).toFixed(6)},${Number(origin.lon).toFixed(6)}`);
  }
  return `https://www.google.com/maps/dir/?${params.toString()}`;
}

export function formatOsrmStep(step) {
  const m = step?.maneuver || {};
  const type = m.type || 'continue';
  const mod = m.modifier ? m.modifier.replace(/_/g, ' ') : '';
  const name = step?.name ? String(step.name).trim() : '';
  const onto = name ? ` onto ${name}` : '';
  const on = name ? ` on ${name}` : '';

  let instruction;
  if (type === 'depart') {
    instruction = mod ? `Head ${mod}${on}` : `Start${on}`;
  } else if (type === 'arrive') {
    instruction = mod ? `Arrive at destination (${mod})` : 'Arrive at destination';
  } else if (type === 'roundabout' || type === 'rotary') {
    const exit = m.exit ? `take exit ${m.exit}` : 'exit';
    instruction = `At roundabout, ${exit}${onto}`;
  } else if (type === 'turn' || type === 'end of road') {
    instruction = mod ? `Turn ${mod}${onto}` : `Turn${onto}`;
  } else if (type === 'new name' || type === 'continue') {
    instruction = name ? `Continue onto ${name}` : 'Continue straight';
  } else if (type === 'merge') {
    instruction = mod ? `Merge ${mod}${onto}` : `Merge${onto}`;
  } else if (type === 'fork') {
    instruction = mod ? `Keep ${mod} at fork${onto}` : `Keep going at fork${onto}`;
  } else if (type === 'off ramp' || type === 'on ramp') {
    instruction = `Take ramp${mod ? ` ${mod}` : ''}${onto}`;
  } else {
    instruction = mod ? `${type[0].toUpperCase()}${type.slice(1)} ${mod}${onto}` : `Continue${on}`;
  }

  return {
    instruction,
    distanceM: Math.round(Number(step?.distance) || 0),
    durationS: Math.round(Number(step?.duration) || 0),
    type,
    modifier: mod || null,
  };
}

export function normalizeOsrmRoute(data, mode) {
  const route = Array.isArray(data?.routes) ? data.routes[0] : null;
  const coords = route?.geometry?.coordinates;
  if (!route || !Array.isArray(coords) || coords.length < 2) {
    throw new Error('OSRM returned no route');
  }
  const rawSteps = Array.isArray(route.legs) ? route.legs.flatMap((leg) => leg.steps || []) : [];
  const steps = rawSteps.map(formatOsrmStep).filter((s, idx, arr) => {
    // Drop redundant 0m continue steps except depart/arrive
    return s.distanceM > 0 || s.type === 'depart' || s.type === 'arrive' || idx === arr.length - 1;
  });
  return {
    mode: normalizeMode(mode),
    distanceM: Math.round(Number(route.distance) || 0),
    durationS: Math.round(Number(route.duration) || 0),
    geometry: {
      type: 'LineString',
      coordinates: coords,
    },
    steps,
  };
}

function buildOsmDeUrl(from, to, mode) {
  const m = normalizeMode(mode);
  const service = m === 'walking' ? 'routed-foot' : m === 'cycling' ? 'routed-bike' : 'routed-car';
  const profile = m === 'walking' ? 'foot' : m === 'cycling' ? 'bike' : 'driving';
  return (
    `https://routing.openstreetmap.de/${service}/route/v1/${profile}/` +
    `${from.lon.toFixed(6)},${from.lat.toFixed(6)};${to.lon.toFixed(6)},${to.lat.toFixed(6)}` +
    `?overview=full&geometries=geojson&steps=true`
  );
}

function buildOsrmDemoUrl(from, to, mode) {
  const m = normalizeMode(mode);
  const profile = m === 'walking' ? 'foot' : m === 'cycling' ? 'cycling' : 'driving';
  return (
    `https://router.project-osrm.org/route/v1/${profile}/` +
    `${from.lon.toFixed(6)},${from.lat.toFixed(6)};${to.lon.toFixed(6)},${to.lat.toFixed(6)}` +
    `?overview=full&geometries=geojson&steps=true`
  );
}

function buildStraightLineFallback(from, to, mode) {
  const m = normalizeMode(mode);
  const distanceM = Math.round(haversineMeters(from.lat, from.lon, to.lat, to.lon));
  // Rough speed estimates for fallback ETA: 1.35 m/s walking, 4.2 m/s cycling, 14 m/s driving
  const speedMs = m === 'walking' ? 1.35 : m === 'cycling' ? 4.2 : 14.0;
  return {
    provider: 'straight-line',
    mode: m,
    fallbackUsed: true,
    degraded: true,
    distanceM,
    durationS: Math.round(distanceM / speedMs),
    geometry: {
      type: 'LineString',
      coordinates: [
        [from.lon, from.lat],
        [to.lon, to.lat],
      ],
    },
    steps: [
      {
        instruction: 'Direct straight-line distance (no road route found — open in Google Maps for turn-by-turn)',
        distanceM,
        durationS: Math.round(distanceM / speedMs),
        type: 'depart',
        modifier: null,
      },
    ],
  };
}

/**
 * Route from `from` { lat, lon } to `to` { lat, lon } with automatic OSM-DE -> OSRM Demo -> Straight-line failover.
 */
export async function failsafeRoute(from, to, mode = 'driving', { fetchImpl = fetch } = {}) {
  const norm = normalizeMode(mode);
  const headers = {
    'User-Agent': '4words.app/0.2-alpha (+https://4words.foundation)',
    Accept: 'application/json',
  };

  // 1. Primary: FOSSGIS OSM-DE dedicated per-mode OSRM servers
  try {
    const resp = await fetchImpl(buildOsmDeUrl(from, to, norm), {
      headers,
      signal: AbortSignal.timeout(OSM_DE_TIMEOUT_MS),
    });
    if (!resp.ok) throw new Error(`OSM-DE HTTP ${resp.status}`);
    const data = await resp.json();
    const parsed = normalizeOsrmRoute(data, norm);
    return { provider: 'osm-de', fallbackUsed: false, degraded: false, ...parsed };
  } catch {
    // Fall through to Project OSRM demo
  }

  // 2. Fallback: Project OSRM public demo
  try {
    const resp = await fetchImpl(buildOsrmDemoUrl(from, to, norm), {
      headers,
      signal: AbortSignal.timeout(OSRM_DEMO_TIMEOUT_MS),
    });
    if (!resp.ok) throw new Error(`OSRM HTTP ${resp.status}`);
    const data = await resp.json();
    const parsed = normalizeOsrmRoute(data, norm);
    return { provider: 'osrm-demo', fallbackUsed: true, degraded: false, ...parsed };
  } catch {
    // 3. Graceful straight-line fallback
    return buildStraightLineFallback(from, to, norm);
  }
}
