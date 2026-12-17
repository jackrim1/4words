/**
 * Cloudflare Pages Function:
 *   GET /api/route?fromLat=...&fromLon=...&toLat=...&toLon=...&mode=driving|walking|cycling
 *
 * Keyless free OpenStreetMap routing with Cloudflare Edge Cache + automatic failover:
 *   1. Edge Cache (caches.default): 1h TTL on 4-decimal (~11m) rounded coordinates + mode
 *   2. Primary: FOSSGIS OSM-DE dedicated OSRM profiles (routed-car / routed-foot / routed-bike)
 *   3. Fallback: Project OSRM demo (router.project-osrm.org)
 *   4. Graceful degradation: returns straight-line Haversine fallback with HTTP 200 so the UI never errors.
 */

const OSM_DE_TIMEOUT_MS = 5500;
const OSRM_DEMO_TIMEOUT_MS = 5500;

function normalizeMode(mode) {
  const m = String(mode || 'driving').toLowerCase().trim();
  if (m === 'foot' || m === 'walk' || m === 'walking') return 'walking';
  if (m === 'bike' || m === 'bicycle' || m === 'bicycling' || m === 'cycling') return 'cycling';
  return 'driving';
}

function haversineMeters(lat1, lon1, lat2, lon2) {
  const R = 6371008.8;
  const toRad = Math.PI / 180;
  const dLat = (lat2 - lat1) * toRad;
  const dLon = (lon2 - lon1) * toRad;
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(lat1 * toRad) * Math.cos(lat2 * toRad) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

function formatOsrmStep(step) {
  const m = step?.maneuver || {};
  const type = m.type || 'continue';
  const mod = m.modifier ? m.modifier.replace(/_/g, ' ') : '';
  const name = step?.name ? String(step.name).trim() : '';
  const onto = name ? ` onto ${name}` : '';
  const on = name ? ` on ${name}` : '';

  let instruction;
  if (type === 'depart') instruction = mod ? `Head ${mod}${on}` : `Start${on}`;
  else if (type === 'arrive') instruction = mod ? `Arrive at destination (${mod})` : 'Arrive at destination';
  else if (type === 'roundabout' || type === 'rotary') instruction = `At roundabout, ${m.exit ? `take exit ${m.exit}` : 'exit'}${onto}`;
  else if (type === 'turn' || type === 'end of road') instruction = mod ? `Turn ${mod}${onto}` : `Turn${onto}`;
  else if (type === 'new name' || type === 'continue') instruction = name ? `Continue onto ${name}` : 'Continue straight';
  else if (type === 'merge') instruction = mod ? `Merge ${mod}${onto}` : `Merge${onto}`;
  else if (type === 'fork') instruction = mod ? `Keep ${mod} at fork${onto}` : `Keep going at fork${onto}`;
  else if (type === 'off ramp' || type === 'on ramp') instruction = `Take ramp${mod ? ` ${mod}` : ''}${onto}`;
  else instruction = mod ? `${type[0].toUpperCase()}${type.slice(1)} ${mod}${onto}` : `Continue${on}`;

  return {
    instruction,
    distanceM: Math.round(Number(step?.distance) || 0),
    durationS: Math.round(Number(step?.duration) || 0),
    type,
    modifier: mod || null,
  };
}

function normalizeOsrmRoute(data, mode) {
  const route = Array.isArray(data?.routes) ? data.routes[0] : null;
  const coords = route?.geometry?.coordinates;
  if (!route || !Array.isArray(coords) || coords.length < 2) {
    throw new Error('OSRM returned no route');
  }
  const rawSteps = Array.isArray(route.legs) ? route.legs.flatMap((leg) => leg.steps || []) : [];
  const steps = rawSteps.map(formatOsrmStep).filter((s, idx, arr) => {
    return s.distanceM > 0 || s.type === 'depart' || s.type === 'arrive' || idx === arr.length - 1;
  });
  return {
    mode,
    distanceM: Math.round(Number(route.distance) || 0),
    durationS: Math.round(Number(route.duration) || 0),
    geometry: { type: 'LineString', coordinates: coords },
    steps,
  };
}

function parseCoordParam(raw, min, max) {
  if (raw === null || raw === '') return null;
  const n = Number(raw);
  if (!Number.isFinite(n) || n < min || n > max) return null;
  return n;
}

export async function onRequestGet(context) {
  const reqUrl = new URL(context.request.url);
  const fromLat = parseCoordParam(reqUrl.searchParams.get('fromLat'), -90, 90);
  const fromLon = parseCoordParam(reqUrl.searchParams.get('fromLon'), -180, 180);
  const toLat = parseCoordParam(reqUrl.searchParams.get('toLat'), -90, 90);
  const toLon = parseCoordParam(reqUrl.searchParams.get('toLon'), -180, 180);
  const mode = normalizeMode(reqUrl.searchParams.get('mode'));

  if (fromLat === null || fromLon === null || toLat === null || toLon === null) {
    return new Response(JSON.stringify({ error: 'Invalid fromLat/fromLon/toLat/toLon parameters' }), {
      status: 400,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }

  const cacheUrl = new URL(reqUrl.origin + '/api/route');
  cacheUrl.searchParams.set('fromLat', fromLat.toFixed(4));
  cacheUrl.searchParams.set('fromLon', fromLon.toFixed(4));
  cacheUrl.searchParams.set('toLat', toLat.toFixed(4));
  cacheUrl.searchParams.set('toLon', toLon.toFixed(4));
  cacheUrl.searchParams.set('mode', mode);
  const cacheKey = new Request(cacheUrl.toString(), { method: 'GET' });
  const cache = typeof caches !== 'undefined' ? caches.default : null;

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const hit = new Response(cached.body, cached);
      hit.headers.set('X-Route-Cache', 'HIT');
      return hit;
    }
  }

  const headers = {
    'User-Agent': '4words.app/0.2-alpha (+https://4words.foundation)',
    Accept: 'application/json',
  };

  let payload = null;
  const service = mode === 'walking' ? 'routed-foot' : mode === 'cycling' ? 'routed-bike' : 'routed-car';
  const profileDe = mode === 'walking' ? 'foot' : mode === 'cycling' ? 'bike' : 'driving';
  const profileDemo = mode === 'walking' ? 'foot' : mode === 'cycling' ? 'cycling' : 'driving';
  const coordsPart = `${fromLon.toFixed(6)},${fromLat.toFixed(6)};${toLon.toFixed(6)},${toLat.toFixed(6)}`;

  try {
    const resp = await fetch(
      `https://routing.openstreetmap.de/${service}/route/v1/${profileDe}/${coordsPart}?overview=full&geometries=geojson&steps=true`,
      { headers, signal: AbortSignal.timeout(OSM_DE_TIMEOUT_MS) }
    );
    if (!resp.ok) throw new Error(`OSM-DE HTTP ${resp.status}`);
    payload = { provider: 'osm-de', fallbackUsed: false, degraded: false, ...normalizeOsrmRoute(await resp.json(), mode) };
  } catch {
    try {
      const resp = await fetch(
        `https://router.project-osrm.org/route/v1/${profileDemo}/${coordsPart}?overview=full&geometries=geojson&steps=true`,
        { headers, signal: AbortSignal.timeout(OSRM_DEMO_TIMEOUT_MS) }
      );
      if (!resp.ok) throw new Error(`OSRM HTTP ${resp.status}`);
      payload = { provider: 'osrm-demo', fallbackUsed: true, degraded: false, ...normalizeOsrmRoute(await resp.json(), mode) };
    } catch {
      const distanceM = Math.round(haversineMeters(fromLat, fromLon, toLat, toLon));
      const speedMs = mode === 'walking' ? 1.35 : mode === 'cycling' ? 4.2 : 14.0;
      payload = {
        provider: 'straight-line',
        mode,
        fallbackUsed: true,
        degraded: true,
        distanceM,
        durationS: Math.round(distanceM / speedMs),
        geometry: { type: 'LineString', coordinates: [[fromLon, fromLat], [toLon, toLat]] },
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
  }

  const ttl = payload.degraded ? 30 : 3600;
  const response = new Response(JSON.stringify(payload), {
    status: 200,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': `public, max-age=${ttl}, stale-while-revalidate=86400`,
      'X-Route-Provider': payload.provider,
      'X-Route-Cache': 'MISS',
    },
  });

  if (cache && !payload.degraded) {
    context.waitUntil(cache.put(cacheKey, response.clone()));
  }
  return response;
}
