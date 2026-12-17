/**
 * Cloudflare Pages Function: GET /api/search?q=<place>&lat=<biasLat>&lon=<biasLon>
 *
 * Love-bomb protection layers:
 *   1. Edge Cache (caches.default): 24h TTL + 7d stale-while-revalidate on normalized query
 *      + coarse 0.1-deg (~11 km) focus bias -> 100k searches for "Big Ben" = 1 upstream call.
 *   2. Automatic provider failover: Komoot Photon (primary) -> OSM Nominatim (fallback).
 *   3. Graceful degradation: returns { degraded: true, results: [] } with HTTP 200 if both
 *      upstream geocoders are throttled so the client seamlessly falls back to local lookup.
 */

const PHOTON_TIMEOUT_MS = 4500;
const NOMINATIM_TIMEOUT_MS = 6000;

function normalizePhoton(data) {
  const features = Array.isArray(data?.features) ? data.features : [];
  return features
    .map((f) => {
      const coords = f?.geometry?.coordinates;
      const p = f?.properties || {};
      if (!Array.isArray(coords) || coords.length < 2) return null;
      const lon = Number(coords[0]);
      const lat = Number(coords[1]);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
      const title = p.name || p.street || p.city || p.state || p.country || 'Place';
      const subParts = [p.street, p.district, p.city, p.state, p.country]
        .filter(Boolean)
        .filter((part, idx, arr) => part !== title && arr.indexOf(part) === idx);
      return { title, subtitle: subParts.join(', '), category: p.osm_value || p.type || 'place', lat, lon };
    })
    .filter(Boolean);
}

function normalizeNominatim(rows) {
  if (!Array.isArray(rows)) return [];
  return rows
    .map((p) => {
      const lat = Number(p?.lat);
      const lon = Number(p?.lon);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
      const parts = String(p.display_name || '').split(',').map((s) => s.trim()).filter(Boolean);
      const title = p.name || parts[0] || 'Place';
      const subtitle = parts.slice(parts[0] === title ? 1 : 0).join(', ') || p.type || '';
      return { title, subtitle, category: p.type || p.category || 'place', lat, lon };
    })
    .filter(Boolean);
}

async function queryPhoton(q, lat, lon) {
  const url = new URL('https://photon.komoot.io/api/');
  url.searchParams.set('q', q);
  url.searchParams.set('limit', '8');
  url.searchParams.set('lang', 'en');
  if (lat !== null && lon !== null) {
    url.searchParams.set('lat', lat);
    url.searchParams.set('lon', lon);
  }
  const resp = await fetch(url.toString(), {
    headers: { 'User-Agent': '4words.app/0.1-alpha (+https://4words.foundation)', Accept: 'application/json' },
    signal: AbortSignal.timeout(PHOTON_TIMEOUT_MS),
  });
  if (!resp.ok) throw new Error(`Photon HTTP ${resp.status}`);
  return normalizePhoton(await resp.json());
}

async function queryNominatim(q) {
  const url = new URL('https://nominatim.openstreetmap.org/search');
  url.searchParams.set('q', q);
  url.searchParams.set('format', 'jsonv2');
  url.searchParams.set('addressdetails', '1');
  url.searchParams.set('limit', '8');
  const resp = await fetch(url.toString(), {
    headers: { 'User-Agent': '4words.app/0.1-alpha (+https://4words.foundation)', Accept: 'application/json' },
    signal: AbortSignal.timeout(NOMINATIM_TIMEOUT_MS),
  });
  if (!resp.ok) throw new Error(`Nominatim HTTP ${resp.status}`);
  return normalizeNominatim(await resp.json());
}

export async function onRequestGet(context) {
  const reqUrl = new URL(context.request.url);
  const rawQ = (reqUrl.searchParams.get('q') || '').trim();
  if (!rawQ || rawQ.length > 160) {
    return new Response(JSON.stringify({ query: rawQ, provider: 'none', results: [] }), {
      status: 200,
      headers: { 'Content-Type': 'application/json; charset=utf-8' },
    });
  }

  const qNorm = rawQ.toLowerCase().replace(/\s+/g, ' ');
  const latNum = Number(reqUrl.searchParams.get('lat'));
  const lonNum = Number(reqUrl.searchParams.get('lon'));
  const hasBias = Number.isFinite(latNum) && Number.isFinite(lonNum);
  const biasLat = hasBias ? latNum.toFixed(1) : null;
  const biasLon = hasBias ? lonNum.toFixed(1) : null;

  // Canonical edge cache key (coarse 0.1-deg bias for high hit rate)
  const cacheUrl = new URL(reqUrl.origin + '/api/search');
  cacheUrl.searchParams.set('q', qNorm);
  if (hasBias) {
    cacheUrl.searchParams.set('lat', biasLat);
    cacheUrl.searchParams.set('lon', biasLon);
  }
  const cacheKey = new Request(cacheUrl.toString(), { method: 'GET' });
  const cache = typeof caches !== 'undefined' ? caches.default : null;

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const hit = new Response(cached.body, cached);
      hit.headers.set('X-Search-Cache', 'HIT');
      return hit;
    }
  }

  let provider = 'none';
  let results = [];
  let fallbackUsed = false;
  let degraded = false;

  try {
    results = await queryPhoton(qNorm, biasLat, biasLon);
    provider = 'photon';
  } catch {
    fallbackUsed = true;
    try {
      results = await queryNominatim(qNorm);
      provider = 'nominatim';
    } catch {
      degraded = true;
    }
  }

  const body = JSON.stringify({ query: rawQ, provider, fallbackUsed, degraded, results });
  const ttl = degraded ? 30 : 86400; // Short cache on temporary outage, 24h on good results
  const response = new Response(body, {
    status: 200,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': `public, max-age=${ttl}, stale-while-revalidate=604800`,
      'X-Search-Provider': provider,
      'X-Search-Cache': 'MISS',
    },
  });

  if (cache && !degraded) {
    context.waitUntil(cache.put(cacheKey, response.clone()));
  }
  return response;
}
