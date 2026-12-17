/**
 * Shared Failsafe Place Search Module (Photon primary -> Nominatim fallback)
 * Works identically inside Cloudflare Pages Functions AND local Node 22 server.js.
 *
 * Notice: Encoding coordinates to 4words addresses happens 100% client-side in the browser!
 * This module ONLY geocodes place names into { title, subtitle, category, lat, lon }.
 */

export const PHOTON_TIMEOUT_MS = 4500;
export const NOMINATIM_TIMEOUT_MS = 6000;

export function normalizePhotonResults(data) {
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

      return {
        title,
        subtitle: subParts.join(', '),
        category: p.osm_value || p.type || 'place',
        lat,
        lon,
      };
    })
    .filter(Boolean);
}

export function normalizeNominatimResults(rows) {
  if (!Array.isArray(rows)) return [];
  return rows
    .map((p) => {
      const lat = Number(p?.lat);
      const lon = Number(p?.lon);
      if (!Number.isFinite(lat) || !Number.isFinite(lon)) return null;
      const parts = String(p.display_name || '')
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);
      const title = p.name || parts[0] || 'Place';
      const subtitle = parts.slice(parts[0] === title ? 1 : 0).join(', ') || p.type || '';
      return {
        title,
        subtitle,
        category: p.type || p.category || 'place',
        lat,
        lon,
      };
    })
    .filter(Boolean);
}

export async function queryPhoton(query, { lat = null, lon = null, fetchImpl = fetch } = {}) {
  const url = new URL('https://photon.komoot.io/api/');
  url.searchParams.set('q', query);
  url.searchParams.set('limit', '8');
  url.searchParams.set('lang', 'en');
  if (Number.isFinite(lat) && Number.isFinite(lon)) {
    // Coarse 0.1-deg (~11 km) rounding maximizes edge cache hit rate while preserving local bias
    url.searchParams.set('lat', lat.toFixed(1));
    url.searchParams.set('lon', lon.toFixed(1));
  }
  const resp = await fetchImpl(url, {
    headers: {
      'User-Agent': '4words.app/0.1-alpha (+https://4words.foundation)',
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(PHOTON_TIMEOUT_MS),
  });
  if (!resp.ok) throw new Error(`Photon HTTP ${resp.status}`);
  const data = await resp.json();
  return normalizePhotonResults(data);
}

export async function queryNominatim(query, { fetchImpl = fetch } = {}) {
  const url = new URL('https://nominatim.openstreetmap.org/search');
  url.searchParams.set('q', query);
  url.searchParams.set('format', 'jsonv2');
  url.searchParams.set('addressdetails', '1');
  url.searchParams.set('limit', '8');
  const resp = await fetchImpl(url, {
    headers: {
      'User-Agent': '4words.app/0.1-alpha (+https://4words.foundation)',
      Accept: 'application/json',
    },
    signal: AbortSignal.timeout(NOMINATIM_TIMEOUT_MS),
  });
  if (!resp.ok) throw new Error(`Nominatim HTTP ${resp.status}`);
  const rows = await resp.json();
  return normalizeNominatimResults(rows);
}

/**
 * Failsafe geocoder: tries Photon first, automatically falls back to Nominatim on any error/timeout.
 */
export async function failsafeGeocode(query, opts = {}) {
  const errors = [];

  try {
    const results = await queryPhoton(query, opts);
    return { provider: 'photon', results, fallbackUsed: false, errors };
  } catch (err) {
    errors.push(`photon: ${err.message}`);
  }

  try {
    const results = await queryNominatim(query, opts);
    return { provider: 'nominatim', results, fallbackUsed: true, errors };
  } catch (err) {
    errors.push(`nominatim: ${err.message}`);
  }

  return {
    provider: 'none',
    results: [],
    fallbackUsed: true,
    degraded: true,
    errors,
  };
}
