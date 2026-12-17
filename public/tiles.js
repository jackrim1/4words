/**
 * Failsafe Multi-Provider Map Style Chain for MapLibre GL JS
 *
 * Map mode failover chain (100% keyless, automatic failover on timeout or tile errors):
 *   0. (Optional) Self-hosted Protomaps R2 style via window.FOURWORD_CONFIG.pmtilesStyleUrl
 *   1. OpenFreeMap Liberty (vector, high-traffic open-source OSM, classic light aesthetic)
 *   2. OpenFreeMap Bright  (vector, secondary style)
 *   3. OpenStreetMap Raster (tile.openstreetmap.org)
 *   4. Esri World Street Map (raster fallback if OSM throttles)
 */

function makeRasterStyle(id, tiles, attribution, maxzoom = 19) {
  return {
    version: 8,
    name: id,
    sources: {
      [id]: {
        type: 'raster',
        tiles,
        tileSize: 256,
        maxzoom,
        attribution,
      },
    },
    layers: [
      {
        id: `${id}-layer`,
        type: 'raster',
        source: id,
        minzoom: 0,
        maxzoom: 22,
      },
    ],
  };
}

export function getMapProviderChain() {
  const chain = [];
  const customStyle = typeof window !== 'undefined' ? window.FOURWORD_CONFIG?.pmtilesStyleUrl : null;
  if (customStyle) {
    chain.push({ id: 'pmtiles', label: 'Protomaps', kind: 'vector', style: customStyle });
  }
  chain.push(
    {
      id: 'ofm-liberty',
      label: 'OpenFreeMap',
      kind: 'vector',
      style: 'https://tiles.openfreemap.org/styles/liberty',
    },
    {
      id: 'ofm-bright',
      label: 'OpenFreeMap Bright',
      kind: 'vector',
      style: 'https://tiles.openfreemap.org/styles/bright',
    },
    {
      id: 'osm-raster',
      label: 'OpenStreetMap',
      kind: 'raster',
      style: makeRasterStyle(
        'osm-raster',
        ['https://tile.openstreetmap.org/{z}/{x}/{y}.png'],
        '&copy; OpenStreetMap contributors',
        19
      ),
    },
    {
      id: 'esri-street',
      label: 'Esri Street',
      kind: 'raster',
      style: makeRasterStyle(
        'esri-street',
        ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}'],
        'Tiles &copy; Esri',
        19
      ),
    }
  );
  return chain;
}

export const EXTRA_MODES = {
  topo: {
    id: 'opentopomap',
    label: 'OpenTopoMap',
    kind: 'raster',
    style: makeRasterStyle(
      'opentopomap',
      [
        'https://a.tile.opentopomap.org/{z}/{x}/{y}.png',
        'https://b.tile.opentopomap.org/{z}/{x}/{y}.png',
        'https://c.tile.opentopomap.org/{z}/{x}/{y}.png',
      ],
      '&copy; OpenStreetMap contributors, SRTM | &copy; OpenTopoMap',
      17
    ),
  },
  satellite: {
    id: 'esri-sat',
    label: 'Satellite',
    kind: 'raster',
    style: makeRasterStyle(
      'esri-sat',
      ['https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'],
      'Tiles &copy; Esri',
      19
    ),
  },
};

/**
 * Probe vector style URLs quickly (3.5s timeout) so startup picks a working basemap immediately.
 */
export async function pickInitialMapProvider(chain) {
  for (let i = 0; i < chain.length; i++) {
    const p = chain[i];
    if (p.kind === 'raster') return { index: i, provider: p };
    try {
      const resp = await fetch(p.style, {
        method: 'GET',
        signal: AbortSignal.timeout(3500),
      });
      if (resp.ok) return { index: i, provider: p };
    } catch {
      // Automatically fall through to next provider
    }
  }
  const lastIdx = chain.length - 1;
  return { index: lastIdx, provider: chain[lastIdx] };
}

/**
 * Runtime tile health monitor: if the active basemap hits >= 4 tile/style errors within 6s,
 * automatically switches to the next healthy provider in the chain.
 */
export function createFailoverMonitor({ chain, initialIndex, onSwitch }) {
  let activeIndex = initialIndex;
  let activeMode = 'map'; // 'map' | 'topo' | 'satellite'
  let recentErrorTimes = [];

  return {
    getMode: () => activeMode,
    getProvider: () => (activeMode === 'map' ? chain[activeIndex] : EXTRA_MODES[activeMode]),
    setMode(mode) {
      activeMode = mode;
      recentErrorTimes = [];
      const provider = mode === 'map' ? chain[activeIndex] : EXTRA_MODES[mode];
      onSwitch(provider, { isFallback: activeMode === 'map' && activeIndex > 0 });
    },
    recordError() {
      const now = Date.now();
      recentErrorTimes = recentErrorTimes.filter((t) => now - t < 6000);
      recentErrorTimes.push(now);
      if (recentErrorTimes.length < 4) return;
      recentErrorTimes = [];

      if (activeMode !== 'map') {
        // If Topo or Satellite fails, fail back to our healthy Map chain
        activeMode = 'map';
        onSwitch(chain[activeIndex], { isFallback: true, reason: 'Basemap switched automatically' });
        return;
      }
      if (activeIndex + 1 < chain.length) {
        activeIndex += 1;
        onSwitch(chain[activeIndex], {
          isFallback: true,
          reason: `Switched to backup tiles (${chain[activeIndex].label})`,
        });
      }
    },
  };
}
