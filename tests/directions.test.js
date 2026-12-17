import test from 'node:test';
import assert from 'node:assert/strict';

import {
  buildGoogleMapsDirectionsUrl,
  failsafeRoute,
  formatOsrmStep,
  normalizeMode,
} from '../src/route_failsafe.js';
import { onRequestGet as cfRouteHandler } from '../functions/api/route.js';

const BIG_BEN = { lat: 51.5007292, lon: -0.1246254 };
const LONDON_EYE = { lat: 51.503324, lon: -0.119543 };

const MOCK_OSRM_PAYLOAD = {
  code: 'Ok',
  routes: [
    {
      distance: 642.4,
      duration: 486.2,
      geometry: {
        type: 'LineString',
        coordinates: [
          [-0.124625, 51.500729],
          [-0.1219, 51.5009],
          [-0.119543, 51.503324],
        ],
      },
      legs: [
        {
          steps: [
            {
              name: 'Bridge Street',
              distance: 180,
              duration: 135,
              maneuver: { type: 'depart', modifier: 'east' },
            },
            {
              name: 'Westminster Bridge',
              distance: 340,
              duration: 255,
              maneuver: { type: 'turn', modifier: 'slight_left' },
            },
            {
              name: 'Queen’s Walk',
              distance: 122.4,
              duration: 96.2,
              maneuver: { type: 'roundabout', exit: 2 },
            },
            {
              name: '',
              distance: 0,
              duration: 0,
              maneuver: { type: 'arrive', modifier: 'right' },
            },
          ],
        },
      ],
    },
  ],
};

test('normalizeMode normalizes aliases and defaults unknown modes to driving', () => {
  assert.equal(normalizeMode('driving'), 'driving');
  assert.equal(normalizeMode('walk'), 'walking');
  assert.equal(normalizeMode('foot'), 'walking');
  assert.equal(normalizeMode('walking'), 'walking');
  assert.equal(normalizeMode('bike'), 'cycling');
  assert.equal(normalizeMode('bicycling'), 'cycling');
  assert.equal(normalizeMode('cycling'), 'cycling');
  assert.equal(normalizeMode('teleport'), 'driving');
  assert.equal(normalizeMode(''), 'driving');
});

test('buildGoogleMapsDirectionsUrl generates valid universal deep links across modes', () => {
  const driveUrl = buildGoogleMapsDirectionsUrl({
    origin: BIG_BEN,
    destination: LONDON_EYE,
    mode: 'driving',
  });
  const u1 = new URL(driveUrl);
  assert.equal(u1.origin + u1.pathname, 'https://www.google.com/maps/dir/');
  assert.equal(u1.searchParams.get('api'), '1');
  assert.equal(u1.searchParams.get('origin'), '51.500729,-0.124625');
  assert.equal(u1.searchParams.get('destination'), '51.503324,-0.119543');
  assert.equal(u1.searchParams.get('travelmode'), 'driving');

  // Cycling maps cleanly to Google Maps "bicycling"
  const bikeUrl = buildGoogleMapsDirectionsUrl({
    origin: BIG_BEN,
    destination: LONDON_EYE,
    mode: 'cycling',
  });
  assert.equal(new URL(bikeUrl).searchParams.get('travelmode'), 'bicycling');

  // Destination-only omits origin so Google Maps starts from live GPS
  const destOnlyUrl = buildGoogleMapsDirectionsUrl({
    origin: null,
    destination: LONDON_EYE,
    mode: 'walking',
  });
  const u3 = new URL(destOnlyUrl);
  assert.equal(u3.searchParams.get('origin'), null);
  assert.equal(u3.searchParams.get('destination'), '51.503324,-0.119543');
  assert.equal(u3.searchParams.get('travelmode'), 'walking');

  assert.equal(buildGoogleMapsDirectionsUrl({ destination: null }), null);
});

test('formatOsrmStep produces concise human-readable turn instructions', () => {
  assert.equal(
    formatOsrmStep({ name: 'Whitehall', distance: 120, duration: 80, maneuver: { type: 'depart', modifier: 'north' } })
      .instruction,
    'Head north on Whitehall'
  );
  assert.equal(
    formatOsrmStep({
      name: 'Strand',
      distance: 210,
      duration: 50,
      maneuver: { type: 'turn', modifier: 'slight_right' },
    }).instruction,
    'Turn slight right onto Strand'
  );
  assert.equal(
    formatOsrmStep({
      name: 'Parliament Square',
      distance: 90,
      duration: 20,
      maneuver: { type: 'roundabout', exit: 3 },
    }).instruction,
    'At roundabout, take exit 3 onto Parliament Square'
  );
  assert.equal(
    formatOsrmStep({ name: '', distance: 0, duration: 0, maneuver: { type: 'arrive', modifier: 'left' } }).instruction,
    'Arrive at destination (left)'
  );
});

test('failsafeRoute uses FOSSGIS OSM-DE dedicated profile primary when healthy', async () => {
  let calledUrl = '';
  const mockFetch = async (url) => {
    calledUrl = String(url);
    return new Response(JSON.stringify(MOCK_OSRM_PAYLOAD), { status: 200 });
  };

  const res = await failsafeRoute(BIG_BEN, LONDON_EYE, 'walking', { fetchImpl: mockFetch });
  assert.ok(calledUrl.includes('routing.openstreetmap.de/routed-foot/route/v1/foot/'));
  assert.equal(res.provider, 'osm-de');
  assert.equal(res.mode, 'walking');
  assert.equal(res.fallbackUsed, false);
  assert.equal(res.degraded, false);
  assert.equal(res.distanceM, 642);
  assert.equal(res.durationS, 486);
  assert.equal(res.geometry.type, 'LineString');
  assert.equal(res.geometry.coordinates.length, 3);
  assert.equal(res.steps.length, 4);
  assert.equal(res.steps[0].instruction, 'Head east on Bridge Street');
  assert.equal(res.steps[2].instruction, 'At roundabout, take exit 2 onto Queen’s Walk');
});

test('failsafeRoute fails over from OSM-DE to Project OSRM demo on upstream error', async () => {
  const calls = [];
  const mockFetch = async (url) => {
    const s = String(url);
    calls.push(s);
    if (s.includes('routing.openstreetmap.de')) {
      return new Response('busy', { status: 503 });
    }
    return new Response(JSON.stringify(MOCK_OSRM_PAYLOAD), { status: 200 });
  };

  const res = await failsafeRoute(BIG_BEN, LONDON_EYE, 'cycling', { fetchImpl: mockFetch });
  assert.equal(calls.length, 2);
  assert.ok(calls[0].includes('routed-bike'));
  assert.ok(calls[1].includes('router.project-osrm.org/route/v1/cycling/'));
  assert.equal(res.provider, 'osrm-demo');
  assert.equal(res.fallbackUsed, true);
  assert.equal(res.degraded, false);
});

test('failsafeRoute degrades gracefully to Haversine straight line if both providers fail', async () => {
  const mockFetch = async () => new Response('down', { status: 502 });
  const res = await failsafeRoute(BIG_BEN, LONDON_EYE, 'driving', { fetchImpl: mockFetch });
  assert.equal(res.provider, 'straight-line');
  assert.equal(res.fallbackUsed, true);
  assert.equal(res.degraded, true);
  assert.ok(res.distanceM > 350 && res.distanceM < 600);
  assert.equal(res.geometry.coordinates.length, 2);
  assert.deepEqual(res.geometry.coordinates[0], [BIG_BEN.lon, BIG_BEN.lat]);
  assert.deepEqual(res.geometry.coordinates[1], [LONDON_EYE.lon, LONDON_EYE.lat]);
});

test('Cloudflare Pages /api/route rejects missing or out-of-range coordinates with HTTP 400', async () => {
  const missingResp = await cfRouteHandler({
    request: new Request('https://4words.app/api/route?toLat=51.5&toLon=-0.12'),
    waitUntil() {},
  });
  assert.equal(missingResp.status, 400);

  const outOfRangeResp = await cfRouteHandler({
    request: new Request('https://4words.app/api/route?fromLat=95&fromLon=0&toLat=51.5&toLon=-0.12'),
    waitUntil() {},
  });
  assert.equal(outOfRangeResp.status, 400);
});
