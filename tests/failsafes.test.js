import test from 'node:test';
import assert from 'node:assert/strict';

import { failsafeGeocode } from '../src/search_failsafe.js';
import { createFailoverMonitor, getMapProviderChain } from '../public/tiles.js';
import { searchOfflineLandmarks } from '../public/offline_places.js';

test('failsafeGeocode uses Photon primary when healthy', async () => {
  const mockFetch = async (url) => {
    assert.ok(String(url).includes('photon.komoot.io'));
    return new Response(
      JSON.stringify({
        features: [
          {
            geometry: { coordinates: [-0.1246, 51.5007] },
            properties: { name: 'Big Ben', city: 'London', country: 'United Kingdom' },
          },
        ],
      }),
      { status: 200 }
    );
  };

  const res = await failsafeGeocode('Big Ben', { lat: 51.5, lon: -0.1, fetchImpl: mockFetch });
  assert.equal(res.provider, 'photon');
  assert.equal(res.fallbackUsed, false);
  assert.equal(res.results.length, 1);
  assert.equal(res.results[0].title, 'Big Ben');
  assert.equal(res.results[0].subtitle, 'London, United Kingdom');
});

test('failsafeGeocode automatically fails over from Photon to Nominatim on HTTP 429/503', async () => {
  const calls = [];
  const mockFetch = async (url) => {
    const s = String(url);
    calls.push(s);
    if (s.includes('photon.komoot.io')) {
      return new Response('rate limited', { status: 429 });
    }
    return new Response(
      JSON.stringify([
        {
          name: 'Eiffel Tower',
          display_name: 'Eiffel Tower, Paris, France',
          lat: '48.85837',
          lon: '2.29448',
          type: 'attraction',
        },
      ]),
      { status: 200 }
    );
  };

  const res = await failsafeGeocode('Eiffel Tower', { fetchImpl: mockFetch });
  assert.equal(calls.length, 2);
  assert.equal(res.provider, 'nominatim');
  assert.equal(res.fallbackUsed, true);
  assert.equal(res.results[0].title, 'Eiffel Tower');
});

test('failsafeGeocode degrades gracefully without throwing when both providers fail', async () => {
  const mockFetch = async () => new Response('down', { status: 503 });
  const res = await failsafeGeocode('Big Ben', { fetchImpl: mockFetch });
  assert.equal(res.provider, 'none');
  assert.equal(res.degraded, true);
  assert.deepEqual(res.results, []);
  assert.equal(res.errors.length, 2);

  // Offline landmark fallback still resolves well-known places cleanly
  const offline = searchOfflineLandmarks('Big Ben');
  assert.ok(offline.length >= 1);
  assert.equal(offline[0].title, 'Big Ben');
});

test('tile failover monitor escalates through OpenFreeMap -> Bright -> OSM -> Esri after consecutive errors', () => {
  const chain = getMapProviderChain();
  assert.equal(chain[0].id, 'ofm-liberty');
  assert.equal(chain[1].id, 'ofm-bright');
  assert.equal(chain[2].id, 'osm-raster');
  assert.equal(chain[3].id, 'esri-street');

  const switches = [];
  const mon = createFailoverMonitor({
    chain,
    initialIndex: 0,
    onSwitch(provider, info) {
      switches.push({ id: provider.id, reason: info?.reason });
    },
  });

  // 3 errors should NOT switch yet; 4th triggers failover to ofm-bright
  mon.recordError();
  mon.recordError();
  mon.recordError();
  assert.equal(switches.length, 0);
  mon.recordError();
  assert.equal(switches.length, 1);
  assert.equal(switches[0].id, 'ofm-bright');

  // 4 more errors escalate to osm-raster
  for (let i = 0; i < 4; i++) mon.recordError();
  assert.equal(switches[1].id, 'osm-raster');

  // 4 more errors escalate to esri-street
  for (let i = 0; i < 4; i++) mon.recordError();
  assert.equal(switches[2].id, 'esri-street');
});
