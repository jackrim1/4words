import test from 'node:test';
import assert from 'node:assert/strict';

import { buildScenePrompt, createAppServer, loadCodec } from '../server.js';

const codec = loadCodec();

async function withTestServer(mockPlaces, fn) {
  const server = createAppServer(codec, {
    fetchPlaces: async (q) => mockPlaces(q),
    fetchRoute: async (from, to, mode) => ({
      provider: 'mock-osrm',
      mode,
      fallbackUsed: false,
      degraded: false,
      distanceM: 520,
      durationS: 390,
      geometry: {
        type: 'LineString',
        coordinates: [
          [from.lon, from.lat],
          [to.lon, to.lat],
        ],
      },
      steps: [{ instruction: 'Head east', distanceM: 520, durationS: 390, type: 'depart', modifier: 'east' }],
    }),
    generateIllustration: async (words, variant) => ({
      bytes: Buffer.from(`MOCK-WEBP:${words.join('-')}:v${variant}`),
      contentType: 'image/webp',
      provider: 'mock',
    }),
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const base = `http://127.0.0.1:${port}`;
  try {
    await fn(base);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
}

test('server API endpoints (/health, /encode, /decode, /grid, /random, /search) work end-to-end', async () => {
  const mockNominatim = () => [
    {
      name: 'Big Ben',
      display_name: 'Big Ben, Westminster, London, United Kingdom',
      lat: '51.5007292',
      lon: '-0.1246254',
      type: 'attraction',
    },
    {
      name: 'Eiffel Tower',
      display_name: 'Eiffel Tower, Paris, France',
      lat: '48.8583701',
      lon: '2.2944813',
      type: 'attraction',
    },
  ];

  await withTestServer(mockNominatim, async (base) => {
    // 1. Health
    const health = await (await fetch(`${base}/api/health`)).json();
    assert.equal(health.ok, true);
    assert.equal(health.wordlists.preps, 26);
    assert.equal(health.wordlists.adjs, 600);
    assert.equal(health.wordlists.verbs, 600);
    assert.equal(health.wordlists.verbsIntr, 180);
    assert.equal(health.wordlists.nouns, 8600);

    // 2. Encode Big Ben
    const enc = await (await fetch(`${base}/api/encode?lat=51.5007292&lon=-0.1246254`)).json();
    assert.equal(enc.tier, 1);
    assert.equal(enc.words.length, 4);

    // 3. Decode exact & transposed phrase
    const dec = await (await fetch(`${base}/api/decode?phrase=${encodeURIComponent(enc.phrase)}`)).json();
    assert.equal(dec.status, 'exact');
    assert.equal(dec.primary.gridId, enc.gridId);

    const scrambled = `${enc.words[2]} ${enc.words[0]} ${enc.words[3]} ${enc.words[1]}`;
    const repaired = await (
      await fetch(`${base}/api/decode?phrase=${encodeURIComponent(scrambled)}&lat=51.5&lon=-0.12`)
    ).json();
    assert.equal(repaired.status, 'repaired_transposition');
    assert.equal(repaired.primary.phrase, enc.phrase);

    // 4. Place search attaches 4-word address to every result
    const search = await (await fetch(`${base}/api/search?q=landmarks`)).json();
    assert.equal(search.mode, 'places');
    assert.equal(search.results.length, 2);
    assert.equal(search.results[0].title, 'Big Ben');
    assert.equal(search.results[0].address.phrase, enc.phrase);
    assert.equal(search.results[1].title, 'Eiffel Tower');
    assert.equal(search.results[1].address.tier, 1);

    // 5. Coordinate search
    const coordSearch = await (await fetch(`${base}/api/search?q=51.5007292,%20-0.1246254`)).json();
    assert.equal(coordSearch.mode, 'coordinates');
    assert.equal(coordSearch.results[0].address.phrase, enc.phrase);

    // 6. Live 4m grid overlay lines match exact selected cell boundaries
    const grid = await (
      await fetch(`${base}/api/grid?south=51.5005&north=51.5010&west=-0.1250&east=-0.1242`)
    ).json();
    assert.equal(grid.tooWide, false);
    assert.ok(grid.latLines.length > 5);
    assert.ok(grid.rowBands.length > 5);
    const matchingBand = grid.rowBands.find((rb) => Math.abs(rb.south - enc.bbox.south) < 1e-12);
    assert.ok(matchingBand, 'Expected grid rowBand matching Big Ben cell south boundary');
    assert.ok(
      matchingBand.lons.some((lon) => Math.abs(lon - enc.bbox.west) < 1e-12),
      'Expected exact west vertical grid line matching selected cell'
    );
    assert.ok(
      matchingBand.lons.some((lon) => Math.abs(lon - enc.bbox.east) < 1e-12),
      'Expected exact east vertical grid line matching selected cell'
    );

    // 7. Random square per tier (1=Prime, 2=Global Urban, 3=Rural Habited, 4=Wilderness/Ocean)
    for (const t of [1, 2, 3, 4]) {
      const rand = await (await fetch(`${base}/api/random?tier=${t}`)).json();
      assert.equal(rand.tier, t);
      assert.equal(rand.words.length, 4);
    }

    // 8. Scene illustration endpoint + bold-outline cartoon prompt grammar (a/an) across storybook templates
    const prompt = buildScenePrompt(['owl', 'balanced', 'amber', 'anvil'], 1);
    assert.ok(prompt.includes('an owl balancing an amber anvil'));
    assert.ok(/bold/i.test(prompt) && /black ink outlines/i.test(prompt));
    assert.ok(/cartoon/i.test(prompt));

    const iconResp = await fetch(`${base}/api/illustrate?phrase=${encodeURIComponent(enc.phrase)}`);
    assert.equal(iconResp.status, 200);
    assert.equal(iconResp.headers.get('content-type'), 'image/webp');
    assert.equal(iconResp.headers.get('x-icon-provider'), 'mock');

    // 8b. Directions /api/route endpoint
    const routeResp = await fetch(
      `${base}/api/route?fromLat=51.500729&fromLon=-0.124625&toLat=51.503324&toLon=-0.119543&mode=walking`
    );
    assert.equal(routeResp.status, 200);
    const routeData = await routeResp.json();
    assert.equal(routeData.provider, 'mock-osrm');
    assert.equal(routeData.mode, 'walking');
    assert.equal(routeData.geometry.type, 'LineString');
    assert.equal(routeData.steps.length, 1);

    const badRouteResp = await fetch(`${base}/api/route?fromLat=51.5`);
    assert.equal(badRouteResp.status, 400);

    // 9. Static index.html, clean /word.word.word.word URLs, + client-side /core/* & /data/* serve cleanly
    const htmlResp = await fetch(`${base}/`);
    assert.equal(htmlResp.status, 200);
    const html = await htmlResp.text();
    assert.ok(
      html.includes('4words') &&
        html.includes('maplibre-gl') &&
        html.includes('icon-frame') &&
        html.includes('illustrate-btn') &&
        html.includes('dir-gmaps-link')
    );

    const slugUrlResp = await fetch(`${base}/${enc.words.join('.')}`);
    assert.equal(slugUrlResp.status, 200);
    assert.ok((await slugUrlResp.text()).includes('maplibre-gl'));

    const coreResp = await fetch(`${base}/core/codec.js`);
    assert.equal(coreResp.status, 200);
    assert.ok((await coreResp.text()).includes('FourWordsCodec'));

    const maskResp = await fetch(`${base}/data/tier_mask.bin`);
    assert.equal(maskResp.status, 200);
    assert.ok((await maskResp.arrayBuffer()).byteLength > 200_000);
  });
});
