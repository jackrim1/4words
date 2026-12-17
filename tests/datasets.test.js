import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const RAW_DIR = path.resolve(__dirname, '../data/raw');

function readJson(filename) {
  const fullPath = path.join(RAW_DIR, filename);
  assert.ok(fs.existsSync(fullPath), `Missing file: ${filename}`);
  const raw = fs.readFileSync(fullPath, 'utf8');
  return JSON.parse(raw);
}

test('ne_50m_land.geojson is a valid GeoJSON FeatureCollection of land polygons', () => {
  const data = readJson('ne_50m_land.geojson');
  assert.equal(data.type, 'FeatureCollection');
  assert.ok(Array.isArray(data.features));
  assert.ok(data.features.length > 1000, `Expected >1000 land features, got ${data.features.length}`);
  for (const f of data.features.slice(0, 50)) {
    assert.ok(
      f.geometry.type === 'Polygon' || f.geometry.type === 'MultiPolygon',
      `Unexpected geometry type: ${f.geometry.type}`
    );
  }
});

test('ne_50m_urban_areas.geojson is a valid GeoJSON FeatureCollection of urban polygons', () => {
  const data = readJson('ne_50m_urban_areas.geojson');
  assert.equal(data.type, 'FeatureCollection');
  assert.ok(Array.isArray(data.features));
  assert.ok(data.features.length > 2000, `Expected >2000 urban features, got ${data.features.length}`);
  for (const f of data.features.slice(0, 50)) {
    assert.ok(
      f.geometry.type === 'Polygon' || f.geometry.type === 'MultiPolygon',
      `Unexpected geometry type: ${f.geometry.type}`
    );
  }
});

test('ne_10m_populated_places_simple.geojson has populated place points with population fields', () => {
  const data = readJson('ne_10m_populated_places_simple.geojson');
  assert.equal(data.type, 'FeatureCollection');
  assert.ok(Array.isArray(data.features));
  assert.ok(data.features.length > 5000, `Expected >5000 populated places, got ${data.features.length}`);

  const london = data.features.find(
    (f) => f.properties.name === 'London' && f.properties.adm0name === 'United Kingdom'
  );
  assert.ok(london, 'Expected London (UK) to be present in populated places');
  assert.equal(london.geometry.type, 'Point');
  const [lon, lat] = london.geometry.coordinates;
  assert.ok(lat > 51.0 && lat < 52.0 && lon > -1.0 && lon < 1.0, `Unexpected London coords: ${lat}, ${lon}`);
  assert.ok(london.properties.pop_max > 5_000_000, `Unexpected London pop_max: ${london.properties.pop_max}`);
});

test('cmudict.dict parses cleanly and detects known homophones', () => {
  const fullPath = path.join(RAW_DIR, 'cmudict.dict');
  assert.ok(fs.existsSync(fullPath), 'Missing cmudict.dict');
  const lines = fs.readFileSync(fullPath, 'utf8').split(/\r?\n/);

  const dict = new Map();
  for (const line of lines) {
    if (!line || line.startsWith(';;;')) continue;
    const clean = line.split('#')[0].trim();
    const firstSpace = clean.indexOf(' ');
    if (firstSpace === -1) continue;
    const word = clean.slice(0, firstSpace).replace(/\(\d+\)$/, '');
    const phones = clean.slice(firstSpace + 1).trim();
    if (!dict.has(word)) dict.set(word, []);
    dict.get(word).push(phones);
  }

  assert.ok(dict.size > 100_000, `Expected >100k CMUdict entries, got ${dict.size}`);
  assert.ok(dict.has('otter'), 'Expected "otter" in CMUdict');
  assert.ok(dict.has('teapot'), 'Expected "teapot" in CMUdict');
  assert.deepEqual(dict.get('pear'), dict.get('pair'), 'Expected pear and pair to share pronunciation');
});

test('brysbaert_concreteness.tsv has expected schema and >35k word rows', () => {
  const fullPath = path.join(RAW_DIR, 'brysbaert_concreteness.tsv');
  assert.ok(fs.existsSync(fullPath), 'Missing brysbaert_concreteness.tsv');
  const lines = fs.readFileSync(fullPath, 'utf8').trim().split(/\r?\n/);
  const headers = lines[0].split('\t').map((h) => h.trim());

  assert.deepEqual(headers, [
    'Word',
    'Bigram',
    'Conc.M',
    'Conc.SD',
    'Unknown',
    'Total',
    'Percent_known',
    'SUBTLEX',
    'Dom_Pos',
  ]);
  assert.ok(lines.length > 35_000, `Expected >35k rows, got ${lines.length}`);
});
