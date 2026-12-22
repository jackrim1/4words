import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import {
  CARTOON_STYLE_VERSION,
  ProviderHealthTracker,
  articleFor,
  buildNegativePrompt,
  buildSceneDescription,
  buildScenePrompt,
  detectImageMime,
  extractGradioImageUrl,
  generateCartoonFailsafe,
  parseGradioSse,
  pastToParticiple,
} from '../src/illustrate.js';
import { onRequestGet as cfIllustrateGet } from '../functions/api/illustrate.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const GEN_DIR = path.resolve(__dirname, '../data/generated');

// Valid >256-byte fake PNG & WebP buffers (valid magic header + payload)
function makeFakePng(tag = 'png') {
  const buf = Buffer.alloc(512, 0x42);
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]).copy(buf, 0);
  Buffer.from(tag).copy(buf, 16);
  return buf;
}

function makeFakeWebp(tag = 'webp') {
  const buf = Buffer.alloc(512, 0x33);
  Buffer.from('RIFF').copy(buf, 0);
  Buffer.from('WEBP').copy(buf, 8);
  Buffer.from(tag).copy(buf, 16);
  return buf;
}

test('buildSceneDescription formats all 5 v0.3 storybook templates with phonetic a/an, mass nouns, and active verbs', () => {
  // Template 1: N1 + V_tr + Adj + N2
  assert.equal(buildSceneDescription(['weasel', 'dragged', 'oval', 'laser'], 1), 'a weasel dragging an oval laser');
  assert.equal(buildSceneDescription(['owl', 'balanced', 'amber', 'anvil'], 1), 'an owl balancing an amber anvil');
  assert.equal(buildSceneDescription(['bear', 'ate', 'sweet', 'honey'], 1), 'a bear eating sweet honey');

  // Template 2: Adj + N1 + V_tr + N2
  assert.equal(buildSceneDescription(['golden', 'owl', 'watched', 'harbor'], 2), 'a golden owl watching a harbor');
  assert.equal(buildSceneDescription(['unique', 'unicorn', 'held', 'hour'], 2), 'a unique unicorn holding an hour');

  // Template 3: Adj1 + Adj2 + N + V_intr
  assert.equal(buildSceneDescription(['warm', 'amber', 'candle', 'glowed'], 3), 'a warm amber candle glowing');
  assert.equal(buildSceneDescription(['fluffy', 'white', 'snow', 'fell'], 3), 'fluffy white snow falling');

  // Template 4: Adj + N1 + Prep + N2
  assert.equal(buildSceneDescription(['blue', 'rope', 'along', 'padlock'], 4), 'a blue rope along a padlock');
  assert.equal(buildSceneDescription(['copper', 'lantern', 'under', 'bridge'], 4), 'a copper lantern under a bridge');

  // Template 5: N1 + Prep + Adj + N2
  assert.equal(buildSceneDescription(['otter', 'beside', 'mossy', 'pond'], 5), 'an otter beside a mossy pond');
  assert.equal(buildSceneDescription(['perch', 'upon', 'huge', 'hologram'], 5), 'a perch upon a huge hologram');
});

test('articleFor handles silent-h and consonant-sound vowel words', () => {
  assert.equal(articleFor('owl'), 'an');
  assert.equal(articleFor('hour'), 'an');
  assert.equal(articleFor('herb'), 'an');
  assert.equal(articleFor('unicorn'), 'a');
  assert.equal(articleFor('unique'), 'a');
  assert.equal(articleFor('ukulele'), 'a');
  assert.equal(articleFor('umbrella'), 'an');
  assert.equal(articleFor('one'), 'a');
});

test('pastToParticiple converts all 780 v0.3 lexicon verbs cleanly to valid -ing forms', () => {
  const verbs = fs.readFileSync(path.join(GEN_DIR, 'verb.txt'), 'utf8').trim().split('\n');
  const verbsIntr = fs.readFileSync(path.join(GEN_DIR, 'verb_intr.txt'), 'utf8').trim().split('\n');
  const all = [...verbs, ...verbsIntr];
  assert.equal(all.length, 780);

  for (const v of all) {
    const ing = pastToParticiple(v);
    assert.ok(ing.endsWith('ing'), `Expected "${v}" -> "${ing}" to end with "ing"`);
    assert.ok(ing.length >= 4, `Unexpectedly short participle "${v}" -> "${ing}"`);
    assert.ok(!ing.endsWith('ieing'), `Malformed participle "${v}" -> "${ing}"`);
    assert.ok(!/(?:^|[^aeou])eding$/.test(ing), `Malformed -eding "${v}" -> "${ing}"`);
  }

  // Spot check tricky irregulars and spelling edge cases
  assert.equal(pastToParticiple('fed'), 'feeding');
  assert.equal(pastToParticiple('led'), 'leading');
  assert.equal(pastToParticiple('fled'), 'fleeing');
  assert.equal(pastToParticiple('sped'), 'speeding');
  assert.equal(pastToParticiple('skied'), 'skiing');
  assert.equal(pastToParticiple('dyed'), 'dyeing');
  assert.equal(pastToParticiple('tied'), 'tying');
  assert.equal(pastToParticiple('carried'), 'carrying');
  assert.equal(pastToParticiple('froze'), 'freezing');
  assert.equal(pastToParticiple('caught'), 'catching');
  assert.equal(pastToParticiple('shrank'), 'shrinking');
  assert.equal(pastToParticiple('tiptoed'), 'tiptoeing');
});

test('buildScenePrompt enforces bold-outline iconic cartoon aesthetics and distinct variants', () => {
  const p0 = buildScenePrompt(['otter', 'beside', 'mossy', 'pond'], 5, 0);
  const p1 = buildScenePrompt(['otter', 'beside', 'mossy', 'pond'], 5, 1);
  assert.ok(p0.includes('an otter beside a mossy pond'));
  assert.ok(/bold/i.test(p0) && /cartoon/i.test(p0));
  assert.ok(/black ink outlines/i.test(p0));
  assert.ok(/simple forms/i.test(p0));
  assert.ok(/no text/i.test(p0));
  assert.notEqual(p0, p1);
  assert.ok(buildNegativePrompt().includes('photorealistic'));
});

test('detectImageMime validates real image magic bytes and rejects HTML/JSON error pages', () => {
  assert.equal(detectImageMime(makeFakePng()), 'image/png');
  assert.equal(detectImageMime(makeFakeWebp()), 'image/webp');
  assert.equal(detectImageMime(Buffer.from('<html><body>503 Service Unavailable</body></html>'.repeat(10))), null);
  assert.equal(detectImageMime(Buffer.from('{"error":"busy"}')), null);
  assert.equal(detectImageMime(Buffer.alloc(32)), null);
});

test('parseGradioSse and extractGradioImageUrl handle nested arrays and detect ZeroGPU quota errors', () => {
  const nestedSse =
    'event: generating\ndata: null\n\n' +
    'event: complete\ndata: [[{"image":{"url":"https://space.hf.space/file/out.png"}}], 42]\n\n';
  const parsed = parseGradioSse(nestedSse);
  assert.equal(extractGradioImageUrl(parsed, 'https://space.hf.space'), 'https://space.hf.space/file/out.png');

  const quotaSse =
    'event: error\ndata: {"error":"You have exceeded your ZeroGPU quota (90s requested vs. 10s left)."}\n\n';
  assert.throws(
    () => parseGradioSse(quotaSse),
    (err) => err.isZeroGpuQuota === true
  );
});

test('generateCartoonFailsafe uses Cloudflare Workers AI primary and falls back cleanly on model error', async () => {
  const health = new ProviderHealthTracker();
  const fakePngB64 = makeFakePng('cf-ok').toString('base64');
  const calls = [];
  const mockAi = {
    async run(model, input) {
      calls.push({ model, hasMultipart: Boolean(input.multipart), steps: input.steps });
      if (model.includes('flux-2-klein')) {
        throw new Error('temporary klein timeout');
      }
      return { image: fakePngB64 };
    },
  };

  const out = await generateCartoonFailsafe(['blue', 'rope', 'along', 'padlock'], {
    template: 4,
    aiBinding: mockAi,
    health,
  });

  assert.equal(out.provider, 'cf-flux-1-schnell');
  assert.equal(out.contentType, 'image/png');
  assert.equal(calls.length, 2);
  assert.equal(calls[0].hasMultipart, true);
  assert.equal(calls[1].steps, 4);
});

test('generateCartoonFailsafe trips shared ZeroGPU breaker immediately and fails over to Pollinations & AI Horde', async () => {
  let now = 1_000_000;
  const health = new ProviderHealthTracker(() => now);
  const visitedUrls = [];
  const fakeWebp = makeFakeWebp('horde-ok');

  const mockSpaces = [
    { id: 'sp-1', label: 'Space1', subdomain: 'space1', endpoint: 'infer', buildData: (p) => [p] },
    { id: 'sp-2', label: 'Space2', subdomain: 'space2', endpoint: 'infer', buildData: (p) => [p] },
  ];

  const mockFetch = async (url, init = {}) => {
    const u = String(url);
    visitedUrls.push(u);

    // Space 1 returns ZeroGPU quota error -> must skip Space 2 immediately!
    if (u.startsWith('https://space1.hf.space/gradio_api/call/infer') && init.method === 'POST') {
      return new Response(JSON.stringify({ event_id: 'ev1' }), { status: 200 });
    }
    if (u.startsWith('https://space1.hf.space/gradio_api/call/infer/ev1')) {
      return new Response(
        'event: error\ndata: {"error":"You have exceeded your ZeroGPU quota."}\n',
        { status: 200 }
      );
    }

    // Pollinations classic returns 503 with Retry after 10s
    if (u.startsWith('https://image.pollinations.ai/')) {
      return new Response('{"error":"Classic API is at its limit. Retry after 10s"}', { status: 503 });
    }

    // AI Horde live models + submit + poll + download
    if (u.startsWith('https://aihorde.net/api/v2/status/models')) {
      return new Response(
        JSON.stringify([
          { name: 'Vector Art', count: 2, eta: 5 },
          { name: 'App Icon Diffusion', count: 3, eta: 12 },
        ]),
        { status: 200 }
      );
    }
    if (u.startsWith('https://aihorde.net/api/v2/generate/async')) {
      return new Response(JSON.stringify({ id: 'job-99' }), { status: 202 });
    }
    if (u.startsWith('https://aihorde.net/api/v2/generate/status/job-99')) {
      return new Response(
        JSON.stringify({
          done: true,
          generations: [{ img: 'https://r2.aihorde.net/img.webp', model: 'Vector Art' }],
        }),
        { status: 200 }
      );
    }
    if (u === 'https://r2.aihorde.net/img.webp') {
      return new Response(fakeWebp, { status: 200, headers: { 'Content-Type': 'image/webp' } });
    }
    throw new Error(`Unexpected fetch: ${u}`);
  };

  const out = await generateCartoonFailsafe(['otter', 'beside', 'mossy', 'pond'], {
    template: 5,
    health,
    spaces: mockSpaces,
    fetchImpl: mockFetch,
    sleepFn: async () => {},
  });

  assert.equal(out.provider, 'AI Horde (Vector Art)');
  assert.equal(out.contentType, 'image/webp');
  // Space 2 MUST NOT have been called because Space 1 tripped shared hf-zerogpu breaker!
  assert.equal(
    visitedUrls.some((u) => u.includes('space2.hf.space')),
    false,
    'Expected shared ZeroGPU circuit breaker to skip sibling Space 2'
  );
  assert.equal(health.isCoolingDown('hf-zerogpu'), true);
  assert.equal(health.isCoolingDown('pollinations-classic'), true);
});

test('Cloudflare Pages /api/illustrate validates phrase and serves Workers AI cartoons with 30-day cache headers', async () => {
  // Invalid phrase -> 400
  const badResp = await cfIllustrateGet({
    request: new Request('https://4words.app/api/illustrate?phrase=only.two'),
    env: {},
  });
  assert.equal(badResp.status, 400);

  // Valid phrase with mocked Workers AI binding -> 200 PNG + cache headers
  const fakePngB64 = makeFakePng('cf-pages').toString('base64');
  const okResp = await cfIllustrateGet({
    request: new Request('https://4words.app/api/illustrate?phrase=blue.rope.along.padlock&t=4&v=0'),
    env: {
      AI: {
        async run() {
          return { image: fakePngB64 };
        },
      },
    },
  });
  assert.equal(okResp.status, 200);
  assert.equal(okResp.headers.get('content-type'), 'image/png');
  assert.equal(okResp.headers.get('x-icon-provider'), 'cf-flux-2-klein');
  assert.equal(okResp.headers.get('x-icon-style'), CARTOON_STYLE_VERSION);
  assert.ok(okResp.headers.get('cache-control').includes('max-age=2592000'));
  const bytes = new Uint8Array(await okResp.arrayBuffer());
  assert.equal(detectImageMime(bytes), 'image/png');
});
