/**
 * Cloudflare Pages Function:
 *   GET /api/illustrate?phrase=w1.w2.w3.w4&t=1..5&v=0..19
 *
 * Free, high-reliability iconic bold-outline cartoon generator with multi-layer caching:
 *   1. Cloudflare Edge Cache (caches.default): 30-day TTL keyed by canonical phrase +
 *      template + variant + style version (`c2`) -> repeat requests cost 0 neurons & <50ms.
 *   2. Primary: Cloudflare Workers AI (`env.AI` binding, 10,000 free Neurons/day):
 *        - `@cf/black-forest-labs/flux-2-klein-4b` (512x512, ~26 neurons -> ~380 free/day)
 *        - `@cf/black-forest-labs/flux-1-schnell` (4 steps backup)
 *   3. Automatic failsafe failover (if Workers AI binding is absent or daily quota hits limit):
 *        - Pollinations Unified API (if `POLLINATIONS_API_KEY` env var is set)
 *        - Hugging Face Public Gradio Spaces pool (Z-Image-Turbo, FLUX.1-schnell, FLUX.2-klein)
 *        - Pollinations Classic keyless (with 45s cooldown)
 *        - Dynamic AI Horde (live worker discovery + fast fail)
 */

import {
  CARTOON_STYLE_VERSION,
  generateCartoonFailsafe,
} from '../../src/illustrate.js';

function jsonError(status, payload, extraHeaders = {}) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      ...extraHeaders,
    },
  });
}

export async function onRequestGet(context) {
  const reqUrl = new URL(context.request.url);
  const raw = (reqUrl.searchParams.get('phrase') || '').trim();
  const words = raw
    .toLowerCase()
    .split(/[^a-z]+/)
    .filter(Boolean);

  if (words.length !== 4 || !words.every((w) => /^[a-z]{3,12}$/.test(w))) {
    return jsonError(400, { error: 'Expected 4 valid lowercase words in phrase' });
  }

  const rawT = Number(reqUrl.searchParams.get('t') || '1');
  const template = rawT >= 1 && rawT <= 5 ? Math.trunc(rawT) : 1;
  const rawV = Number(reqUrl.searchParams.get('v') || '0');
  const variant = Number.isFinite(rawV) ? Math.max(0, Math.min(19, Math.trunc(rawV))) : 0;

  // Canonical Edge Cache key
  const cacheUrl = new URL(`${reqUrl.origin}/api/illustrate`);
  cacheUrl.searchParams.set('phrase', words.join('.'));
  cacheUrl.searchParams.set('t', String(template));
  cacheUrl.searchParams.set('v', String(variant));
  cacheUrl.searchParams.set('s', CARTOON_STYLE_VERSION);
  const cacheKey = new Request(cacheUrl.toString(), { method: 'GET' });
  const cache = typeof caches !== 'undefined' ? caches.default : null;

  if (cache) {
    const cached = await cache.match(cacheKey);
    if (cached) {
      const hit = new Response(cached.body, cached);
      hit.headers.set('X-Icon-Cache', 'HIT');
      return hit;
    }
  }

  try {
    const env = context.env || {};
    const { bytes, contentType, provider } = await generateCartoonFailsafe(words, {
      template,
      variant,
      aiBinding: env.AI || null,
      env,
    });

    const response = new Response(bytes, {
      status: 200,
      headers: {
        'Content-Type': contentType,
        'Cache-Control': 'public, max-age=2592000, stale-while-revalidate=604800',
        'X-Icon-Provider': provider,
        'X-Icon-Style': CARTOON_STYLE_VERSION,
        'X-Icon-Cache': 'MISS',
      },
    });

    if (cache && typeof context.waitUntil === 'function') {
      context.waitUntil(cache.put(cacheKey, response.clone()));
    }
    return response;
  } catch (err) {
    const retryAfterSec = Math.max(5, Number(err.retryAfterSec) || 30);
    return jsonError(
      503,
      {
        error: err.message || 'Illustration service temporarily busy',
        retryAfterSec,
      },
      { 'Retry-After': String(retryAfterSec) }
    );
  }
}
