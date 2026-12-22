/**
 * Shared Free Iconic Cartoon Illustration Engine (Zero External Dependencies)
 *
 * Works identically in local Node 22 (`server.js`) AND Cloudflare Pages Functions
 * (`functions/api/illustrate.js`).
 *
 * Features:
 *   1. Exact 5-template v0.3 grammar (N1 V Adj N2, Adj N1 V N2, Adj1 Adj2 N Vi,
 *      Adj N1 Prep N2, N1 Prep Adj N2) with phonetic a/an, mass nouns, and
 *      past-tense -> present-participle (-ing) conversion for active visual scenes.
 *   2. Iconic, memorable cartoon style prompt: bold black ink outlines, clear
 *      unmistakable forms, vibrant cel-shaded flat colors, clean cream backdrop,
 *      zero text/watermarks.
 *   3. Multi-provider free failover cascade with health tracking & circuit breakers:
 *        - Provider 0: Cloudflare Workers AI (`env.AI` binding or REST API)
 *                      -> `@cf/black-forest-labs/flux-2-klein-4b` (512x512, ~26 neurons)
 *                      -> `@cf/black-forest-labs/flux-1-schnell` (4 steps)
 *        - Provider 1: Pollinations Unified API (`gen.pollinations.ai`, if key set)
 *        - Provider 2: Hugging Face Public Gradio Spaces pool (sequential, health-ordered,
 *                      shared ZeroGPU quota circuit breaker + per-space cooldowns):
 *                      Tongyi-MAI/Z-Image-Turbo, black-forest-labs/FLUX.1-schnell,
 *                      evalstate/flux1_schnell, black-forest-labs/FLUX.2-klein-4B,
 *                      multimodalart/FLUX.1-merged
 *        - Provider 3: Pollinations Classic keyless (`image.pollinations.ai`, 45s cooldown)
 *        - Provider 4: Dynamic AI Horde (`aihorde.net/api/v2`, live worker discovery +
 *                      negative prompt + fast fail on 403 KudosUpfront / impossible queue)
 *   4. Strict image magic-byte validation (PNG / JPEG / WebP) so error pages are never cached.
 */

export const CARTOON_STYLE_VERSION = 'c3';

// Complete irregular past-tense -> present-participle (-ing) map covering all
// 64 non-ed + irregular -ed verbs in the 4words v0.3 lexicon.
const IRREGULAR_PAST_TO_ING = new Map([
  // Non-ed transitive (verb.txt)
  ['ate', 'eating'],
  ['bought', 'buying'],
  ['broke', 'breaking'],
  ['brought', 'bringing'],
  ['built', 'building'],
  ['caught', 'catching'],
  ['chose', 'choosing'],
  ['drank', 'drinking'],
  ['drew', 'drawing'],
  ['drove', 'driving'],
  ['dug', 'digging'],
  ['flew', 'flying'],
  ['flung', 'flinging'],
  ['found', 'finding'],
  ['froze', 'freezing'],
  ['gave', 'giving'],
  ['grew', 'growing'],
  ['held', 'holding'],
  ['hid', 'hiding'],
  ['hung', 'hanging'],
  ['kept', 'keeping'],
  ['lit', 'lighting'],
  ['lost', 'losing'],
  ['made', 'making'],
  ['met', 'meeting'],
  ['overtook', 'overtaking'],
  ['rang', 'ringing'],
  ['rebuilt', 'rebuilding'],
  ['remade', 'remaking'],
  ['rode', 'riding'],
  ['sang', 'singing'],
  ['sank', 'sinking'],
  ['sent', 'sending'],
  ['shook', 'shaking'],
  ['sold', 'selling'],
  ['spun', 'spinning'],
  ['stole', 'stealing'],
  ['struck', 'striking'],
  ['swept', 'sweeping'],
  ['swung', 'swinging'],
  ['took', 'taking'],
  ['tore', 'tearing'],
  ['won', 'winning'],
  ['wore', 'wearing'],
  ['wove', 'weaving'],
  ['wrote', 'writing'],
  // Non-ed intransitive (verb_intr.txt)
  ['awoke', 'awaking'],
  ['burst', 'bursting'],
  ['clung', 'clinging'],
  ['crept', 'creeping'],
  ['fell', 'falling'],
  ['knelt', 'kneeling'],
  ['leapt', 'leaping'],
  ['ran', 'running'],
  ['rose', 'rising'],
  ['sat', 'sitting'],
  ['shone', 'shining'],
  ['shrank', 'shrinking'],
  ['slept', 'sleeping'],
  ['slid', 'sliding'],
  ['sprang', 'springing'],
  ['stood', 'standing'],
  ['swam', 'swimming'],
  ['woke', 'waking'],
  // Irregular -ed / spelling edge cases
  ['dyed', 'dyeing'],
  ['eyed', 'eyeing'],
  ['fed', 'feeding'],
  ['fled', 'fleeing'],
  ['led', 'leading'],
  ['skied', 'skiing'],
  ['sped', 'speeding'],
  ['tied', 'tying'],
  ['tiptoed', 'tiptoeing'],
  ['untied', 'untying'],
  // Common extras for external callers/tests
  ['bit', 'biting'],
  ['blew', 'blowing'],
  ['cut', 'cutting'],
  ['heard', 'hearing'],
  ['hit', 'hitting'],
  ['paid', 'paying'],
  ['put', 'putting'],
  ['read', 'reading'],
  ['saw', 'seeing'],
  ['set', 'setting'],
  ['shot', 'shooting'],
  ['spoke', 'speaking'],
  ['spent', 'spending'],
  ['stuck', 'sticking'],
  ['threw', 'throwing'],
  ['told', 'telling'],
]);

// Common uncountable / mass nouns where omitting "a/an" reads naturally in visual captions.
const MASS_NOUNS = new Set([
  'air', 'algae', 'amber', 'armor', 'ash', 'asphalt', 'bacon', 'bamboo', 'bark', 'basil',
  'beef', 'brass', 'bread', 'butter', 'caramel', 'cement', 'chalk', 'cheese', 'cider',
  'cinnamon', 'clay', 'cloth', 'clover', 'coal', 'cocoa', 'coffee', 'concrete', 'confetti',
  'copper', 'coral', 'corn', 'cotton', 'cream', 'crystal', 'denim', 'dew', 'dirt', 'dough',
  'dust', 'ebony', 'electricity', 'felt', 'fire', 'fleece', 'flour', 'foam', 'fog', 'foil',
  'frost', 'fudge', 'fur', 'garlic', 'ginger', 'glass', 'glitter', 'glue', 'gold', 'granite',
  'grass', 'gravel', 'gravy', 'hail', 'ham', 'hay', 'honey', 'ice', 'ink', 'iron', 'ivory',
  'ivy', 'jade', 'jam', 'juice', 'kelp', 'ketchup', 'lava', 'leather', 'lemonade', 'lightning',
  'linen', 'magic', 'marble', 'mayo', 'milk', 'mint', 'mist', 'moonlight', 'moss', 'mud',
  'music', 'mustard', 'nectar', 'oatmeal', 'oats', 'oil', 'paint', 'paper', 'pasta', 'peat',
  'pepper', 'pesto', 'plastic', 'plaster', 'pollen', 'popcorn', 'pork', 'porridge', 'pottery',
  'quartz', 'rain', 'rice', 'rubber', 'rubble', 'sage', 'salt', 'sand', 'sap', 'sauce',
  'seaweed', 'silk', 'silver', 'slate', 'sleet', 'slime', 'smoke', 'snow', 'soap', 'soda',
  'soil', 'soup', 'steam', 'steel', 'straw', 'sugar', 'sunlight', 'syrup', 'taffy', 'tea',
  'thunder', 'thyme', 'tin', 'tinsel', 'tofu', 'turf', 'twine', 'vanilla', 'velvet', 'vinegar',
  'water', 'wax', 'weather', 'wheat', 'wind', 'wire', 'wood', 'wool', 'yarn', 'yogurt',
]);

// Silent-h words that take "an"
const SILENT_H_WORDS = new Set(['heir', 'herb', 'honest', 'honor', 'honour', 'hour', 'hourly']);

// Vowel-letter words starting with consonant /j/ or /w/ sound that take "a"
const CONSONANT_SOUND_VOWEL_RE =
  /^(?:one|once|ouija|eu|ukulele|unanim|unicorn|unicycl|uniform|unify|union|unique|unisex|unit|univers|uranium|usab|usag|use[dfr]?|useful|useless|user|usual|utensil|utilit|utopia)/i;

export function articleFor(word) {
  const w = String(word || '').trim().toLowerCase();
  if (!w) return 'a';
  if (SILENT_H_WORDS.has(w)) return 'an';
  if (CONSONANT_SOUND_VOWEL_RE.test(w)) return 'a';
  return /^[aeiou]/.test(w) ? 'an' : 'a';
}

export function nounPhrase(noun, adj = null) {
  const n = String(noun || '').trim().toLowerCase();
  const a = adj ? String(adj).trim().toLowerCase() : null;
  if (MASS_NOUNS.has(n)) {
    return a ? `${a} ${n}` : n;
  }
  const lead = a || n;
  return a ? `${articleFor(lead)} ${a} ${n}` : `${articleFor(lead)} ${n}`;
}

export function doubleAdjNounPhrase(adj1, adj2, noun) {
  const n = String(noun || '').trim().toLowerCase();
  const a1 = String(adj1 || '').trim().toLowerCase();
  const a2 = String(adj2 || '').trim().toLowerCase();
  if (MASS_NOUNS.has(n)) {
    return `${a1} ${a2} ${n}`;
  }
  return `${articleFor(a1)} ${a1} ${a2} ${n}`;
}

/**
 * Convert a 4words past-tense verb into a vivid present participle (-ing)
 * so diffusion/flow models render the action live instead of statically.
 */
export function pastToParticiple(verb) {
  const v = String(verb || '').trim().toLowerCase();
  if (!v) return '';
  if (IRREGULAR_PAST_TO_ING.has(v)) return IRREGULAR_PAST_TO_ING.get(v);
  if (v.endsWith('ied')) return `${v.slice(0, -3)}ying`;
  if (v.endsWith('ed') && v.length > 3) return `${v.slice(0, -2)}ing`;
  return v;
}

/**
 * Turn a 4-word address + template (1..5) into a vivid, grammatical visual scene caption.
 *
 *   Template 1 (SVO-ObjAdj)  : N1 + V_tr + Adj + N2     -> "a weasel dragging an oval laser"
 *   Template 2 (SubjAdj-SVO) : Adj + N1 + V_tr + N2     -> "a golden owl watching a harbor"
 *   Template 3 (Royal-Intr)  : Adj1 + Adj2 + N + V_intr -> "a warm amber candle glowing"
 *   Template 4 (Spatial-L)   : Adj + N1 + Prep + N2     -> "a blue rope along a padlock"
 *   Template 5 (Spatial-R)   : N1 + Prep + Adj + N2     -> "an otter beside a mossy pond"
 */
export function buildSceneDescription(words, template = 1) {
  const [w0, w1, w2, w3] = words.map((w) => String(w || '').trim().toLowerCase());
  const t = Number(template) || 1;
  if (t === 2) {
    return `${nounPhrase(w1, w0)} ${pastToParticiple(w2)} ${nounPhrase(w3)}`;
  }
  if (t === 3) {
    return `${doubleAdjNounPhrase(w0, w1, w2)} ${pastToParticiple(w3)}`;
  }
  if (t === 4) {
    return `${nounPhrase(w1, w0)} ${w2} ${nounPhrase(w3)}`;
  }
  if (t === 5) {
    return `${nounPhrase(w0)} ${w1} ${nounPhrase(w3, w2)}`;
  }
  // Template 1 default: N1 + V_tr + Adj + N2
  return `${nounPhrase(w0)} ${pastToParticiple(w1)} ${nounPhrase(w3, w2)}`;
}

function subjectReinforcement(words, template = 1) {
  const [w0, w1, w2, w3] = words.map((w) => String(w || '').trim().toLowerCase());
  const t = Number(template) || 1;
  if (t === 2) {
    return `clearly showing both the ${w0} ${w1} and the ${w3}`;
  }
  if (t === 3) {
    return `clear unmistakable central ${w0} ${w1} ${w2} in motion`;
  }
  if (t === 4) {
    return `clearly showing both the ${w0} ${w1} and the ${w3} as two distinct objects`;
  }
  if (t === 5) {
    return `clearly showing both the ${w0} and the ${w2} ${w3} as two distinct elements`;
  }
  return `clearly showing both the ${w0} and the ${w2} ${w3}`;
}

// Subtle camera/composition cues for Redraw variants so each alternate feels genuinely fresh
// while staying firmly inside the same iconic bold-outline cartoon emblem language.
const VARIANT_CUES = [
  'centered die-cut sticker emblem',
  'playful dynamic three-quarter angle cartoon badge',
  'expressive lively storybook mascot composition',
  'chunky retro enamel-pin cartoon silhouette',
  'crisp Saturday-morning cartoon action pose',
];

/**
 * Build the iconic, memorable bold-outline cartoon prompt for a 4-word phrase.
 */
export function buildScenePrompt(words, template = 1, variant = 0) {
  const scene = buildSceneDescription(words, template);
  const reinforce = subjectReinforcement(words, template);
  const cue = VARIANT_CUES[Math.abs(Number(variant) || 0) % VARIANT_CUES.length];
  return (
    `Bold iconic cartoon illustration of ${scene}, ${reinforce}, ${cue}. ` +
    `Thick crisp black ink outlines, clear unmistakable shapes and simple forms, ` +
    `vibrant saturated flat cel-shaded cartoon colors, uncluttered single focal scene ` +
    `isolated on a clean warm cream background, memorable icon style, ` +
    `no text, no letters, no words, no speech bubbles, no watermark.`
  );
}

export function buildNegativePrompt() {
  return (
    'photorealistic, photograph, 3d render, painterly, watercolor wash, thin faint lines, ' +
    'sketchy messy lines, cluttered busy background, collage, split panel, text, letters, ' +
    'words, caption, label, watermark, signature, logo, faded washed-out pastel, blurry, noisy'
  );
}

export function deterministicSeed(str) {
  let h = 2166136261 >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return (h & 0x7fffffff) || 1;
}

/**
 * Inspect binary magic bytes to verify genuine image bytes and detect true MIME type.
 * Rejects HTML/JSON/text error pages or tiny corrupt buffers.
 */
export function detectImageMime(bytes) {
  if (!bytes || bytes.length < 256) return null;
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  // PNG: 89 50 4E 47 0D 0A 1A 0A
  if (
    u8[0] === 0x89 &&
    u8[1] === 0x50 &&
    u8[2] === 0x4e &&
    u8[3] === 0x47 &&
    u8[4] === 0x0d &&
    u8[5] === 0x0a &&
    u8[6] === 0x1a &&
    u8[7] === 0x0a
  ) {
    return 'image/png';
  }
  // JPEG: FF D8 FF
  if (u8[0] === 0xff && u8[1] === 0xd8 && u8[2] === 0xff) {
    return 'image/jpeg';
  }
  // WEBP: RIFF....WEBP
  if (
    u8[0] === 0x52 &&
    u8[1] === 0x49 &&
    u8[2] === 0x46 &&
    u8[3] === 0x46 &&
    u8[8] === 0x57 &&
    u8[9] === 0x45 &&
    u8[10] === 0x42 &&
    u8[11] === 0x50
  ) {
    return 'image/webp';
  }
  // GIF: GIF87a / GIF89a
  if (u8[0] === 0x47 && u8[1] === 0x49 && u8[2] === 0x46 && u8[3] === 0x38) {
    return 'image/gif';
  }
  return null;
}

export function extForMime(mime) {
  if (mime === 'image/png') return '.png';
  if (mime === 'image/jpeg') return '.jpg';
  if (mime === 'image/gif') return '.gif';
  return '.webp';
}

function base64ToUint8Array(b64) {
  const clean = String(b64 || '').replace(/^data:[^;]+;base64,/, '').trim();
  if (typeof Buffer !== 'undefined') {
    return new Uint8Array(Buffer.from(clean, 'base64'));
  }
  const bin = atob(clean);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/**
 * In-memory provider circuit-breaker & cooldown tracker.
 * Prevents repeatedly stalling on quota-exhausted or overloaded free providers.
 */
export class ProviderHealthTracker {
  constructor(nowFn = () => Date.now()) {
    this.now = nowFn;
    this.cooldowns = new Map(); // key -> { until, reason }
    this.latencies = new Map(); // key -> moving average ms
    this.failures = new Map(); // key -> consecutive failure count
  }

  isCoolingDown(key) {
    const entry = this.cooldowns.get(key);
    if (!entry) return false;
    if (this.now() >= entry.until) {
      this.cooldowns.delete(key);
      return false;
    }
    return true;
  }

  remainingCooldownSec(key) {
    const entry = this.cooldowns.get(key);
    if (!entry) return 0;
    return Math.max(0, Math.ceil((entry.until - this.now()) / 1000));
  }

  markSuccess(key, latencyMs) {
    this.cooldowns.delete(key);
    this.failures.set(key, 0);
    const prev = this.latencies.get(key);
    const next = prev === undefined ? latencyMs : prev * 0.65 + latencyMs * 0.35;
    this.latencies.set(key, next);
  }

  markCooldown(key, durationMs, reason = 'busy') {
    const until = this.now() + Math.max(1000, durationMs);
    const prev = this.cooldowns.get(key);
    if (!prev || until > prev.until) {
      this.cooldowns.set(key, { until, reason });
    }
  }

  markFailure(key, baseCooldownMs = 90_000, reason = 'error') {
    const count = (this.failures.get(key) || 0) + 1;
    this.failures.set(key, count);
    const backoff = Math.min(15 * 60_000, baseCooldownMs * Math.min(4, count));
    this.markCooldown(key, backoff, reason);
  }

  getLatency(key, fallbackMs = 10_000) {
    return this.latencies.get(key) ?? fallbackMs;
  }

  reset() {
    this.cooldowns.clear();
    this.latencies.clear();
    this.failures.clear();
  }
}

export const defaultHealthTracker = new ProviderHealthTracker();

// ---------------------------------------------------------------------------
// Provider 0: Cloudflare Workers AI (Binding `env.AI` OR REST API)
// ---------------------------------------------------------------------------

async function extractCloudflareImageBytes(result) {
  if (!result) return null;
  if (result instanceof Uint8Array) return result;
  if (result instanceof ArrayBuffer) return new Uint8Array(result);
  if (typeof result.image === 'string') return base64ToUint8Array(result.image);
  if (typeof result?.result?.image === 'string') return base64ToUint8Array(result.result.image);
  if (typeof ReadableStream !== 'undefined' && result instanceof ReadableStream) {
    const buf = await new Response(result).arrayBuffer();
    return new Uint8Array(buf);
  }
  return null;
}

export async function generateViaCloudflareBinding(aiBinding, prompt, seed) {
  if (!aiBinding || typeof aiBinding.run !== 'function') {
    throw new Error('Cloudflare AI binding unavailable');
  }
  const errors = [];

  // 1. Primary: FLUX.2-klein-4B at 512x512 (~26 neurons -> ~380 free images/day, 4 distilled steps)
  try {
    const form = new FormData();
    form.append('prompt', prompt);
    form.append('width', '512');
    form.append('height', '512');
    form.append('seed', String(seed));
    const formReq = new Response(form);
    const contentType = formReq.headers.get('content-type');
    const out = await aiBinding.run('@cf/black-forest-labs/flux-2-klein-4b', {
      multipart: {
        body: formReq.body,
        contentType,
      },
    });
    const bytes = await extractCloudflareImageBytes(out);
    const mime = detectImageMime(bytes);
    if (!mime) throw new Error('Invalid image bytes from flux-2-klein-4b');
    return { bytes, contentType: mime, provider: 'cf-flux-2-klein' };
  } catch (err) {
    errors.push(`flux-2-klein: ${err.message}`);
  }

  // 2. Secondary: FLUX.1-schnell (4 steps, standard JSON payload)
  try {
    const out = await aiBinding.run('@cf/black-forest-labs/flux-1-schnell', {
      prompt,
      steps: 4,
      seed,
    });
    const bytes = await extractCloudflareImageBytes(out);
    const mime = detectImageMime(bytes);
    if (!mime) throw new Error('Invalid image bytes from flux-1-schnell');
    return { bytes, contentType: mime, provider: 'cf-flux-1-schnell' };
  } catch (err) {
    errors.push(`flux-1-schnell: ${err.message}`);
  }

  throw new Error(`Cloudflare AI failed (${errors.join('; ')})`);
}

export async function generateViaCloudflareRest(
  { accountId, apiToken },
  prompt,
  seed,
  { fetchImpl = fetch } = {}
) {
  if (!accountId || !apiToken) throw new Error('Cloudflare REST credentials not configured');
  const base = `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(accountId)}/ai/run`;
  const auth = { Authorization: `Bearer ${apiToken}` };
  const errors = [];

  // 1. Primary: FLUX.2-klein-4B (multipart/form-data, 512x512)
  try {
    const form = new FormData();
    form.append('prompt', prompt);
    form.append('width', '512');
    form.append('height', '512');
    form.append('seed', String(seed));
    const resp = await fetchImpl(`${base}/@cf/black-forest-labs/flux-2-klein-4b`, {
      method: 'POST',
      headers: auth,
      body: form,
      signal: AbortSignal.timeout(22_000),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const ct = resp.headers.get('content-type') || '';
    const bytes = ct.includes('application/json')
      ? await extractCloudflareImageBytes(await resp.json())
      : new Uint8Array(await resp.arrayBuffer());
    const mime = detectImageMime(bytes);
    if (!mime) throw new Error('Invalid image bytes');
    return { bytes, contentType: mime, provider: 'cf-flux-2-klein' };
  } catch (err) {
    errors.push(`flux-2-klein: ${err.message}`);
  }

  // 2. Secondary: FLUX.1-schnell (JSON)
  try {
    const resp = await fetchImpl(`${base}/@cf/black-forest-labs/flux-1-schnell`, {
      method: 'POST',
      headers: { ...auth, 'Content-Type': 'application/json' },
      body: JSON.stringify({ prompt, steps: 4, seed }),
      signal: AbortSignal.timeout(22_000),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const ct = resp.headers.get('content-type') || '';
    const bytes = ct.includes('application/json')
      ? await extractCloudflareImageBytes(await resp.json())
      : new Uint8Array(await resp.arrayBuffer());
    const mime = detectImageMime(bytes);
    if (!mime) throw new Error('Invalid image bytes');
    return { bytes, contentType: mime, provider: 'cf-flux-1-schnell' };
  } catch (err) {
    errors.push(`flux-1-schnell: ${err.message}`);
  }

  throw new Error(`Cloudflare REST failed (${errors.join('; ')})`);
}

// ---------------------------------------------------------------------------
// Provider 1 & 3: Pollinations (Unified API w/ optional free key + Classic keyless)
// ---------------------------------------------------------------------------

function parseRetryAfterMs(resp, bodyText, defaultMs = 45_000) {
  const hdr = resp?.headers?.get?.('retry-after');
  if (hdr) {
    const sec = Number(hdr);
    if (Number.isFinite(sec) && sec > 0) return sec * 1000;
  }
  const m = String(bodyText || '').match(/retry after\s+(\d+)\s*s/i);
  if (m) return Math.max(10, Number(m[1])) * 1000;
  return defaultMs;
}

export async function generateViaPollinations(
  prompt,
  seed,
  { apiKey = null, fetchImpl = fetch } = {}
) {
  const encoded = encodeURIComponent(prompt);
  const url = apiKey
    ? `https://gen.pollinations.ai/image/${encoded}?model=flux&width=512&height=512&seed=${seed}&nologo=true`
    : `https://image.pollinations.ai/prompt/${encoded}?width=512&height=512&seed=${seed}&nologo=true`;
  const headers = { 'User-Agent': '4words.app/0.3 (+https://4words.foundation)' };
  if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

  const resp = await fetchImpl(url, {
    headers,
    signal: AbortSignal.timeout(22_000),
  });
  const bytes = new Uint8Array(await resp.arrayBuffer());
  if (!resp.ok) {
    const text = new TextDecoder().decode(bytes.subarray(0, 300));
    const err = new Error(`Pollinations HTTP ${resp.status}`);
    err.status = resp.status;
    err.retryAfterMs = parseRetryAfterMs(resp, text, resp.status === 402 ? 45_000 : 25_000);
    throw err;
  }
  const mime = detectImageMime(bytes);
  if (!mime) {
    const err = new Error('Pollinations returned non-image payload');
    err.retryAfterMs = 30_000;
    throw err;
  }
  return {
    bytes,
    contentType: mime,
    provider: apiKey ? 'pollinations-gen' : 'pollinations-classic',
  };
}

// ---------------------------------------------------------------------------
// Provider 2: Hugging Face Public Gradio Spaces Pool (Sequential + Smart SSE)
// ---------------------------------------------------------------------------

export function parseGradioSse(sseText) {
  let eventName = '';
  let completeData = null;
  let errorData = null;
  for (const rawLine of String(sseText || '').split('\n')) {
    const line = rawLine.trim();
    if (!line) continue;
    if (line.startsWith('event:')) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith('data:')) {
      const dataStr = line.slice(5).trim();
      if (eventName === 'complete') completeData = dataStr;
      else if (eventName === 'error') errorData = dataStr;
    }
  }
  if (errorData !== null) {
    const err = new Error(`Gradio error: ${errorData.slice(0, 220)}`);
    if (/zerogpu quota/i.test(errorData)) err.isZeroGpuQuota = true;
    if (errorData === 'null') err.isMaskedError = true;
    throw err;
  }
  if (!completeData) {
    throw new Error('Gradio stream ended without complete payload');
  }
  return JSON.parse(completeData);
}

export function extractGradioImageUrl(payload, baseUrl) {
  const walk = (node) => {
    if (!node) return null;
    if (typeof node === 'string') {
      if (/^https?:\/\//i.test(node) && /\.(png|jpe?g|webp|gif)(\?|$)/i.test(node)) return node;
      return null;
    }
    if (typeof node === 'object') {
      if (typeof node.url === 'string' && node.url) return node.url;
      if (typeof node.path === 'string' && node.path) {
        return `${baseUrl}/gradio_api/file=${node.path}`;
      }
      if (Array.isArray(node)) {
        for (const item of node) {
          const hit = walk(item);
          if (hit) return hit;
        }
      } else {
        for (const val of Object.values(node)) {
          const hit = walk(val);
          if (hit) return hit;
        }
      }
    }
    return null;
  };
  return walk(payload);
}

// Verified active fast cartoon-friendly Gradio Spaces ordered by speed & outline fidelity
export const HF_SPACES = [
  {
    id: 'hf-z-image-turbo',
    label: 'Z-Image-Turbo',
    subdomain: 'tongyi-mai-z-image-turbo',
    endpoint: 'generate',
    buildData: (prompt, seed) => [prompt, '1024x1024 ( 1:1 )', seed, 8, 3, false, []],
  },
  {
    id: 'hf-flux-1-schnell',
    label: 'FLUX.1-schnell',
    subdomain: 'black-forest-labs-flux-1-schnell',
    endpoint: 'infer',
    buildData: (prompt, seed) => [prompt, seed, false, 512, 512, 4],
  },
  {
    id: 'hf-evalstate-schnell',
    label: 'FLUX.1-schnell-mirror',
    subdomain: 'evalstate-flux1-schnell',
    endpoint: 'infer',
    buildData: (prompt, seed) => [prompt, seed, false, 512, 512, 4],
  },
  {
    id: 'hf-flux-2-klein',
    label: 'FLUX.2-klein-4B',
    subdomain: 'black-forest-labs-flux-2-klein-4b',
    endpoint: 'infer',
    buildData: (prompt, seed) => [prompt, [], 'Distilled (4 steps)', seed, false, 512, 512, 4, 1, false],
  },
  {
    id: 'hf-flux-1-merged',
    label: 'FLUX.1-merged',
    subdomain: 'multimodalart-flux-1-merged',
    endpoint: 'infer',
    buildData: (prompt, seed) => [prompt, seed, false, 512, 512, 3.5, 6],
  },
];

export async function generateViaGradioSpace(
  space,
  prompt,
  seed,
  { hfToken = null, fetchImpl = fetch } = {}
) {
  const baseUrl = `https://${space.subdomain}.hf.space`;
  const headers = { 'Content-Type': 'application/json' };
  const dlHeaders = {};
  if (hfToken) {
    headers.Authorization = `Bearer ${hfToken}`;
    dlHeaders.Authorization = `Bearer ${hfToken}`;
  }

  const callResp = await fetchImpl(`${baseUrl}/gradio_api/call/${space.endpoint}`, {
    method: 'POST',
    headers,
    body: JSON.stringify({ data: space.buildData(prompt, seed) }),
    signal: AbortSignal.timeout(12_000),
  });
  if (!callResp.ok) {
    const err = new Error(`${space.label} submit HTTP ${callResp.status}`);
    err.status = callResp.status;
    throw err;
  }
  const { event_id: eventId } = await callResp.json();
  if (!eventId) throw new Error(`${space.label} returned no event_id`);

  const sseResp = await fetchImpl(
    `${baseUrl}/gradio_api/call/${space.endpoint}/${encodeURIComponent(eventId)}`,
    { headers: dlHeaders, signal: AbortSignal.timeout(26_000) }
  );
  if (!sseResp.ok) {
    const err = new Error(`${space.label} stream HTTP ${sseResp.status}`);
    err.status = sseResp.status;
    throw err;
  }
  const sseText = await sseResp.text();
  const payload = parseGradioSse(sseText);
  const fileUrl = extractGradioImageUrl(payload, baseUrl);
  if (!fileUrl) throw new Error(`${space.label} payload missing image URL`);

  const imgResp = await fetchImpl(fileUrl, {
    headers: dlHeaders,
    signal: AbortSignal.timeout(15_000),
  });
  if (!imgResp.ok) throw new Error(`${space.label} download HTTP ${imgResp.status}`);
  const bytes = new Uint8Array(await imgResp.arrayBuffer());
  const mime = detectImageMime(bytes);
  if (!mime) throw new Error(`${space.label} returned invalid image bytes`);
  return { bytes, contentType: mime, provider: space.label };
}

// ---------------------------------------------------------------------------
// Provider 4: Dynamic AI Horde (Live Worker Discovery + Fast Fail)
// ---------------------------------------------------------------------------

// Safe, non-NSFW cartoon / illustration / general models allowed on AI Horde
export const SAFE_HORDE_MODELS = [
  'App Icon Diffusion',
  'Vector Art',
  'Comic-Diffusion',
  'Nova Flat XL',
  'ZavyChromaXL',
  'DreamShaper XL',
  'Quiet Goodnight XL',
  'SDXL 1.0',
  'AlbedoBase XL (SDXL)',
  'AlbedoBase XL 3.1',
  'Blank Canvas XL',
  'AAM XL',
  'Dreamshaper',
  'Flat-2D Animerge',
  '526Mix-Animated',
];

const SAFE_HORDE_SET = new Set(SAFE_HORDE_MODELS);
const hordeModelCache = { fetchedAt: 0, models: null };

async function pickActiveHordeModels({ fetchImpl = fetch, nowFn = () => Date.now() } = {}) {
  const now = nowFn();
  if (hordeModelCache.models && now - hordeModelCache.fetchedAt < 5 * 60_000) {
    return hordeModelCache.models;
  }
  try {
    const resp = await fetchImpl('https://aihorde.net/api/v2/status/models?type=image&model_state=known', {
      headers: { 'Client-Agent': '4words.app:0.3:https://4words.foundation' },
      signal: AbortSignal.timeout(6_000),
    });
    if (resp.ok) {
      const rows = await resp.json();
      const picked = rows
        .filter((m) => SAFE_HORDE_SET.has(m.name) && Number(m.count) >= 1)
        .sort((a, b) => (a.eta ?? 999) - (b.eta ?? 999) || (b.count ?? 0) - (a.count ?? 0))
        .slice(0, 5)
        .map((m) => m.name);
      if (picked.length > 0) {
        hordeModelCache.fetchedAt = now;
        hordeModelCache.models = picked;
        return picked;
      }
    }
  } catch {
    // Fall back to curated static defaults
  }
  return ['Vector Art', 'App Icon Diffusion', 'ZavyChromaXL', 'DreamShaper XL', 'SDXL 1.0'];
}

export async function generateViaAiHorde(
  prompt,
  seed,
  {
    apiKey = '0000000000',
    negativePrompt = buildNegativePrompt(),
    fetchImpl = fetch,
    sleepFn = (ms) => new Promise((r) => setTimeout(r, ms)),
    maxPolls = 18,
  } = {}
) {
  const models = await pickActiveHordeModels({ fetchImpl });
  const clientAgent = '4words.app:0.3:https://4words.foundation';
  const submitResp = await fetchImpl('https://aihorde.net/api/v2/generate/async', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      apikey: apiKey || '0000000000',
      'Client-Agent': clientAgent,
    },
    body: JSON.stringify({
      prompt: negativePrompt ? `${prompt} ### ${negativePrompt}` : prompt,
      models,
      nsfw: false,
      censor_nsfw: true,
      slow_workers: false,
      r2: true,
      shared: true,
      params: {
        width: 512,
        height: 512,
        steps: 16,
        sampler_name: 'k_euler_a',
        cfg_scale: 7,
        karras: false,
        seed: String(seed),
      },
    }),
    signal: AbortSignal.timeout(10_000),
  });

  if (!submitResp.ok) {
    const body = await submitResp.text().catch(() => '');
    const err = new Error(`AI Horde submit HTTP ${submitResp.status}`);
    err.status = submitResp.status;
    if (submitResp.status === 403 && /KudosUpfront/i.test(body)) {
      err.isKudosUpfront = true;
    }
    throw err;
  }

  const { id } = await submitResp.json();
  if (!id) throw new Error('AI Horde returned no job id');

  const cancelJob = () =>
    fetchImpl(`https://aihorde.net/api/v2/generate/status/${encodeURIComponent(id)}`, {
      method: 'DELETE',
      headers: { apikey: apiKey || '0000000000', 'Client-Agent': clientAgent },
      signal: AbortSignal.timeout(4_000),
    }).catch(() => {});

  for (let attempt = 0; attempt < maxPolls; attempt++) {
    await sleepFn(1500);
    const stResp = await fetchImpl(
      `https://aihorde.net/api/v2/generate/status/${encodeURIComponent(id)}`,
      { headers: { 'Client-Agent': clientAgent }, signal: AbortSignal.timeout(8_000) }
    );
    if (!stResp.ok) continue;
    const st = await stResp.json();
    if (st.faulted || st.is_possible === false) {
      await cancelJob();
      throw new Error(st.faulted ? 'AI Horde job faulted' : 'AI Horde has no eligible workers');
    }
    if (st.done && st.generations?.[0]?.img) {
      const imgField = st.generations[0].img;
      let bytes;
      if (imgField.startsWith('http')) {
        const dl = await fetchImpl(imgField, { signal: AbortSignal.timeout(15_000) });
        if (!dl.ok) throw new Error(`AI Horde image download HTTP ${dl.status}`);
        bytes = new Uint8Array(await dl.arrayBuffer());
      } else {
        bytes = base64ToUint8Array(imgField);
      }
      const mime = detectImageMime(bytes);
      if (!mime) throw new Error('AI Horde returned invalid image bytes');
      return {
        bytes,
        contentType: mime,
        provider: `AI Horde (${st.generations[0].model || 'SD'})`,
      };
    }
    // Fail fast if queue ETA is wildly long and not actively processing
    if (attempt >= 2 && !st.processing && Number(st.wait_time) > 75) {
      await cancelJob();
      throw new Error(`AI Horde queue too slow (ETA ${st.wait_time}s)`);
    }
  }

  await cancelJob();
  throw new Error('AI Horde timed out');
}

// ---------------------------------------------------------------------------
// Orchestrator: Failsafe Multi-Provider Cartoon Generation
// ---------------------------------------------------------------------------

/**
 * Generate a bold-outline iconic cartoon for a 4-word phrase using the
 * healthiest available free provider with automatic circuit-broken failover.
 */
export async function generateCartoonFailsafe(
  words,
  {
    template = 1,
    variant = 0,
    aiBinding = null,
    env = {},
    health = defaultHealthTracker,
    spaces = HF_SPACES,
    fetchImpl = fetch,
    sleepFn = (ms) => new Promise((r) => setTimeout(r, ms)),
  } = {}
) {
  const slug = `${words.join('-')}-t${template}-${CARTOON_STYLE_VERSION}${variant ? `-v${variant}` : ''}`;
  const scene = buildSceneDescription(words, template);
  const prompt = buildScenePrompt(words, template, variant);
  const seed = deterministicSeed(`${slug}:fourwords-cartoon`);
  const errors = [];
  let minRetrySec = 0;

  const noteCooldown = (sec) => {
    if (sec > 0 && (minRetrySec === 0 || sec < minRetrySec)) minRetrySec = sec;
  };

  // 0a. Cloudflare Workers AI Binding (Primary on Cloudflare Pages: 10,000 free Neurons/day)
  if (aiBinding && !health.isCoolingDown('cf-ai')) {
    const t0 = performance.now();
    try {
      const res = await generateViaCloudflareBinding(aiBinding, prompt, seed);
      health.markSuccess('cf-ai', performance.now() - t0);
      return { ...res, prompt, scene };
    } catch (err) {
      const isQuota = /quota|limit|neuron|429|exceeded/i.test(err.message);
      health.markCooldown('cf-ai', isQuota ? 15 * 60_000 : 60_000, err.message);
      errors.push(err.message);
    }
  } else if (aiBinding) {
    noteCooldown(health.remainingCooldownSec('cf-ai'));
  }

  // 0b. Optional Cloudflare Workers AI REST API (for local dev if CF_ACCOUNT_ID + CF_API_TOKEN set)
  const cfAccountId = env.CF_ACCOUNT_ID || env.CLOUDFLARE_ACCOUNT_ID || null;
  const cfApiToken = env.CF_API_TOKEN || env.CLOUDFLARE_API_TOKEN || null;
  if (!aiBinding && cfAccountId && cfApiToken && !health.isCoolingDown('cf-rest')) {
    const t0 = performance.now();
    try {
      const res = await generateViaCloudflareRest(
        { accountId: cfAccountId, apiToken: cfApiToken },
        prompt,
        seed,
        { fetchImpl }
      );
      health.markSuccess('cf-rest', performance.now() - t0);
      return { ...res, prompt, scene };
    } catch (err) {
      health.markCooldown('cf-rest', 120_000, err.message);
      errors.push(err.message);
    }
  }

  // 1. Optional Pollinations Unified API (fast & generous if POLLINATIONS_API_KEY is set)
  const pollKey = env.POLLINATIONS_API_KEY || null;
  if (pollKey && !health.isCoolingDown('pollinations-gen')) {
    const t0 = performance.now();
    try {
      const res = await generateViaPollinations(prompt, seed, { apiKey: pollKey, fetchImpl });
      health.markSuccess('pollinations-gen', performance.now() - t0);
      return { ...res, prompt, scene };
    } catch (err) {
      health.markCooldown('pollinations-gen', err.retryAfterMs || 60_000, err.message);
      errors.push(err.message);
    }
  }

  // 2. Hugging Face Public Gradio Spaces Pool (sequential, latency-sorted, ZeroGPU-aware)
  const hfToken = env.HF_TOKEN || env.HUGGINGFACE_TOKEN || null;
  if (!health.isCoolingDown('hf-zerogpu')) {
    // Rotate starting order mildly by recent latency while preserving quality preference
    const orderedSpaces = [...spaces].sort(
      (a, b) => health.getLatency(a.id, 9000) - health.getLatency(b.id, 9000)
    );
    let maskedNullErrors = 0;
    for (const space of orderedSpaces) {
      if (health.isCoolingDown('hf-zerogpu')) break;
      if (health.isCoolingDown(space.id)) {
        noteCooldown(health.remainingCooldownSec(space.id));
        continue;
      }
      const t0 = performance.now();
      try {
        const res = await generateViaGradioSpace(space, prompt, seed, { hfToken, fetchImpl });
        health.markSuccess(space.id, performance.now() - t0);
        return { ...res, prompt, scene };
      } catch (err) {
        if (err.isZeroGpuQuota) {
          // All anonymous ZeroGPU Spaces share an IP quota: trip shared breaker immediately
          health.markCooldown('hf-zerogpu', 10 * 60_000, 'ZeroGPU quota exhausted');
          errors.push(`${space.label}: ZeroGPU quota`);
          noteCooldown(600);
          break;
        }
        health.markFailure(space.id, 180_000, err.message);
        errors.push(`${space.label}: ${err.message}`);
        if (err.isMaskedError) {
          maskedNullErrors++;
          // Gradio 5 often masks shared ZeroGPU quota errors as `data: null`; fail fast after 2 consecutive
          if (maskedNullErrors >= 2) {
            health.markCooldown('hf-zerogpu', 2 * 60_000, 'ZeroGPU likely throttled');
            noteCooldown(120);
            break;
          }
        }
      }
    }
  } else {
    noteCooldown(health.remainingCooldownSec('hf-zerogpu'));
    errors.push(`HF Spaces cooling down (${health.remainingCooldownSec('hf-zerogpu')}s)`);
  }

  // 3. Pollinations Classic keyless (respects 45s per-IP cadence via cooldown tracker)
  if (!pollKey && !health.isCoolingDown('pollinations-classic')) {
    const t0 = performance.now();
    try {
      const res = await generateViaPollinations(prompt, seed, { apiKey: null, fetchImpl });
      health.markSuccess('pollinations-classic', performance.now() - t0);
      // Respect Classic API's 45s per-IP cooldown proactively so next click doesn't waste a 402 roundtrip
      health.markCooldown('pollinations-classic', 46_000, 'classic cadence');
      return { ...res, prompt, scene };
    } catch (err) {
      health.markCooldown('pollinations-classic', err.retryAfterMs || 45_000, err.message);
      noteCooldown(Math.ceil((err.retryAfterMs || 45_000) / 1000));
      errors.push(err.message);
    }
  } else if (!pollKey) {
    noteCooldown(health.remainingCooldownSec('pollinations-classic'));
  }

  // 4. Dynamic AI Horde (live worker discovery + fast fail on anonymous KudosUpfront)
  const hordeKey = env.AI_HORDE_API_KEY || '0000000000';
  if (!health.isCoolingDown('ai-horde')) {
    const t0 = performance.now();
    try {
      const res = await generateViaAiHorde(prompt, seed, {
        apiKey: hordeKey,
        fetchImpl,
        sleepFn,
      });
      health.markSuccess('ai-horde', performance.now() - t0);
      return { ...res, prompt, scene };
    } catch (err) {
      const cooldownMs = err.isKudosUpfront ? 5 * 60_000 : 120_000;
      health.markCooldown('ai-horde', cooldownMs, err.message);
      noteCooldown(Math.ceil(cooldownMs / 1000));
      errors.push(err.message);
    }
  } else {
    noteCooldown(health.remainingCooldownSec('ai-horde'));
  }

  const outErr = new Error(
    `Free cartoon generators are temporarily busy (${errors.slice(0, 3).join('; ') || 'all providers cooling down'})`
  );
  outErr.retryAfterSec = minRetrySec || 30;
  throw outErr;
}
