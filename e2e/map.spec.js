import { expect, test } from '@playwright/test';

const MINIMAL_STYLE = {
  version: 8,
  name: 'test-blank',
  sources: {},
  layers: [
    {
      id: 'background',
      type: 'background',
      paint: { 'background-color': '#dfe8f5' },
    },
  ],
};

const MOCK_ROUTE_RESPONSE = (mode = 'driving') => ({
  provider: 'osm-de',
  mode,
  fallbackUsed: false,
  degraded: false,
  distanceM: 642,
  durationS: 486,
  geometry: {
    type: 'LineString',
    coordinates: [
      [-0.119543, 51.503324],
      [-0.1221, 51.5015],
      [-0.124625, 51.500729],
    ],
  },
  steps: [
    { instruction: 'Head west on Westminster Bridge', distanceM: 340, durationS: 250, type: 'depart', modifier: 'west' },
    { instruction: 'Turn slight right onto Bridge Street', distanceM: 302, durationS: 236, type: 'turn', modifier: 'slight right' },
    { instruction: 'Arrive at destination', distanceM: 0, durationS: 0, type: 'arrive', modifier: null },
  ],
});

function rectsOverlap(a, b, tolerance = 1) {
  return (
    a.x < b.x + b.width - tolerance &&
    a.x + a.width > b.x + tolerance &&
    a.y < b.y + b.height - tolerance &&
    a.y + a.height > b.y + tolerance
  );
}

function assertNoOverlap(a, b, nameA, nameB) {
  expect(
    rectsOverlap(a, b),
    `Expected "${nameA}" (${JSON.stringify(a)}) not to overlap "${nameB}" (${JSON.stringify(b)})`
  ).toBe(false);
}

async function stubExternalApis(page) {
  // Stub external map styles & tiles so tests are instant, offline-proof, and flake-free
  await page.route(/^https:\/\/(tiles\.openfreemap\.org|tile\.openstreetmap\.org|server\.arcgisonline\.com|a\.tile\.opentopomap\.org)/, (route) => {
    const url = route.request().url();
    if (url.includes('/styles/')) {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify(MINIMAL_STYLE),
      });
    }
    return route.fulfill({ status: 204, body: '' });
  });

  // Deterministic place search stub
  await page.route('**/api/search*', async (route) => {
    const url = new URL(route.request().url());
    const q = (url.searchParams.get('q') || '').toLowerCase();
    if (q.includes('london eye')) {
      return route.fulfill({
        status: 200,
        contentType: 'application/json',
        body: JSON.stringify({
          query: q,
          mode: 'places',
          provider: 'mock',
          fallbackUsed: false,
          degraded: false,
          results: [
            {
              kind: 'place',
              title: 'London Eye',
              subtitle: 'South Bank, London, UK',
              lat: 51.503324,
              lon: -0.119543,
            },
          ],
        }),
      });
    }
    return route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ query: q, mode: 'places', provider: 'mock', results: [] }),
    });
  });

  // Deterministic routing stub
  await page.route('**/api/route*', async (route) => {
    const url = new URL(route.request().url());
    const mode = url.searchParams.get('mode') || 'driving';
    return route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify(MOCK_ROUTE_RESPONSE(mode)),
    });
  });
}

async function openAndWaitHydrated(page) {
  const pageErrors = [];
  page.on('pageerror', (err) => pageErrors.push(err.message));

  await stubExternalApis(page);
  await page.goto('/');

  // Wait for offline codec hydration to resolve Big Ben into a real dotted 4-word phrase
  const phraseEl = page.locator('#phrase-text');
  await expect(phraseEl).toHaveText(/^[a-z]+\.[a-z]+\.[a-z]+\.[a-z]+$/);
  await expect(page.locator('#tier-badge')).toHaveCount(0);

  return { pageErrors, initialPhrase: (await phraseEl.textContent()).trim() };
}

test.describe('4words map & layout regression suite', () => {
  test('hydrates cleanly with zero control/FAB/sheet overlaps across viewports', async ({ page }, testInfo) => {
    const { pageErrors, initialPhrase } = await openAndWaitHydrated(page);
    const isMobile = testInfo.project.name.startsWith('mobile');
    const vp = page.viewportSize();

    // URL path reflects selected 4words address
    expect(new URL(page.url()).pathname).toBe(`/${initialPhrase}`);

    // Brand logo + 4words text links cleanly to root path "/"
    const brandLink = page.locator('a.brand');
    await expect(brandLink).toHaveAttribute('href', '/');
    await expect(brandLink.locator('.brand-icon')).toBeVisible();
    await expect(brandLink.locator('.brand-name')).toHaveText('4words');

    // No testing tier labels anywhere in the rendered page
    const bodyText = await page.locator('body').innerText();
    expect(bodyText).not.toMatch(/Prime Populated|Global Urban|Rural Habited|Wilderness & Ocean|Random prime|Random urban|Random rural|Random wild/i);
    await expect(page.locator('.tier-pill')).toHaveCount(0);

    // Zero horizontal viewport overflow
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow).toBeLessThanOrEqual(0);

    const searchBox = await page.locator('#search-form').boundingBox();
    const pillsBox = await page.locator('.explore-pills').boundingBox();
    const inspectorBox = await page.locator('#inspector').boundingBox();
    const locateBox = await page.locator('#locate-btn').boundingBox();
    const fabsBox = await page.locator('#map-fabs').boundingBox();

    expect(searchBox).not.toBeNull();
    expect(inspectorBox).not.toBeNull();
    expect(locateBox).not.toBeNull();

    // All primary chrome stays inside viewport bounds
    for (const [name, box] of [
      ['search-form', searchBox],
      ['inspector', inspectorBox],
      ['locate-btn', locateBox],
    ]) {
      expect(box.x, `${name} left clipped`).toBeGreaterThanOrEqual(0);
      expect(box.y, `${name} top clipped`).toBeGreaterThanOrEqual(0);
      expect(box.x + box.width, `${name} right clipped`).toBeLessThanOrEqual(vp.width + 1);
      expect(box.y + box.height, `${name} bottom clipped`).toBeLessThanOrEqual(vp.height + 1);
    }

    if (!isMobile) {
      // Desktop: regression check for Locate Me FAB vs MapLibre +/- zoom & attribution controls!
      const zoomCtrl = page.locator('.maplibregl-ctrl-group');
      const attribCtrl = page.locator('.maplibregl-ctrl-attrib');
      await expect(zoomCtrl).toBeVisible();

      const zoomBox = await zoomCtrl.boundingBox();
      const attribBox = await attribCtrl.boundingBox();
      const layersBox = await page.locator('#layer-switcher').boundingBox();

      assertNoOverlap(locateBox, zoomBox, 'locate-btn', 'maplibregl-ctrl-group');
      if (attribBox) assertNoOverlap(locateBox, attribBox, 'locate-btn', 'maplibregl-ctrl-attrib');
      expect(locateBox.y + locateBox.height).toBeLessThanOrEqual(zoomBox.y - 4);
      // Locate FAB and +/- zoom controls share the same clean right-hand column
      expect(Math.abs(locateBox.x - zoomBox.x)).toBeLessThanOrEqual(2);
      expect(Math.abs(locateBox.width - zoomBox.width)).toBeLessThanOrEqual(2);

      // Expanding the compact (i) attribution should dynamically push Locate FAB up with zero overlap
      const attribBtn = page.locator('.maplibregl-ctrl-attrib-button');
      if (await attribBtn.isVisible()) {
        await attribBtn.click();
        await page.waitForTimeout(250);
        const locateAfter = await page.locator('#locate-btn').boundingBox();
        const zoomAfter = await zoomCtrl.boundingBox();
        assertNoOverlap(locateAfter, zoomAfter, 'locate-btn (expanded attrib)', 'maplibregl-ctrl-group');
        await attribBtn.click();
      }

      // Desktop: search bar is wide enough that the entire placeholder fits without truncation
      const placeholderCheck = await page.locator('#search-input').evaluate((el) => {
        const style = getComputedStyle(el);
        const canvas = document.createElement('canvas');
        const ctx = canvas.getContext('2d');
        ctx.font = `${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
        const textWidth = ctx.measureText(el.placeholder).width;
        const innerWidth = el.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight);
        return { textWidth, innerWidth, placeholder: el.placeholder };
      });
      expect(
        placeholderCheck.innerWidth,
        `Placeholder "${placeholderCheck.placeholder}" (${placeholderCheck.textWidth.toFixed(1)}px) truncated inside ${placeholderCheck.innerWidth.toFixed(1)}px input`
      ).toBeGreaterThanOrEqual(placeholderCheck.textWidth + 4);

      // Top bar elements never collide on wide or narrow desktop
      assertNoOverlap(searchBox, pillsBox, 'search-form', 'explore-pills');
      assertNoOverlap(pillsBox, layersBox, 'explore-pills', 'layer-switcher');
      assertNoOverlap(searchBox, inspectorBox, 'search-form', 'inspector');

      // Narrow desktop / tablet breakpoints (960x720 and 820x720): zero overlap between search, explore pill, and layer switcher
      for (const width of [960, 820]) {
        await page.setViewportSize({ width, height: 720 });
        await page.waitForTimeout(150);
        assertNoOverlap(
          await page.locator('#search-form').boundingBox(),
          await page.locator('.explore-pills').boundingBox(),
          `search-form (${width}px)`,
          `explore-pills (${width}px)`
        );
        assertNoOverlap(
          await page.locator('.explore-pills').boundingBox(),
          await page.locator('#layer-switcher').boundingBox(),
          `explore-pills (${width}px)`,
          `layer-switcher (${width}px)`
        );
      }
    } else {
      // Mobile: iOS anti-zoom 16px input check
      const inputFontPx = await page.locator('#search-input').evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
      expect(inputFontPx).toBeGreaterThanOrEqual(16);

      // Mobile: FABs (Layers + Locate) sit cleanly above the bottom sheet and below explore pills
      await expect(page.locator('#layers-fab')).toBeVisible();
      assertNoOverlap(fabsBox, inspectorBox, 'map-fabs', 'inspector');
      assertNoOverlap(searchBox, pillsBox, 'search-form', 'explore-pills');
      assertNoOverlap(fabsBox, pillsBox, 'map-fabs', 'explore-pills');
      expect(fabsBox.y + fabsBox.height).toBeLessThanOrEqual(inspectorBox.y - 4);

      // Action buttons inside bottom sheet fit cleanly inside the screen width without overlapping
      const visibleActions = await page.locator('#inspector .action-row .action-btn:visible').all();
      expect(visibleActions.length).toBeGreaterThanOrEqual(3);
      const boxes = [];
      for (const btn of visibleActions) {
        const b = await btn.boundingBox();
        expect(b.x + b.width).toBeLessThanOrEqual(vp.width);
        for (const prev of boxes) assertNoOverlap(prev, b, 'action-btn', 'action-btn');
        boxes.push(b);
      }

      // Mobile bottom sheet collapses & expands cleanly via sheet handle
      await page.locator('#sheet-handle').click();
      await expect(page.locator('#inspector')).toHaveClass(/collapsed/);
      await page.waitForTimeout(260);
      const collapsedSheet = await page.locator('#inspector').boundingBox();
      const fabsCollapsed = await page.locator('#map-fabs').boundingBox();
      expect(collapsedSheet.height).toBeLessThan(inspectorBox.height);
      assertNoOverlap(fabsCollapsed, collapsedSheet, 'map-fabs (collapsed)', 'inspector (collapsed)');

      await page.locator('#sheet-handle').click();
      await expect(page.locator('#inspector')).not.toHaveClass(/collapsed/);

      // Mobile Layers FAB popover opens cleanly beside FAB without clipping or overlapping
      await page.locator('#layers-fab').click();
      await expect(page.locator('#layer-switcher')).toHaveClass(/open/);
      const popoverBox = await page.locator('#layer-switcher').boundingBox();
      const layersFabBox = await page.locator('#layers-fab').boundingBox();
      expect(popoverBox.x).toBeGreaterThanOrEqual(0);
      assertNoOverlap(popoverBox, layersFabBox, 'layer-switcher popover', 'layers-fab');
      await page.locator('.layer-btn[data-mode="satellite"]').click();
      await expect(page.locator('#layer-switcher')).not.toHaveClass(/open/);
    }

    expect(pageErrors).toEqual([]);
  });

  test('search resolves coordinates, Stage 5 word-order repair, places, and diagnostics', async ({ page }, testInfo) => {
    const { pageErrors } = await openAndWaitHydrated(page);
    const isMobile = testInfo.project.name.startsWith('mobile');

    // 1. Direct coordinates (Eiffel Tower)
    const input = page.locator('#search-input');
    await input.fill('48.85837, 2.29448');
    await page.locator('#search-btn').click();
    await expect(page.locator('#phrase-text')).toHaveText(/^[a-z]+\.[a-z]+\.[a-z]+\.[a-z]+$/);
    const eiffelPhrase = (await page.locator('#phrase-text').textContent()).trim();
    const w = eiffelPhrase.split('.');
    expect(w).toHaveLength(4);

    // 2. Stage 5 transposition repair (scramble word order)
    await input.fill(`${w[1]} ${w[0]} ${w[3]} ${w[2]}`);
    await page.locator('#search-btn').click();
    await expect(page.locator('#phrase-text')).toHaveText(eiffelPhrase);
    await expect(page.locator('#repair-banner')).toBeVisible();

    // 3. Place search via mocked /api/search
    await input.fill('London Eye');
    await page.locator('#search-btn').click();
    await expect(page.locator('#place-caption')).toContainText('London Eye');
    if (isMobile) {
      // Single unambiguous result auto-collapses dropdown on mobile
      await expect(page.locator('#results-card')).toBeHidden();
    }

    // 4. Explicit unmapped 4words syntax shows clear diagnostic without throwing
    await input.fill('notaword.fake.bad.xyz');
    await page.locator('#search-btn').click();
    await expect(page.locator('#search-diagnostic')).toBeVisible();
    await expect(page.locator('#search-status')).toContainText('Not a mapped 4words grid');

    expect(pageErrors).toEqual([]);
  });

  test('directions flow routes, switches modes, expands steps, swaps, and builds 1-click Google Maps link', async ({
    page,
  }, testInfo) => {
    const { pageErrors, initialPhrase } = await openAndWaitHydrated(page);
    const isMobile = testInfo.project.name.startsWith('mobile');
    const vp = page.viewportSize();

    // 1. Open Directions from inspector card
    await page.locator('#directions-btn').click();
    await expect(page.locator('#directions-card')).toBeVisible();
    await expect(page.locator('#search-form')).toBeHidden();
    await expect(page.locator('.explore-pills')).toBeHidden();
    await expect(page.locator('#dir-dest')).toHaveValue(initialPhrase);

    // On mobile, directions inputs use >=16px font to prevent iOS Safari zoom
    if (isMobile) {
      const originFont = await page.locator('#dir-origin').evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
      const destFont = await page.locator('#dir-dest').evaluate((el) => parseFloat(getComputedStyle(el).fontSize));
      expect(originFont).toBeGreaterThanOrEqual(16);
      expect(destFont).toBeGreaterThanOrEqual(16);
    }

    // 2. One-click Google Maps button is IMMEDIATELY ready even before typing a start point
    const gmapsLink = page.locator('#dir-gmaps-link');
    await expect(gmapsLink).toBeVisible();
    const initialHref = await gmapsLink.getAttribute('href');
    const u0 = new URL(initialHref);
    expect(u0.origin + u0.pathname).toBe('https://www.google.com/maps/dir/');
    expect(u0.searchParams.get('api')).toBe('1');
    expect(u0.searchParams.get('origin')).toBeNull();
    expect(u0.searchParams.get('destination')).toMatch(/^-?\d+\.\d+,-?\d+\.\d+$/);
    expect(u0.searchParams.get('travelmode')).toBe('driving');

    // 3. Enter origin place and route
    await page.locator('#dir-origin').fill('London Eye');
    await page.locator('#dir-go-btn').click();

    await expect(page.locator('#dir-metrics')).toBeVisible();
    await expect(page.locator('#dir-eta')).toHaveText('8 min');
    await expect(page.locator('#dir-dist')).toHaveText('642 m');
    await expect(page.locator('#dir-provider')).toHaveText('via OSM');

    // Google Maps link now includes BOTH origin & destination
    const routedHref = await gmapsLink.getAttribute('href');
    const u1 = new URL(routedHref);
    expect(u1.searchParams.get('origin')).toBe('51.503324,-0.119543');
    expect(u1.searchParams.get('destination')).toMatch(/^51\.5007/);

    // 4. Switch travel mode to Cycling -> Google Maps travelmode=bicycling
    await page.locator('.dir-mode-btn[data-dir-mode="cycling"]').click();
    await expect(page.locator('.dir-mode-btn[data-dir-mode="cycling"]')).toHaveClass(/active/);
    const bikeHref = await gmapsLink.getAttribute('href');
    expect(new URL(bikeHref).searchParams.get('travelmode')).toBe('bicycling');

    // 5. Expand turn-by-turn steps and verify card stays inside viewport without colliding with bottom sheet
    const stepsToggle = page.locator('#dir-steps-toggle');
    await expect(stepsToggle).toContainText('Steps (3)');
    await stepsToggle.click();
    await expect(page.locator('#dir-steps-list')).toBeVisible();
    await expect(page.locator('.dir-step-item')).toHaveCount(3);

    const dirCardBox = await page.locator('#directions-card').boundingBox();
    const sheetBox = await page.locator('#inspector').boundingBox();
    expect(dirCardBox.x + dirCardBox.width).toBeLessThanOrEqual(vp.width + 1);
    if (isMobile) {
      await expect(page.locator('#inspector')).toHaveClass(/collapsed/);
      assertNoOverlap(dirCardBox, sheetBox, 'directions-card (with steps)', 'inspector (collapsed)');
      const fabsBox = await page.locator('#map-fabs').boundingBox();
      assertNoOverlap(dirCardBox, fabsBox, 'directions-card (with steps)', 'map-fabs');
    }

    // 6. Swap origin <-> destination
    await page.locator('#dir-swap-btn').click();
    await expect(page.locator('#dir-origin')).toHaveValue(initialPhrase);
    await expect(page.locator('#dir-dest')).toHaveValue('London Eye');

    // 7. Close directions returns cleanly to search bar
    await page.locator('#dir-close-btn').click();
    await expect(page.locator('#directions-card')).toBeHidden();
    await expect(page.locator('#search-form')).toBeVisible();
    await expect(page.locator('.explore-pills')).toBeVisible();

    expect(pageErrors).toEqual([]);
  });

  test('Take me somewhere! button jumps to a random place and brand link returns to root', async ({ page }) => {
    const { pageErrors, initialPhrase } = await openAndWaitHydrated(page);

    const pills = page.locator('.explore-pills .pill-btn');
    await expect(pills).toHaveCount(1);
    await expect(pills.first()).toHaveText('Take me somewhere!');

    await pills.first().click();
    await expect(page.locator('#phrase-text')).toHaveText(/^[a-z]+\.[a-z]+\.[a-z]+\.[a-z]+$/);
    await expect(page.locator('#phrase-text')).not.toHaveText(initialPhrase);
    await expect(page.locator('#place-caption')).toBeHidden();
    await expect(page.locator('.tier-pill')).toHaveCount(0);

    // Clicking the 4words brand link navigates back to root "/" and re-hydrates cleanly
    await Promise.all([
      page.waitForURL((url) => url.pathname === '/' || url.pathname === `/${initialPhrase}`),
      page.locator('a.brand').click(),
    ]);
    await expect(page.locator('#phrase-text')).toHaveText(initialPhrase);

    expect(pageErrors).toEqual([]);
  });

  test('opt-in Cartoon button draws to the right of the 4 words section, enlarges, redraws, and handles errors', async ({
    page,
  }, testInfo) => {
    const pageErrors = [];
    page.on('pageerror', (err) => pageErrors.push(err.message));

    await stubExternalApis(page);

    const TINY_PNG = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
      'base64'
    );
    const requestedUrls = [];
    let failNext = false;
    await page.route('**/api/illustrate*', async (route) => {
      const reqUrl = route.request().url();
      requestedUrls.push(reqUrl);
      if (failNext) {
        failNext = false;
        return route.fulfill({
          status: 503,
          contentType: 'application/json',
          body: JSON.stringify({ error: 'Busy', retryAfterSec: 15 }),
        });
      }
      return route.fulfill({
        status: 200,
        contentType: 'image/png',
        headers: { 'X-Icon-Provider': 'cf-flux-2-klein' },
        body: TINY_PNG,
      });
    });

    await page.goto('/');
    const phraseEl = page.locator('#phrase-text');
    await expect(phraseEl).toHaveText(/^[a-z]+\.[a-z]+\.[a-z]+\.[a-z]+$/);
    const initialPhrase = (await phraseEl.textContent()).trim();
    const isMobile = testInfo.project.name.startsWith('mobile');

    // 1. Strictly on-demand: never auto-invoked on place load, and create button sits on the RIGHT
    expect(requestedUrls).toHaveLength(0);
    await expect(page.locator('#icon-frame')).toBeHidden();
    await expect(page.locator('#icon-regen')).toBeHidden();
    await expect(page.locator('#illustrate-btn')).toBeVisible();

    const bodyBoxBefore = await page.locator('.inspector-body').boundingBox();
    const createBtnBox = await page.locator('#illustrate-btn').boundingBox();
    expect(createBtnBox.x).toBeGreaterThanOrEqual(bodyBoxBefore.x + bodyBoxBefore.width - 1);
    assertNoOverlap(bodyBoxBefore, createBtnBox, 'inspector-body', 'illustrate-btn');

    // 2. Click Cartoon -> draws v=0 and shows thumbnail + Redraw button on the RIGHT of the 4 words section
    await page.locator('#illustrate-btn').click();
    await expect(page.locator('#illustrate-btn')).toBeHidden();
    await expect(page.locator('#icon-frame')).toBeVisible();
    await expect(page.locator('#scene-icon')).toBeVisible();
    await expect(page.locator('#icon-regen')).toBeVisible();
    await expect(page.locator('#icon-regen-label')).toHaveText('Redraw');
    expect(requestedUrls).toHaveLength(1);
    const u0 = new URL(requestedUrls[0]);
    expect(u0.searchParams.get('v')).toBe('0');
    expect(Number(u0.searchParams.get('t'))).toBeGreaterThanOrEqual(1);
    expect(Number(u0.searchParams.get('t'))).toBeLessThanOrEqual(5);

    const bodyBox = await page.locator('.inspector-body').boundingBox();
    const iconBox = await page.locator('#icon-frame').boundingBox();
    const regenBox = await page.locator('#icon-regen').boundingBox();
    expect(iconBox.x).toBeGreaterThanOrEqual(bodyBox.x + bodyBox.width - 1);
    expect(regenBox.x).toBeGreaterThanOrEqual(bodyBox.x + bodyBox.width - 1);
    assertNoOverlap(bodyBox, iconBox, 'inspector-body', 'icon-frame');
    assertNoOverlap(bodyBox, regenBox, 'inspector-body', 'icon-regen');
    assertNoOverlap(iconBox, regenBox, 'icon-frame', 'icon-regen');

    if (isMobile) {
      await page.waitForTimeout(100);
      assertNoOverlap(
        await page.locator('#map-fabs').boundingBox(),
        await page.locator('#inspector').boundingBox(),
        'map-fabs (with cartoon)',
        'inspector (with cartoon)'
      );
    }

    // 3. Click right-side Redraw button -> requests v=1 cleanly
    await page.locator('#icon-regen').click();
    await expect.poll(() => requestedUrls.length).toBe(2);
    expect(new URL(requestedUrls[1]).searchParams.get('v')).toBe('1');

    // 4. Tap thumbnail to open lightbox modal, test redraw failure + Escape close
    await page.locator('#icon-frame').click();
    await expect(page.locator('#icon-modal')).toBeVisible();
    await expect(page.locator('#modal-caption')).toHaveText(initialPhrase);
    await expect(page.locator('#modal-sub')).toContainText('cf-flux-2-klein');

    failNext = true;
    await page.locator('#modal-regen-btn').click();
    await expect(page.locator('#failover-toast')).toBeVisible();
    await expect(page.locator('#failover-toast')).toContainText('15s');
    await expect(page.locator('#scene-icon')).toBeVisible();

    await page.keyboard.press('Escape');
    await expect(page.locator('#icon-modal')).toBeHidden();

    expect(pageErrors).toEqual([]);
  });
});
