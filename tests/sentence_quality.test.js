import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { FourWordsCodec } from '../src/core/codec.js';
import { TierMask } from '../src/core/mask.js';
import { NeuralFourTemplatePacker } from '../src/core/packer.js';
import {
  computeStructuralTopBottom,
  diagnosePhrase,
  loadLexiconResources,
  summarizeCohort,
} from '../src/eval/sentence_metrics.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const GEN_DIR = path.join(ROOT, 'data/generated');
const EVAL_DIR = path.join(ROOT, 'data/eval');

const res = loadLexiconResources(ROOT);
const mask = new TierMask(fs.readFileSync(path.join(GEN_DIR, 'tier_mask.bin')));
const packer = new NeuralFourTemplatePacker(fs.readFileSync(path.join(GEN_DIR, 'neural_tables.bin')));
const phonemes = fs.readFileSync(path.join(GEN_DIR, 'phonemes.tsv'), 'utf8');
const codec = new FourWordsCodec({
  preps: res.preps,
  advs: res.advs,
  adjs: res.adjs,
  verbs: res.verbs,
  verbsIntr: res.verbsIntr,
  nouns: res.nouns,
  mask,
  packer,
  phonemes,
});

const habitedControlPath = path.join(EVAL_DIR, 'habited_control_1000.json');
const habitedControl = JSON.parse(fs.readFileSync(habitedControlPath, 'utf8'));
const neuralBenchmarkPath = path.join(EVAL_DIR, 'habited_sentence_benchmark.json');
const baselineV01Path = path.join(EVAL_DIR, 'baseline_v01_snapshot.json');
const baselineV01 = fs.existsSync(baselineV01Path) ? JSON.parse(fs.readFileSync(baselineV01Path, 'utf8')) : null;

const { top1000, bottom1000 } = computeStructuralTopBottom(res, packer, { k: 1000, maxPerWord: 10 });
const controlT1ADiags = habitedControl.habited.map((g) => {
  const enc = codec.encodeGridId(g.gridId, false);
  return diagnosePhrase(enc.indices, res, packer);
});
const controlT1BDiags = (habitedControl.rural || []).map((g) => {
  const enc = codec.encodeGridId(g.gridId, false);
  return diagnosePhrase(enc.indices, res, packer);
});

const topSummary = summarizeCohort(top1000);
const ctrlSummary = summarizeCohort(controlT1ADiags);
const ruralSummary = controlT1BDiags.length ? summarizeCohort(controlT1BDiags) : null;
const botSummary = summarizeCohort(bottom1000);

test('locked 1,000-grid Tier 1A (Populated) & 1,000-grid Tier 1B (Rural) control groups round-trip cleanly', () => {
  assert.equal(habitedControl.habited.length, 1000);
  const seenGridIds = new Set();

  for (const g of habitedControl.habited) {
    assert.ok(!seenGridIds.has(g.gridId), `Duplicate Tier 1A control gridId: ${g.gridId}`);
    seenGridIds.add(g.gridId);

    const enc = codec.encodeGridId(g.gridId, false);
    assert.equal(enc.tier, 1, `Tier 1A control grid ${g.gridId} is not Tier 1`);
    if (enc.template !== 3) assert.notEqual(enc.indices.n1, enc.indices.n2, `N1 == N2 at ${g.gridId}`);
    assert.equal(packer.classifyTuple(enc.indices).tier, 1);

    const dec = codec.decode(enc.phrase);
    assert.ok(dec, `Failed to decode ${enc.phrase}`);
    assert.equal(dec.gridId, enc.gridId);
  }

  if (habitedControl.rural) {
    assert.equal(habitedControl.rural.length, 1000);
    for (const g of habitedControl.rural) {
      const enc = codec.encodeGridId(g.gridId, false);
      assert.equal(enc.tier, 2, `Tier 1B rural control grid ${g.gridId} is not Tier 2`);
      const dec = codec.decode(enc.phrase);
      assert.ok(dec, `Failed to decode rural ${enc.phrase}`);
      assert.equal(dec.gridId, enc.gridId);
    }
  }
});

test('Top 1,000 / 1,000-Grid Control / Bottom 1,000 Tier 1A sentence-ness suite spans all 4 templates with strict monotonicity', () => {
  assert.equal(top1000.length, 1000, `Expected 1000 top sentences, got ${top1000.length}`);
  assert.equal(bottom1000.length, 1000, `Expected 1000 bottom sentences, got ${bottom1000.length}`);

  for (const [label, cohort] of [
    ['Top 1,000', top1000],
    ['Bottom 1,000', bottom1000],
  ]) {
    const seen = new Set();
    for (const row of cohort) {
      assert.ok(!seen.has(row.phrase), `Duplicate phrase in ${label}: ${row.phrase}`);
      seen.add(row.phrase);
      if (row.template !== 3) assert.notEqual(row.indices.n1, row.indices.n2, `N1 == N2 in ${label}: ${row.phrase}`);
      const packed = packer.packTuple(row.indices);
      assert.equal(packed.tier, 1, `${label} phrase did not pack into Tier 1A: ${row.phrase}`);
    }
  }

  assert.ok(
    topSummary.scoreMean > ctrlSummary.scoreMean && ctrlSummary.scoreMean > botSummary.scoreMean,
    `Expected monotonic ordering Top (${topSummary.scoreMean}) > Control (${ctrlSummary.scoreMean}) > Bottom (${botSummary.scoreMean})`
  );

  // Confirm all 4 POS-disjoint templates are active in the Tier 1A Control Group
  for (const t of [1, 2, 3, 4]) {
    assert.ok(ctrlSummary.templateCounts[t] > 0, `Expected Template ${t} to appear in Tier 1A Control Group`);
  }

  // Zero structural clashes by construction in Tier 1A!
  assert.equal(ctrlSummary.inanimateAgentClashPct, 0, 'Expected 0.0% inanimate-agentive clashes in Tier 1A');
  assert.equal(ctrlSummary.predicativeAdjClashPct, 0, 'Expected 0.0% predicative adjective clashes in Tier 1A');
  assert.equal(ctrlSummary.nonNpVerbClashPct, 0, 'Expected 0.0% non-NP verb clashes in Tier 1A');
  assert.equal(ctrlSummary.sameRootClashPct, 0, 'Expected 0.0% same-root echo clashes in Tier 1A');
  assert.ok(ctrlSummary.clashFreePct >= 99.0, `Expected >=99% clash-free Tier 1A sentences, got ${ctrlSummary.clashFreePct}%`);

  console.log('\n  [v0.2 Sentence-ness, Mental Imagery & Speech Clarity — Top 1,000 / Control 1,000 / Bottom 1,000]');
  const rowsToPrint = [
    ['Top 1,000 (Tier 1A)', topSummary],
    ['Control 1k (Tier 1A)', ctrlSummary],
    ...(ruralSummary ? [['Rural Ctrl (Tier 1B)', ruralSummary]] : []),
    ['Bottom 1,000 (T1A)', botSummary],
  ];
  for (const [label, s] of rowsToPrint) {
    console.log(
      `    ${label.padEnd(21)} | Img=${String(s.mentalImageryMean).padStart(4)}/100 (vivid ${String(s.vividImageryPct).padStart(5)}%) | ` +
        `Speech=${String(s.speechClarityMean).padStart(4)}/100 | ClashFree=${String(s.clashFreePct).padStart(5)}% | ` +
        `Conc=${s.avgNounConc.toFixed(2)} (SD ${s.avgConcSd.toFixed(2)}) | Syl=${s.avgSyllables.toFixed(2)}`
    );
  }
  console.log(`    Top 5    : ${top1000.slice(0, 5).map((r) => r.phrase).join(' | ')}`);
  console.log(`    Bottom 5 : ${bottom1000.slice(0, 5).map((r) => r.phrase).join(' | ')}`);
});

test('Mental Imagery Test: Tier 1A achieves vivid concrete visual scenes and massively beats v0.1 baseline', () => {
  // Primary Mental Imagery guarantees for Tier 1A Populated & Visited Earth
  assert.ok(
    ctrlSummary.mentalImageryMean >= 80.0,
    `Expected Tier 1A Mental Imagery mean >= 80/100, got ${ctrlSummary.mentalImageryMean}`
  );
  assert.ok(
    ctrlSummary.vividImageryPct >= 75.0,
    `Expected >= 75% of Tier 1A addresses to score Vivid (>=75/100), got ${ctrlSummary.vividImageryPct}%`
  );
  assert.ok(
    ctrlSummary.weakImageryPct <= 1.0,
    `Expected <= 1% weak-imagery (<50/100) Tier 1A addresses, got ${ctrlSummary.weakImageryPct}%`
  );
  assert.ok(
    ctrlSummary.avgNounConc >= 4.35,
    `Expected Tier 1A avg Brysbaert concreteness >= 4.35/5.0, got ${ctrlSummary.avgNounConc}`
  );
  assert.ok(
    ctrlSummary.avgConcSd <= 0.90,
    `Expected Tier 1A avg Brysbaert Conc.SD <= 0.90 (high rater visual consensus), got ${ctrlSummary.avgConcSd}`
  );

  // Strict monotonicity on Mental Imagery too!
  assert.ok(
    topSummary.mentalImageryMean > ctrlSummary.mentalImageryMean &&
      ctrlSummary.mentalImageryMean > botSummary.mentalImageryMean,
    `Expected Mental Imagery Top (${topSummary.mentalImageryMean}) > Control (${ctrlSummary.mentalImageryMean}) > Bottom (${botSummary.mentalImageryMean})`
  );

  // Explicit improvement verification against locked v0.1-alpha snapshot
  if (baselineV01?.structural) {
    const v01Ctrl = baselineV01.structural.control1000;
    const v01Bot = baselineV01.structural.bottom1000;
    assert.ok(
      ctrlSummary.mentalImageryMean > v01Ctrl.mentalImageryMean + 12,
      `Expected > +12 pt Mental Imagery gain over v0.1 (${v01Ctrl.mentalImageryMean} -> ${ctrlSummary.mentalImageryMean})`
    );
    assert.ok(
      botSummary.mentalImageryMean > v01Bot.mentalImageryMean + 30,
      `Expected > +30 pt Bottom-1,000 Mental Imagery floor lift over v0.1 (${v01Bot.mentalImageryMean} -> ${botSummary.mentalImageryMean})`
    );
    assert.ok(
      ctrlSummary.vividImageryPct > v01Ctrl.vividImageryPct + 35,
      `Expected > +35 pp Vivid Scene rate gain over v0.1 (${v01Ctrl.vividImageryPct}% -> ${ctrlSummary.vividImageryPct}%)`
    );
  }
});

test('Speech & Communication Clarity Test: 0% cross-slot homophones, crisp syllables & speech-ready vocabulary', () => {
  assert.equal(ctrlSummary.crossHomophonePct, 0, 'Expected 0.0% cross-slot homophones in Tier 1A Control');
  assert.equal(topSummary.crossHomophonePct, 0, 'Expected 0.0% cross-slot homophones in Tier 1A Top 1,000');
  assert.equal(botSummary.crossHomophonePct, 0, 'Expected 0.0% cross-slot homophones in Tier 1A Bottom 1,000');
  assert.ok(
    ctrlSummary.speechClarityMean >= 80.0,
    `Expected Tier 1A Speech Clarity mean >= 80/100, got ${ctrlSummary.speechClarityMean}`
  );
  assert.ok(
    ctrlSummary.trickySpellingPct <= 12.0,
    `Expected tricky spelling rate <= 12%, got ${ctrlSummary.trickySpellingPct}%`
  );
  assert.ok(
    ctrlSummary.avgSyllables <= 2.05,
    `Expected Tier 1A avg syllables <= 2.05, got ${ctrlSummary.avgSyllables}`
  );
  assert.equal(ctrlSummary.sameRootClashPct, 0, 'Expected 0.0% same-root acoustic echoes');
});

test('Neural GPT-2 Fluency & Visual-Caption Depictability benchmark artifact (when present) is 100% live-verified', () => {
  if (!fs.existsSync(neuralBenchmarkPath)) {
    return;
  }
  const bench = JSON.parse(fs.readFileSync(neuralBenchmarkPath, 'utf8'));
  if (!String(bench.version || '').startsWith('v0.2')) {
    return; // Legacy v0.1 artifact prior to running `npm run eval:sentences`
  }

  assert.equal(bench.top1000.length, 1000);
  assert.equal(bench.control1000.length, 1000);
  assert.equal(bench.bottom1000.length, 1000);

  for (const [label, list, expectedTier] of [
    ['neural top1000', bench.top1000, 1],
    ['neural control1000', bench.control1000, 1],
    ['neural bottom1000', bench.bottom1000, 1],
  ]) {
    for (const row of list) {
      const words = codec.tupleToWords(row.indices);
      assert.equal(
        words.join(' '),
        row.phrase,
        `Stale wordlists vs ${label} artifact: run \`npm run eval:sentences\` to regenerate`
      );
      assert.equal(packer.packTuple(row.indices).tier, expectedTier);
    }
  }

  assert.ok(bench.summary.top1000.totalLpMean > bench.summary.control1000.totalLpMean);
  assert.ok(bench.summary.control1000.totalLpMean > bench.summary.bottom1000.totalLpMean);
  assert.ok(bench.summary.top1000.visualLpMean > bench.summary.control1000.visualLpMean);
  assert.ok(bench.summary.control1000.visualLpMean > bench.summary.bottom1000.visualLpMean);

  console.log('\n  [Neural GPT-2 Fluency & Visual-Caption Depictability (data/eval/habited_sentence_benchmark.json)]');
  for (const [label, s] of [
    ['Top 1,000 (T1A)', bench.summary.top1000],
    ['Control 1,000 (T1A)', bench.summary.control1000],
    ...(bench.summary.ruralControl1000 ? [['Rural Ctrl 1k (T1B)', bench.summary.ruralControl1000]] : []),
    ['Bottom 1,000 (T1A)', bench.summary.bottom1000],
  ]) {
    console.log(
      `    ${label.padEnd(21)} | logP=${String(s.totalLpMean).padStart(7)} (med ${String(s.totalLpMedian).padStart(7)}) | ` +
        `medPPL=${String(s.medianPpl).padStart(7)} | visualLogP=${String(s.visualLpMean).padStart(7)} (visPPL=${String(s.visualMedianPpl).padStart(6)})`
    );
  }
});
