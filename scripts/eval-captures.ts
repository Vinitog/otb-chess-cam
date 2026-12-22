#!/usr/bin/env node
/**
 * Offline Capture Replay & Shadow Comparison Evaluator (ADR-002 Pillar D)
 *
 * Evaluates production `computeBoardOuterHaloMetrics` (outer-halo hand deferral),
 * `localSignals.wouldShadowVeto` (Phase 3 neural shadow veto telemetry), and
 * Primary vs. Shadow VLM comparison metrics (`shadow`, `shadowComparison`, `shadowStatus`)
 * across saved GCS debug captures (`frame.jpg` + `result.json`).
 *
 * Usage:
 *   node --experimental-strip-types scripts/eval-captures.ts --dir <captures-dir>
 *   node --experimental-strip-types scripts/eval-captures.ts --gcs-date 2026-12-22
 *   node --experimental-strip-types scripts/eval-captures.ts --gcs-days 7
 *
 * Requirements: Python 3 with Pillow (`PIL`) on PATH for JPEG decoding.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { execFileSync } from 'node:child_process';
import {
  computeBoardCropRect,
  computeBoardOuterHaloMetrics,
  computeUprightPanelRotationDeg,
  HALO_QUARTER_HAND_THRESHOLD,
  HALO_RIM_HAND_THRESHOLD,
  HALO_SHADOW_DLUMA_THRESHOLD,
  HALO_SHADOW_RIM_THRESHOLD,
  type BoardOuterHaloMetrics,
  type VlmLocalSignals,
  type VlmShadowComparison,
  type VlmShadowResult,
} from '../src/cv/vlmCalibration.ts';
import type { BoardCorners, NormalizedPoint } from '../src/types/index.ts';
import type { ImageDataLike } from '../src/cv/wakeOnMotion.ts';

interface CaptureResultJson {
  savedAt?: string;
  imageObject?: string;
  requestId?: string;
  mode?: string;
  triggerReason?: string | null;
  gameId?: string | null;
  model?: string;
  latencyMs?: number;
  boardVisible?: boolean;
  verdict?: string | null;
  detectedUci?: string | null;
  handPresent?: boolean;
  corners?: BoardCorners | null;
  fenPlacement?: string | null;
  matchesExpected?: boolean | null;
  pendingOpponentMove?: string | null;
  changedSquaresHint?: string[] | null;
  hasBeforeAfterSplit?: boolean;
  fallbackUsed?: boolean;
  fallbackFromModel?: string | null;
  usage?: {
    promptTokens?: number;
    completionTokens?: number;
    totalTokens?: number;
    costUsd?: number | null;
  } | null;
  localSignals?: VlmLocalSignals | null;
  shadowAttempted?: boolean;
  shadowStatus?: string | null;
  shadow?: VlmShadowResult | null;
  shadowComparison?: VlmShadowComparison | null;
}

interface DecodedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

function parseArgs(argv: string[]): {
  dir: string | null;
  gcsDates: string[];
  gcsDays: number | null;
  bucket: string;
  project: string;
} {
  let dir: string | null = null;
  const gcsDates: string[] = [];
  let gcsDays: number | null = null;
  let bucket = 'otb-chess-cam-vision-debug';
  let project = 'otb-chess-cam';
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--dir' && argv[i + 1]) dir = argv[++i];
    else if (a === '--gcs-date' && argv[i + 1]) gcsDates.push(argv[++i]);
    else if (a === '--gcs-days' && argv[i + 1]) {
      const n = Number(argv[++i]);
      if (Number.isFinite(n) && n >= 1 && n <= 60) gcsDays = Math.floor(n);
    } else if (a === '--bucket' && argv[i + 1]) bucket = argv[++i];
    else if (a === '--project' && argv[i + 1]) project = argv[++i];
  }
  return { dir, gcsDates, gcsDays, bucket, project };
}

function recentIsoDates(days: number): string[] {
  const out: string[] = [];
  const now = Date.now();
  for (let i = 0; i < days; i++) {
    out.push(new Date(now - i * 86_400_000).toISOString().slice(0, 10));
  }
  return out.reverse();
}

function decodeJpegViaPython(jpegPath: string): DecodedImage {
  const pyCode = `
import sys, struct
from PIL import Image
im = Image.open(sys.argv[1]).convert('RGBA')
w, h = im.size
sys.stdout.buffer.write(struct.pack('<II', w, h))
sys.stdout.buffer.write(im.tobytes())
`;
  const buf = execFileSync('python3', ['-c', pyCode, jpegPath], {
    maxBuffer: 32 * 1024 * 1024,
  });
  const width = buf.readUInt32LE(0);
  const height = buf.readUInt32LE(4);
  const rgba = new Uint8Array(buf.buffer, buf.byteOffset + 8, width * height * 4);
  return { width, height, rgba };
}

function cropPanel(img: DecodedImage, yStart: number, yEnd: number): ImageDataLike {
  const h = Math.max(1, Math.min(img.height, yEnd) - Math.max(0, yStart));
  const w = img.width;
  const out = new Uint8Array(w * h * 4);
  const rowBytes = w * 4;
  for (let y = 0; y < h; y++) {
    const srcOff = (yStart + y) * rowBytes;
    out.set(img.rgba.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
  }
  return { data: out, width: w, height: h };
}

/**
 * Find the vertical offset `dy` between the stacked BEFORE (top) and AFTER (bottom) panels
 * by locating the cyan divider row (`B > 180, R < 80`) or minimizing center SAD.
 */
function splitBeforeAfterPanels(img: DecodedImage): { before: ImageDataLike; after: ImageDataLike; panelH: number } {
  const { width, height, rgba } = img;
  const midX = width >> 1;
  let divStart = -1;
  let divEnd = -1;
  for (let y = Math.floor(height * 0.44); y <= Math.floor(height * 0.56); y++) {
    const idx = (y * width + midX) * 4;
    if (rgba[idx + 2] > 180 && rgba[idx] < 90) {
      if (divStart < 0) divStart = y;
      divEnd = y;
    }
  }
  const dy = divEnd >= 0 ? divEnd + 1 : Math.floor(height / 2);
  const panelH = Math.min(divStart >= 0 ? divStart : dy, height - dy);
  return {
    before: cropPanel(img, 0, panelH),
    after: cropPanel(img, dy, dy + panelH),
    panelH,
  };
}

/**
 * Project raw full-frame calibrated corners into a single upright BEFORE/AFTER panel
 * using the exact crop + rotation geometry of `encodeBoardComparisonForVlm`.
 */
function projectCornersIntoUprightPanel(
  rawCorners: BoardCorners,
  srcW: number,
  srcH: number,
  panelW: number,
  panelH: number
): BoardCorners {
  const crop = computeBoardCropRect(rawCorners, 0.16);
  const sx = Math.floor(crop.x0 * srcW);
  const sy = Math.floor(crop.y0 * srcH);
  const sw = Math.max(16, Math.ceil((crop.x1 - crop.x0) * srcW));
  const sh = Math.max(16, Math.ceil((crop.y1 - crop.y0) * srcH));
  const rotDeg = computeUprightPanelRotationDeg(rawCorners, srcW, srcH);
  const swapAxes = rotDeg === 90 || rotDeg === 270;
  const rawW = swapAxes ? panelH : panelW;
  const rawH = swapAxes ? panelW : panelH;

  return rawCorners.map(([nx, ny]): NormalizedPoint => {
    const u = ((nx * srcW - sx) / sw) * rawW;
    const v = ((ny * srcH - sy) / sh) * rawH;
    let px: number;
    let py: number;
    if (rotDeg === 90) {
      px = rawH - v;
      py = u;
    } else if (rotDeg === 180) {
      px = rawW - u;
      py = rawH - v;
    } else if (rotDeg === 270) {
      px = v;
      py = rawW - u;
    } else {
      px = u;
      py = v;
    }
    return [px / panelW, py / panelH];
  }) as BoardCorners;
}

const FALLBACK_PANEL_CORNERS: BoardCorners = [
  [0.12, 0.14],
  [0.88, 0.14],
  [0.88, 0.88],
  [0.12, 0.88],
];

function classifyVerdictGroup(verdict: string | null | undefined): 'hand' | 'real_move' | 'unchanged' | 'other' {
  if (verdict === 'hand_present') return 'hand';
  if (
    verdict === 'matched_opponent_move' ||
    verdict === 'matched_opponent_and_player_move' ||
    verdict === 'matched_legal_move' ||
    verdict === 'mismatch'
  ) {
    return 'real_move';
  }
  if (verdict === 'unchanged') return 'unchanged';
  return 'other';
}

function collectCaptureDirs(rootDir: string): string[] {
  const found: string[] = [];
  const walk = (dir: string, depth: number) => {
    if (depth > 3) return;
    if (fs.existsSync(path.join(dir, 'result.json')) && fs.existsSync(path.join(dir, 'frame.jpg'))) {
      found.push(dir);
      return;
    }
    for (const item of fs.readdirSync(dir)) {
      const full = path.join(dir, item);
      if (fs.statSync(full).isDirectory()) {
        walk(full, depth + 1);
      }
    }
  };
  walk(rootDir, 0);
  return found.sort();
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function summarizePrimaryOutcome(meta: CaptureResultJson): string {
  if (meta.mode === 'disambiguate') {
    return `${meta.verdict ?? 'none'}${meta.detectedUci ? `(${meta.detectedUci})` : ''}`;
  }
  if (meta.mode === 'calibrate') {
    if (meta.handPresent) return 'hand_present';
    if (meta.boardVisible === false) return 'not_visible';
    return `${meta.corners ? 'corners=ok' : 'corners=null'}(${meta.orientation ?? '?'})`;
  }
  if (meta.handPresent) return 'hand_present';
  return `match=${String(meta.matchesExpected ?? '?')}${meta.fenPlacement ? '' : ' no_fen'}`;
}

function summarizeShadowOutcome(meta: CaptureResultJson): string {
  const s = meta.shadow;
  if (!s) return String(meta.shadowStatus ?? 'missing');
  if (s.timedOut) return 'GRACE_TIMEOUT';
  if (!s.ok) return `ERR:${(s.error || 'failed').slice(0, 36)}`;
  if (meta.mode === 'disambiguate') {
    return `${s.verdict ?? 'none'}${s.detectedUci ? `(${s.detectedUci})` : ''}`;
  }
  if (meta.mode === 'calibrate') {
    if (s.handPresent) return 'hand_present';
    if (!s.boardVisible) return 'not_visible';
    return `${s.corners ? 'corners=ok' : 'corners=null'}(${s.orientation ?? '?'})`;
  }
  if (s.handPresent) return 'hand_present';
  const diffStr =
    meta.shadowComparison?.fenDiffSquares !== null && meta.shadowComparison?.fenDiffSquares !== undefined
      ? ` diffSq=${meta.shadowComparison.fenDiffSquares}`
      : '';
  return `match=${String(s.matchesExpected ?? '?')}${diffStr}`;
}

function printShadowComparisonReport(entries: Array<{ dir: string; meta: CaptureResultJson }>): void {
  const shadowEntries = entries.filter(
    (e) =>
      e.meta.shadowAttempted ||
      e.meta.shadow !== undefined && e.meta.shadow !== null ||
      e.meta.shadowStatus === 'promoted_fallback'
  );
  if (shadowEntries.length === 0) return;

  const completed = shadowEntries.filter(
    (e) => e.meta.shadow?.ok && e.meta.shadowComparison && e.meta.shadowStatus !== 'promoted_fallback'
  );
  const errors = shadowEntries.filter(
    (e) => e.meta.shadowStatus === 'error' || (e.meta.shadow && !e.meta.shadow.ok && !e.meta.shadow.timedOut)
  );
  const timeouts = shadowEntries.filter(
    (e) => e.meta.shadowStatus === 'grace_timeout' || e.meta.shadow?.timedOut
  );
  const fallbacks = shadowEntries.filter(
    (e) => e.meta.shadowStatus === 'promoted_fallback' || e.meta.fallbackUsed
  );

  const primaryModels = new Set(completed.map((e) => e.meta.model || 'unknown'));
  const shadowModels = new Set(
    shadowEntries
      .map((e) => e.meta.shadow?.model || (e.meta.fallbackUsed ? e.meta.model : null))
      .filter((m): m is string => Boolean(m))
  );

  const primLats = completed.map((e) => e.meta.latencyMs ?? 0).filter((v) => v > 0);
  const shadLats = completed.map((e) => e.meta.shadow?.latencyMs ?? 0).filter((v) => v > 0);
  const avg = (arr: number[]) => (arr.length > 0 ? arr.reduce((s, x) => s + x, 0) / arr.length : 0);

  let primCost = 0;
  let shadCost = 0;
  for (const e of completed) {
    const pc = e.meta.shadowComparison?.primaryCostUsd ?? e.meta.usage?.costUsd ?? 0;
    const sc = e.meta.shadowComparison?.shadowCostUsd ?? e.meta.shadow?.usage?.costUsd ?? 0;
    if (Number.isFinite(pc)) primCost += pc;
    if (Number.isFinite(sc)) shadCost += sc;
  }

  const exactCompared = completed.filter(
    (e) => typeof e.meta.shadowComparison?.exactOutcomeMatch === 'boolean'
  );
  const exactMatches = exactCompared.filter((e) => e.meta.shadowComparison?.exactOutcomeMatch).length;

  console.log('\n=== Shadow Model Comparison Report (Primary vs Shadow) ===');
  console.log(`  Primary model(s) : ${Array.from(primaryModels).join(', ') || 'n/a'}`);
  console.log(`  Shadow model(s)  : ${Array.from(shadowModels).join(', ') || 'n/a'}`);
  console.log(
    `  Shadow calls     : ${shadowEntries.length} total | ${completed.length} completed | ${errors.length} error | ${timeouts.length} grace_timeout | ${fallbacks.length} fallback_promoted`
  );
  if (completed.length > 0) {
    console.log(
      `  Latency (avg/p50): primary ${(avg(primLats) / 1000).toFixed(2)}s / ${(median(primLats) / 1000).toFixed(2)}s | shadow ${(avg(shadLats) / 1000).toFixed(2)}s / ${(median(shadLats) / 1000).toFixed(2)}s`
    );
    const pctSaved = primCost > 0 ? ((1 - shadCost / primCost) * 100).toFixed(1) : 'n/a';
    console.log(
      `  Cost (completed) : primary $${primCost.toFixed(4)} | shadow $${shadCost.toFixed(4)} (${pctSaved}% cheaper)`
    );
    if (exactCompared.length > 0) {
      console.log(
        `  Exact agreement  : ${exactMatches} / ${exactCompared.length} (${((exactMatches / exactCompared.length) * 100).toFixed(1)}%)`
      );
    }

    // Per-mode breakdown
    const modes = ['calibrate', 'resync', 'disambiguate', 'calibrate_and_sync'];
    console.log('\n  By mode:');
    for (const mode of modes) {
      const mEntries = completed.filter((e) => e.meta.mode === mode);
      if (mEntries.length === 0) continue;
      const mExact = mEntries.filter((e) => e.meta.shadowComparison?.exactOutcomeMatch === true).length;
      const mPrimAvg = avg(mEntries.map((e) => e.meta.latencyMs ?? 0));
      const mShadAvg = avg(mEntries.map((e) => e.meta.shadow?.latencyMs ?? 0));
      const extras: string[] = [];
      if (mode === 'disambiguate') {
        const vMatch = mEntries.filter((e) => e.meta.shadowComparison?.verdictMatch === true).length;
        const uEntries = mEntries.filter((e) => typeof e.meta.shadowComparison?.uciMatch === 'boolean');
        const uMatch = uEntries.filter((e) => e.meta.shadowComparison?.uciMatch === true).length;
        extras.push(`verdict=${vMatch}/${mEntries.length}`);
        if (uEntries.length > 0) extras.push(`uci=${uMatch}/${uEntries.length}`);
      } else if (mode === 'calibrate') {
        const deltas = mEntries
          .map((e) => e.meta.shadowComparison?.meanCornerDelta)
          .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
        const nullCorners = mEntries.filter((e) => e.meta.corners && !e.meta.shadow?.corners).length;
        if (deltas.length > 0) extras.push(`avgCornerDelta=${avg(deltas).toFixed(4)}`);
        if (nullCorners > 0) extras.push(`shadowNullCorners=${nullCorners}`);
      } else {
        const fEntries = mEntries.filter(
          (e) => typeof e.meta.shadowComparison?.fenExactMatch === 'boolean'
        );
        const fMatch = fEntries.filter((e) => e.meta.shadowComparison?.fenExactMatch === true).length;
        if (fEntries.length > 0) extras.push(`fenExact=${fMatch}/${fEntries.length}`);
      }
      console.log(
        `    ${mode.padEnd(18)} n=${String(mEntries.length).padStart(3)} | exact=${mExact}/${mEntries.length} | lat ${(mPrimAvg / 1000).toFixed(2)}s vs ${(mShadAvg / 1000).toFixed(2)}s${extras.length ? ` | ${extras.join(', ')}` : ''}`
      );
    }
  }

  const disagreements = shadowEntries.filter(
    (e) =>
      e.meta.shadowStatus === 'error' ||
      e.meta.shadowStatus === 'grace_timeout' ||
      e.meta.shadowStatus === 'promoted_fallback' ||
      e.meta.shadowComparison?.exactOutcomeMatch === false
  );
  if (disagreements.length > 0) {
    console.log(`\n  Disagreements / Issues (${disagreements.length}):`);
    for (const e of disagreements) {
      const ts = (e.meta.savedAt || '').slice(0, 19).replace('T', ' ');
      console.log(
        `    [${ts}] ${String(e.meta.mode ?? '').padEnd(12)} req=${e.meta.requestId ?? e.dir} | primary=${summarizePrimaryOutcome(e.meta)} | shadow=${summarizeShadowOutcome(e.meta)} | reason=${e.meta.triggerReason ?? '-'}`
      );
    }
  }
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  let capturesDir = args.dir;
  let tempDir: string | null = null;

  const targetDates =
    args.gcsDates.length > 0
      ? args.gcsDates
      : args.gcsDays !== null
        ? recentIsoDates(args.gcsDays)
        : [];

  if (!capturesDir && targetDates.length > 0) {
    tempDir = fs.mkdtempSync(path.join(os.tmpdir(), 'otb-eval-'));
    for (const day of targetDates) {
      const dayOut = path.join(tempDir, day);
      fs.mkdirSync(dayOut, { recursive: true });
      console.log(`Downloading gs://${args.bucket}/captures/${day}/* into ${dayOut}...`);
      try {
        execFileSync(
          'gcloud',
          [
            'storage',
            'cp',
            '--recursive',
            `gs://${args.bucket}/captures/${day}/*`,
            dayOut,
            `--project=${args.project}`,
            `--billing-project=${args.project}`,
            '--quiet',
          ],
          { stdio: 'pipe' }
        );
      } catch {
        // Day prefix may not exist yet when scanning a multi-day range
      }
    }
    capturesDir = tempDir;
  }

  if (!capturesDir || !fs.existsSync(capturesDir)) {
    console.error(
      'Usage: node --experimental-strip-types scripts/eval-captures.ts --dir <captures-dir> | --gcs-date YYYY-MM-DD | --gcs-days 7'
    );
    process.exit(1);
  }

  const captureDirs = collectCaptureDirs(capturesDir);
  const entries: Array<{ dir: string; meta: CaptureResultJson; framePath: string }> = [];
  for (const fullDir of captureDirs) {
    const rPath = path.join(fullDir, 'result.json');
    const fPath = path.join(fullDir, 'frame.jpg');
    const meta = JSON.parse(fs.readFileSync(rPath, 'utf8')) as CaptureResultJson;
    entries.push({ dir: path.basename(fullDir), meta, framePath: fPath });
  }
  entries.sort((a, b) => (a.meta.savedAt || '').localeCompare(b.meta.savedAt || ''));

  // Track most recent clean calibrate corners + source dimensions to project corners accurately
  let activeCalCorners: BoardCorners | null = null;
  let activeCalW = 0;
  let activeCalH = 0;

  interface EvalRow {
    dir: string;
    meta: CaptureResultJson;
    group: ReturnType<typeof classifyVerdictGroup>;
    halo: BoardOuterHaloMetrics;
  }
  const rows: EvalRow[] = [];

  for (const e of entries) {
    if (e.meta.mode === 'calibrate' && e.meta.corners && !e.meta.handPresent) {
      const calImg = decodeJpegViaPython(e.framePath);
      activeCalCorners = e.meta.corners;
      activeCalW = calImg.width;
      activeCalH = calImg.height;
      continue;
    }
    if (e.meta.mode !== 'disambiguate' || !e.meta.hasBeforeAfterSplit) continue;

    const img = decodeJpegViaPython(e.framePath);
    const { before, after } = splitBeforeAfterPanels(img);
    const panelCorners =
      activeCalCorners && activeCalW > 0 && activeCalH > 0
        ? projectCornersIntoUprightPanel(activeCalCorners, activeCalW, activeCalH, before.width, before.height)
        : FALLBACK_PANEL_CORNERS;

    const halo = computeBoardOuterHaloMetrics(after, before, panelCorners);
    rows.push({
      dir: e.dir,
      meta: e.meta,
      group: classifyVerdictGroup(e.meta.verdict),
      halo,
    });
  }

  console.log(`\nLoaded ${entries.length} total captures (${rows.length} BEFORE|AFTER disambiguate captures)\n`);
  console.log(
    `${'verdict'.padEnd(22)} ${'group'.padEnd(10)} ${'maxRim'.padStart(7)} ${'maxQtr'.padStart(7)} ${'top'.padStart(6)} ${'bot'.padStart(6)} ${'left'.padStart(6)} ${'right'.padStart(6)} ${'dLuma'.padStart(7)} ${'defer?'.padStart(7)} ${'shVeto'.padStart(7)}  changed / trigger`
  );
  for (const r of rows) {
    const h = r.halo;
    const shVeto =
      r.meta.localSignals?.wouldShadowVeto === undefined
        ? '-'
        : r.meta.localSignals.wouldShadowVeto
          ? 'YES'
          : 'no';
    console.log(
      `${String(r.meta.verdict ?? '-').padEnd(22)} ${r.group.padEnd(10)} ${(h.maxRimFrac * 100).toFixed(1).padStart(6)}% ${(h.maxQuarterFrac * 100).toFixed(1).padStart(6)}% ${(h.topFrac * 100).toFixed(1).padStart(5)}% ${(h.bottomFrac * 100).toFixed(1).padStart(5)}% ${(h.leftFrac * 100).toFixed(1).padStart(5)}% ${(h.rightFrac * 100).toFixed(1).padStart(5)}% ${h.dLuma.toFixed(1).padStart(7)} ${(h.haloHandLikely ? 'DEFER' : 'pass').padStart(7)} ${shVeto.padStart(7)}  ${(r.meta.changedSquaresHint || []).join(',')}`
    );
  }

  // Confusion matrix at production defaults
  const hands = rows.filter((r) => r.group === 'hand');
  const realMoves = rows.filter((r) => r.group === 'real_move');
  const unchanged = rows.filter((r) => r.group === 'unchanged');

  const evaluateThreshold = (
    rimThresh: number,
    quarterThresh: number,
    dLumaThresh: number,
    shadowRimThresh: number
  ) => {
    const wouldDefer = (r: EvalRow) =>
      r.halo.valid &&
      (r.halo.maxRimFrac >= rimThresh ||
        r.halo.maxQuarterFrac >= quarterThresh ||
        (r.halo.dLuma <= dLumaThresh && r.halo.maxRimFrac >= shadowRimThresh));
    return {
      handCaught: hands.filter(wouldDefer).length,
      handTotal: hands.length,
      realFalseDefer: realMoves.filter(wouldDefer).length,
      realTotal: realMoves.length,
      unchangedDeferred: unchanged.filter(wouldDefer).length,
      unchangedTotal: unchanged.length,
    };
  };

  const def = evaluateThreshold(
    HALO_RIM_HAND_THRESHOLD,
    HALO_QUARTER_HAND_THRESHOLD,
    HALO_SHADOW_DLUMA_THRESHOLD,
    HALO_SHADOW_RIM_THRESHOLD
  );
  console.log('\n=== Production Defaults Confusion Matrix ===');
  console.log(
    `Thresholds: maxRimFrac >= ${(HALO_RIM_HAND_THRESHOLD * 100).toFixed(0)}% OR maxQuarterFrac >= ${(HALO_QUARTER_HAND_THRESHOLD * 100).toFixed(0)}% OR (dLuma <= ${HALO_SHADOW_DLUMA_THRESHOLD} && maxRimFrac >= ${(HALO_SHADOW_RIM_THRESHOLD * 100).toFixed(0)}%)`
  );
  console.log(`  hand_present deferred : ${def.handCaught} / ${def.handTotal}`);
  console.log(`  real_move false-defer : ${def.realFalseDefer} / ${def.realTotal} (target: 0)`);
  console.log(`  unchanged deferred    : ${def.unchangedDeferred} / ${def.unchangedTotal}`);

  console.log('\n=== Threshold Sweep (rimThresh, quarterThresh=22%, dLuma=-6, shadowRim=8%) ===');
  for (const t of [0.1, 0.12, 0.14, 0.16, 0.18, 0.2]) {
    const s = evaluateThreshold(
      t,
      HALO_QUARTER_HAND_THRESHOLD,
      HALO_SHADOW_DLUMA_THRESHOLD,
      HALO_SHADOW_RIM_THRESHOLD
    );
    console.log(
      `  rim>=${(t * 100).toFixed(0).padStart(2)}%: hand=${s.handCaught}/${s.handTotal}, realFalseDefer=${s.realFalseDefer}/${s.realTotal}, unchanged=${s.unchangedDeferred}/${s.unchangedTotal}`
    );
  }

  // Phase 3 wouldShadowVeto telemetry summary (for captures collected after Phase 1 deploy)
  const withShadowTelemetry = entries.filter(
    (e) => typeof e.meta.localSignals?.wouldShadowVeto === 'boolean'
  );
  if (withShadowTelemetry.length > 0) {
    const flagged = withShadowTelemetry.filter((e) => e.meta.localSignals?.wouldShadowVeto);
    const flaggedUnchanged = flagged.filter((e) => e.meta.verdict === 'unchanged').length;
    const flaggedReal = flagged.filter((e) => classifyVerdictGroup(e.meta.verdict) === 'real_move').length;
    console.log('\n=== Phase 3 Shadow Veto Telemetry Summary ===');
    console.log(
      `  captures with telemetry: ${withShadowTelemetry.length}, wouldShadowVeto=true: ${flagged.length} (unchanged=${flaggedUnchanged}, realMoveFalseVeto=${flaggedReal})`
    );
  }

  // Shadow Model Comparison summary (Primary vs Shadow across all modes)
  printShadowComparisonReport(entries);

  if (tempDir) {
    fs.rmSync(tempDir, { recursive: true, force: true });
  }
}

main();
