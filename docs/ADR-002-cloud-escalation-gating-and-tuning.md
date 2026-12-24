# ADR-002: Cloud Escalation Gating, Telemetry & Offline Tuning

- **Status:** Phases 1 & 2 implemented (2026-12-22); Phase 3 (`wouldShadowVeto`) collecting telemetry; Phase 4 optional
- **Date:** 2026-12-22
- **Evidence baseline:** E2E game `maia3-1-1797925973873` (33 plies, 1-0 mate, 300 s, `hybrid-neural`) and 19 GCS debug captures (`gs://otb-chess-cam-vision-debug/captures/2026-12-22/`)
- **Related history:** Commit `8755f14` (*Fix WakeOnMotion false hand-locks via strict board-quad ROI*), commit `09272f8` (*Fix Holding flicker, pawn sightline ambiguity, camera shift auto-recalibration*), `docs/PRIOR_ART_AND_LESSONS.md`

---

## 1. Problem & Empirical Baseline

In the 2026-12-22 E2E game against Maia-3 (1000) using `hybrid-neural` (`ClassicalDiffEngine` + `NeuralWasmEngine` MobileNetV4-320 v5 + `google/gemini-4-neon` cloud fallback):

- **Local vision succeeded on 30 / 33 plies (90.9%)**, including **17 / 17 (100%)** of White's moves and **13 / 16** of Black's opponent moves, with `0` errors/retries/fallbacks and `6.9–7.9 ms` p50 frame latency.
- **Cloud VLM was invoked 19 times (\$0.367 total):** 3 pre-game setup calls (\$0.088) and **16 in-game calls (\$0.280, avg 7.7 s)**.

Auditing all 16 in-game captures in GCS reveals that only **5 calls (31%)** were genuinely needed; **11 calls (69%, ~\$0.19 and ~84 s of cloud round-trips)** were avoidable:

| Category | Count | Avg Latency | Cost | Genuinely Needed? | Root Cause |
|---|---:|---:|---:|---|---|
| `disambiguate` → `matched_opponent_move` (`Nc6`, `Bd6`, `bxc6`) | 3 | 6.7 s | \$0.049 | **Yes** | Far-edge oblique dark/occluded squares (`a–c`, ranks `6–8`) |
| `disambiguate` → `mismatch` (`Ng5` instead of `Nc5`) | 2 | 7.9 s | \$0.038 | **Yes** | Real human placement mistake accurately diagnosed |
| `disambiguate` → `hand_present` (`d5`, `Bd6`, `Kxd8`, `Nc5`, mid-`O-O-O`) | **5** | 5.6 s | \$0.072 | **No** | Arm above strict board quad (`roiPadding=0`) + stationary/slow hand invisible to inter-frame `WakeOnMotionGate` |
| `calibrate` (`periodic_calibrate_and_sync`) with hand over board | **1** | 13.6 s | \$0.022 | **No** | Periodic timer fired while `obs.isHandPresent` was `false` |
| `resync` (`escalate_resync_diff_flat`) on untouched boards | **3** | 11.8 s | \$0.070 | **No** | Flat `diffScores` overridden by chronic oblique neural disagreement (`>= 2` squares) 1.1–1.6 s after turn start |
| `disambiguate` → `unchanged` (`h1,e1` and `h1,g1`) | **2** | 5.1 s | \$0.028 | **No** | Localized near-corner shadow gradient on rank 1 (`h1/g1/e1`) not vetoed by MobileNetV4 `obs.probs` |
| **Total in-game** | **16** | **7.7 s** | **\$0.280** | **5 / 16 needed** | **11 / 16 (69%) avoidable** |

### Pixel-Level Evidence from All 12 `disambiguate` Captures

Aligning `BEFORE` and `AFTER` panels across all 12 `disambiguate` captures (`dy = 256 px`, measuring illumination-compensated luma delta `>= 14` in the outer strips just outside the board quad plus whole-panel `dLuma = mean(AFTER) - mean(BEFORE)`):

| Ground-Truth Verdict | Move / Context | `dLuma` | Top Strip (`18%`) | Left Strip (`8%`) | `max(Top, Left)` | `changedSquaresHint` |
|---|---|---:|---:|---:|---:|---|
| `hand_present` | `f8d6` (`Bd6`) | `-12.1` | **35.6%** | 18.8% | **35.6%** | `a6, c8, a8, b7` |
| `hand_present` | `e4c5` (`Nc5`) | `-6.8` | **27.1%** | **24.6%** | **27.1%** | `b5, e4, a4, a5` |
| `hand_present` | `d7d5` (`d5`) | `-12.0` | **26.5%** | 10.1% | **26.5%** | `a6, c6, b7, a8` |
| `hand_present` | `e8d8` (`Kxd8`) | `-11.8` | **16.8%** | 14.8% | **16.8%** | `e8, d8, h6, b8` |
| `hand_present` | Mid-castling (`O-O-O`) | `-1.1` | 7.7% | **22.9%** | **22.9%** | `a1, c1, b1, e2` |
| `unchanged` | `d6b4` (`Bb4`) | `-2.1` | 4.2% | **13.2%** | **13.2%** | `h1, g1` |
| `unchanged` | Initial position | `-0.2` | 0.4% | **13.8%** | **13.8%** | `h1, e1` |
| `matched_opponent_move` | `b7c6` (`bxc6`) | `-5.2` | 5.4% | 9.2% | **9.2%** | `b7, c6, a7, c7` |
| `matched_opponent_move` | `b8c6` (`Nc6`) | `-2.0` | 5.6% | 3.8% | **5.6%** | `c6, b8, c8, d6` |
| `matched_opponent_move` | `f8d6` (`Bd6`) | `+1.5` | 2.7% | 4.8% | **4.8%** | `f8, e8` |
| `mismatch` | `e4c5` (`Ng5` + `h4`) | `-0.3` | 0.6% | 2.6% | **2.6%** | `e4, h2, d4, h4` |
| `mismatch` | `e4c5` (`Ng5`) | `-0.1` | 0.2% | 1.0% | **1.0%** | `e4, d4, g5, f4` |

Key observation: there is a **clean zero-overlap separation** between all 5 `hand_present` captures (`16.8%–35.6%`) and all 5 real move/mismatch captures (`1.0%–9.2%`).

---

## 2. Historical Constraint & Core Architectural Principle

Commit `8755f14` (*Fix WakeOnMotion false hand-locks via strict board-quad ROI*) deliberately made two changes to `src/cv/wakeOnMotion.ts`:

1. Set `DEFAULT_WAKE_ON_MOTION_CONFIG.roiPadding = 0` (bilinearly sampling strictly inside the board quadrilateral) so player torsos, sleeves, and background motion outside the board do not cause false `"Hand in Frame"` locks.
2. Removed persistent reference-vs-current hand-hold (`HAND_HOLD_MAX_STILL_MS`) inside `WakeOnMotionGate` so post-move shadows or piece changes never permanently freeze local tracking.

**We must NOT undo `8755f14` inside `WakeOnMotionGate`.** Doing so would reintroduce false hand-locks and degrade the 91% of moves currently resolved locally at sub-second latency.

### Core Principle: Asymmetric Local vs. Cloud Escalation Gating

| Layer | Cost / Latency | Failure Mode of Being Too Strict | Failure Mode of Being Too Loose | Right Policy |
|---|---|---|---|---|
| **Local CV (`WakeOnMotionGate` + `HybridVisionEngine`)** | \$0, 7–80 ms | Freezes move detection on torso/background motion → hurts every move | Runs an extra local frame (harmless; `LegalMoveTracker` debounces) | **Keep strict board-quad ROI (`roiPadding=0`), inter-frame only** |
| **Cloud VLM Auto-Escalation (`frameLoop.ts`)** | \$0.013–\$0.029, 4–14 s | Adds bounded deferral on rare background+hard-move coincidence | Wastes 5–14 s on `hand_present` / `unchanged` / `resync`, *blocking* the real check until the wasted call finishes | **Apply reference-aware outer-halo deferral (bounded), flat-diff resync gating, and neural shadow veto** |

---

## 3. Proposed Design

The design has four independent pillars that can be shipped and measured incrementally.

### Pillar A: Bounded Outer-Halo Hand Deferral (Cloud Escalation Gate Only)

Add a pure helper `computeBoardOuterHaloMetrics(currentFrame, referenceFrame, corners)` in `src/cv/vlmCalibration.ts` (invoked **only** inside the `localUncertain` branch of `src/ui/controller/frameLoop.ts` and the 5 s periodic sync check in `src/ui/useOtbGameController.ts`, never on normal frames).

#### Geometry & Computation (~0.2 ms)
Using the calibrated board quad `[c0, c1, c2, c3]` in normalized board coordinates `(u, v) ∈ [0, 1]^2`:

- Sample **4 directional halo strips** just outside the board (`band = 0.16` in board-relative coordinates), clamped to in-bounds image pixels:
  - **Top strip:** `u ∈ [0, 1]`, `v ∈ [-0.16, 0]` (`48 × 10` samples = 480 px)
  - **Bottom strip:** `u ∈ [0, 1]`, `v ∈ [1, 1.16]` (480 px)
  - **Left strip:** `u ∈ [-0.16, 0]`, `v ∈ [0, 1]` (480 px)
  - **Right strip:** `u ∈ [1, 1.16]`, `v ∈ [0, 1]` (480 px)
- Skip any strip with `< 40` in-bounds samples (handles tightly zoomed cameras where one edge touches the frame border).
- Compute per-strip illumination-compensated changed pixel fraction (`| (cur - curBoardMean) - (ref - refBoardMean) | >= 14`) against `referenceFrameImageDataRef`, yielding `maxRimFrac = max(top, bottom, left, right)`, plus `dLuma = curBoardMean - refBoardMean`.
- Also track a tiny downsampled `prevHaloGray` buffer inside the controller ref so we know whether the halo itself is **still moving frame-to-frame** (`haloInterMotionFrac`).

#### Decision Rule (Bounded Deferral — Never Infinite Lockout)
Declare `haloHandLikely = true` when:
- `maxRimFrac >= 0.14`, **OR**
- `dLuma <= -6.0 && maxRimFrac >= 0.08` (arm shadow darkening the board + partial rim entry).

When `haloHandLikely` is true inside `localUncertain`:
1. Start (or keep) `haloHoldStartedAtMsRef.current`.
2. Compute `haloDeferElapsedMs = nowMs - haloHoldStartedAtMsRef.current`.
3. Defer escalation (`reason: 'halo_hand_defer'`) while:
   - `haloDeferElapsedMs < 2500`, **OR**
   - `haloInterMotionFrac >= 0.04 && haloDeferElapsedMs < 4000` (arm is visibly still moving in the halo).
4. Once `haloDeferElapsedMs` hits the cap (`2500 ms` static / `4000 ms` moving), **stop deferring and let escalation proceed** so a permanent background change (e.g. player shifted chair or placed a water bottle above the board) can **never** deadlock escalation.
5. As soon as `haloHandLikely` drops back to `false` (hand withdraws), clear `haloHoldStartedAtMsRef.current = null` immediately — zero lingering penalty.

#### Supporting Tightening in `frameLoop.ts` & `useOtbGameController.ts`
- **Reset `uncertainSinceMsRef` on slow motion (`obs.motionScore > 0.05`), not only `obs.isHandPresent`:** Currently `frameLoop.ts:435` only gates `localUncertain` on `!obs.isHandPresent`. When a hand moves slowly (`motionScore = 0.06–0.15`), `uncertainSinceMsRef` keeps ticking upward and immediately escalates the moment `motionScore` dips. Treating `obs.motionScore > 0.05` as settling resets the timer cleanly without touching `WakeOnMotionGate`.
- **Periodic calibration guard (`useOtbGameController.ts:1510-1558`):** Skip that 5 s tick if `haloHandLikely` is true (or `obs.motionScore > 0.05`). Because periodic sync checks again in 5 s, skipping an occluded tick has zero deadlock risk.
- **Keep `minUncertainMs` unchanged initially** (`1100 ms` opponent / `1600 ms` player / `600 ms` mismatch) so clean moves after hand withdrawal experience **0 ms** extra delay; only tune `minUncertainMs` if telemetry still shows hands escaping after Pillar A.

---

### Pillar B: Gate `escalate_resync_diff_flat` Behind Actual Physical Staleness

Currently, in `src/ui/controller/frameLoop.ts:419-441` and `src/cv/vlmCalibration.ts:1846-1879`:
- When `beforeMatchesCurrent === true` and `diffScores` is completely flat (`!hasMeaningfulBoardChange(obs.diffScores)`), `hasObservationBoardChange` still returns `true` whenever `hasNeuralBoardDisagreement(obs.probs, currentFen)` sees `>= 2` squares disagreeing (`max >= 0.45 && count(>=0.35) >= 2`).
- On oblique side-mounted views, MobileNetV4 chronically has 2+ occluded squares below `P = 0.65`, triggering a 10–14 s `escalate_resync_diff_flat` 1.1 s after every opponent move arrives (`d6b4`, `b4c3`, `YOUR_TURN`).

#### Proposed Changes
1. **Track `sawHandSinceRefCaptureRef: boolean`** in controller state:
   - Reset to `false` whenever a clean `BEFORE` reference is captured for `currentFen` (via `setReferenceFrame` / `captureRefNextFrameRef` completion or `posKey` change after verified commit).
   - Set to `true` whenever `obs.isHandPresent`, `obs.motionScore >= 0.10`, or `haloHandLikely` is observed on the current position.
2. **Suppress flat-diff resync when nothing has touched the board:**
   When `beforeMatchesCurrent === true` and `!hasMeaningfulBoardChange(obs.diffScores)`:
   - In `YOUR_TURN` and `AWAITING_OPPONENT_EXECUTION`, do **not** treat `hasNeuralBoardDisagreement` as `localUncertain` unless **either**:
     - `sawHandSinceRefCaptureRef.current === true` (a hand actually passed over the board since `BEFORE` was captured, so a piece could have moved with a poisoned/low-contrast diff), **OR**
     - **High-bar neural disagreement escape hatch:** `>= 3` squares have `1 - P(expected) >= 0.65` (or neural's top predicted classes match `pendingOpponent` / a legal move on both `from` and `to`) AND the disagreement persists for `>= 4000 ms` (`flatDiffResyncMinMs = 4000`).
   - In `MISMATCH_RECOVERY`, keep `resync` enabled as today (the board is already known to be out of sync).
3. **Fix `resyncVerifiedCurrentPosKeyRef` lockout bug in `src/ui/controller/aiVisionTask.ts:571-600`:**
   - Currently, if cloud `resync` returns `matched_current` while local neural still disagrees (`neuralDisagreesWithCurrent === true`), `aiVisionTask.ts` refuses to set `resyncVerifiedCurrentPosKeyRef` and sets `skipEscalationCooldownUpdate = true`, allowing repeated resync calls on the same static position.
   - Change: when `cmp.kind === 'matched_current'` with `resp.confidence >= 0.85` and `!hasMeaningfulBoardChange(currentObs?.diffScores)`, **always** mark `resyncVerifiedCurrentPosKeyRef.current = currentPosKey` and update `lastEscalatedAtRef` / `lastEscalatedFingerprintRef` (still guarding against overwriting `BEFORE` if `hasMeaningfulBoardChange(diffScores)` is true).

---

### Pillar C: Neural Agreement Veto for Localized Corner Shadows (`unchanged` Prevention)

Both `unchanged` disambiguations (`h1,e1` and `h1,g1`) were caused by localized shadow gradients on 2 near-edge squares (`peakDiff` moderate, rest of board quiet). The existing hybrid self-healer in `frameLoop.ts:320-353` only handles *global* drift (`mildDiffCount >= 12`).

#### Proposed Rule (Phased Behind Log-Only Validation First)
Add a pure helper `isLocalizedShadowVetoedByNeural(obs, currentFen, pendingOpponentUci)` in `src/cv/vlmCalibration.ts`:

Returns `true` (suppress `disambiguate` escalation) **only when ALL of the following hold**:
1. `obs.probs` is present, fresh (`obs.isCached !== true` or `obs.confidence >= 0.72`), and `obs.diffScores` is present.
2. `obs.diffScores` has **1 to 3 squares** with `diff >= 0.22` and `peakDiff < 0.55` (rules out strong high-contrast piece removals/arrivals and multi-square rearrangements).
3. **None** of the flagged squares (`diff >= 0.22`) is the `from` or `to` square of `pendingOpponent` (never risk vetoing an expected opponent placement!).
4. On **every** flagged square `sq`, MobileNetV4 still predicts the exact expected piece in `currentFen` with **`P(expectedClass) >= 0.72`** (and expected class is `argmax` on that square).
5. Not in `MISMATCH_RECOVERY`.

When vetoed:
- Suppress the `disambiguate` escalation (avoiding the ~5 s `unchanged` cloud call).
- In `YOUR_TURN` (no `pendingOpponent`), if the exact same localized shadow condition persists cleanly for `>= 2000 ms`, refresh `BEFORE` locally (`reqEngine.setReferenceFrame(imageData, currentFen)`), matching the existing global-drift self-healer.

---

### Pillar D: Observability & Systematic Test / Tuning Loop

Today we had to download GCS images and reverse-engineer pixel diffs to see why escalations fired. To make tuning repeatable and data-driven:

#### 1. Compact `localSignals` Telemetry (Client → `visionProxy` → Cloud Logging + `result.json`)
Add an optional, strictly validated `localSignals` object on `VlmVisionRequestPayload` (stripped before calling OpenRouter so **0 extra prompt tokens / \$0 extra LLM cost**, logged in `vision_proxy_response` and saved in `result.json`):

```ts
export interface VlmLocalSignals {
  motionScore?: number;       // 0..1
  maxDiff?: number;           // 0..1
  secondMaxDiff?: number;     // 0..1
  changedCount?: number;      // squares >= 0.22
  topDiffs?: string;          // e.g. "h1:0.39,g1:0.24,e1:0.18" (<= 64 chars)
  neuralDisagreeCount?: number; // squares with 1-P(expected) >= 0.35
  maxNeuralDisagree?: number; // 0..1
  topNeuralDisagree?: string; // e.g. "c1:0.52,d6:0.41" (<= 64 chars)
  topNeuralSaw?: string;      // what the piece model saw there, e.g. "b1:Empty:0.93,c3:wN:0.89"
  knownDoubtCount?: number;   // doubts already present when the board was last confirmed (§7.3)
  triggerRule?: string;       // which local rule fired, e.g. "pixel_change", "legal_move"
  triggerMove?: string;       // the move that rule thought it saw, e.g. "b1c3"
  rimMaxFrac?: number;        // 0..1 outer halo changed fraction
  dLuma?: number;             // -255..255 board mean luma shift vs BEFORE
  uncertainMs?: number;       // ms spent in localUncertain before firing
  msSinceLastHand?: number;   // ms since obs.isHandPresent was last true
  haloDeferMs?: number;       // ms deferred by halo guard before firing (0 if none)
  wouldShadowVeto?: boolean;  // Phase 1/3 shadow-mode telemetry flag
}
```

And log `rimMaxFrac`, `dLuma`, `maxDiff`, `uncertainMs`, `haloDeferMs` on `hydrogen_call` client telemetry (staying under `MAX_DATA_KEYS`, now 40, in both `functions/src/clientLog.ts` and `src/platform/clientTelemetry.ts`).

#### 2. Offline Capture Replay Evaluator (`scripts/eval-captures.ts`)
A lightweight Node/tsx script that reads downloaded GCS capture directories (`frame.jpg` + `result.json`):
- Splits `BEFORE | AFTER` panels and runs the exact TypeScript halo + `dLuma` logic across all labeled captures (`hand_present`, `unchanged`, `matched_opponent_move`, `matched_legal_move`, `mismatch`).
- Outputs a confusion matrix and threshold sweep (e.g. `rimThreshold ∈ [0.10, 0.12, 0.14, 0.16, 0.18]`, `dLumaThreshold ∈ [-5, -6, -8]`) asserting:
  - **100% pass-through (0% false block)** on `matched_opponent_move`, `matched_legal_move`, and `mismatch`.
  - **Maximum recall** on `hand_present`.
- Can be re-run after every new real-world E2E game to prevent threshold overfitting to a single room/camera setup.

#### 3. Deterministic Temporal Replay (Short Real-Video Golden Fixture)
Because GCS captures are single snapshots (`BEFORE` + `AFTER`), they cannot measure inter-frame motion dynamics (`WakeOnMotionGate`, `motionScore > 0.05` reset, `haloInterMotionFrac`, `MAX_HALO_DEFER_MS`).
- Record one 60-second MP4 from the actual phone mount covering 6 scripted scenarios:
  1. 4 normal fast/medium moves (verify 0 ms latency impact, 0 escalations).
  2. Hand pausing 1.5 s over far rank before placing an opponent piece (verify halo deferral prevents `hand_present` escalation).
  3. Slow queenside castling (`Kg1/Kc1` then lifting rook) (verify no mid-castle escalation).
  4. Player leaning in near rank 1 to cast a shadow on `h1/g1/e1` (verify no `unchanged` escalation).
  5. Placing a water bottle / shifting background above the board + playing a hard far-edge move (verify bounded 2.5 s deferral cap still escalates and confirms the move).
  6. Deliberately misplacing an opponent move (`Ng5` instead of `Nc5`) (verify prompt mismatch detection & spoken correction).
- Replay frames in CV Lab or a headless Node frame-sequence harness through `HybridVisionEngine` + `handleFrameObservation` to tune timing parameters at \$0 cloud cost.

#### 4. Automated Unit & Characterization Tests (Vitest)
Add deterministic tests in:
- `src/cv/__tests__/vlmCalibration.test.ts`: outer-halo computation (4 edges, out-of-bounds edge skipping, piece-head vs. arm separation), `isLocalizedShadowVetoedByNeural` (shadow veto vs. pending-opponent exemption vs. `peakDiff >= 0.55` exemption), `shouldAutoEscalateToVlm` bounded deferral cap.
- `src/ui/controller/__tests__/frameLoop.test.ts`: `motionScore > 0.05` resetting `uncertainSinceMsRef`, `sawHandSinceRefCaptureRef` gating `escalate_resync_diff_flat`, bounded `haloHoldStartedAtMsRef` release at 2.5 s.
- `src/ui/controller/__tests__/aiVisionUpgrade.test.ts`: `resyncVerifiedCurrentPosKeyRef` set on high-confidence `matched_current` even when local neural still disagrees.
- `functions/test/`: `localSignals` schema validation, clamping/sanitization, and verification that `localSignals` is never injected into LLM prompts.

---

## 4. Potential Problems, Edge Cases & User Latency Analysis

### 4.1 Will This Increase User-Perceived Latency?

**No — in aggregate it will *decrease* user-perceived latency**, while keeping the 90%+ locally-resolved moves at **+0 ms** overhead:

| User Scenario | Frequency (in baseline game) | Today | With ADR-002 | Net Latency Delta |
|---|---:|---|---|---|
| **Normal locally-resolved move** | 30 / 33 plies (91%) | ~0.8–1.5 s local | Identical (`WakeOnMotionGate` untouched; halo never runs) | **0 ms** |
| **Hand hovering/reaching while placing piece** | 5× / game | Fires wasted **4.6–9.6 s** cloud call, *then* waits again to re-verify (**10–14 s** total) | Defers ~0.5–1.5 s until hand clears → local CV resolves immediately (~0.5 s) or 1 clean cloud call | **-3.5 s to -9.0 s faster** |
| **Waiting for opponent move / thinking (flat diff)** | 3× / game | 10–14 s `resync` locks `aiVisionBusy`, delaying any real escalation during that window | Suppressed (`sawHandSinceRefCaptureRef === false`) | **Eliminates 10–14 s busy lockouts** |
| **Hard far-edge move (`Nc6`, `Bd6`, `bxc6`) once hand withdraws** | 3× / game | `1.1 s` settle + ~6.5 s cloud | Halo clears (`<= 9.2% < 14%`) → same `1.1 s` settle + ~6.5 s cloud | **0 ms** |
| **Real placement mistake (`Ng5` vs `Nc5`)** | 2× / game | `0.6–1.1 s` settle + ~7.9 s cloud | Halo clear (`1–2.6%`) → same settle + cloud | **0 ms** |
| **Corner shadow on untouched board (`h1/g1/e1`)** | 2× / game | 4.3–5.9 s wasted `unchanged` call | Vetoed locally (0 ms) | **Eliminates 5 s busy lockout** |
| **Worst-case edge case:** hard far-edge move *coinciding with* a permanent background change in the outer halo (cup placed / chair moved above board) | Rare | `1.1 s` settle + ~6.5 s cloud | Hits `MAX_HALO_DEFER_MS` (**2.5 s** cap) → escalates anyway | **+1.4 s to +2.5 s bounded** |

CPU overhead of the halo check is **~0.2 ms** (1,920 pixel reads) and runs **only** when `localUncertain` is already true (i.e., <5% of frames).

### 4.2 Failure Modes & Mitigations

| # | Potential Problem | How It Could Happen | Concrete Mitigation in This Design |
|---|---|---|---|
| **1** | **Permanent escalation deadlock from static background change in outer halo** | Player moves a mug, chair, or curtain in the 16% strip above the board between `BEFORE` and `AFTER`, then makes a hard far-edge move that local CV misses. | **Hard `MAX_HALO_DEFER_MS` cap (2.5 s static / 4.0 s moving).** Escalation is *deferred*, never permanently blocked. |
| **2** | **Tall edge piece protruding into outer halo** | Moving a rook/queen/king on ranks `1`/`8` or files `a`/`h` pushes the piece's silhouette slightly into the 16% halo strip. | A single piece head alters ~5–9% of a strip (verified on `b8c6` = 5.6%, `b7c6` = 9.2%), well below the `14%` threshold; even if a very close tall piece ever exceeded `14%`, the 2.5 s cap bounds delay. |
| **3** | **Tightly framed camera (no margin outside board)** | Board corners sit at `0.01–0.99`, so one or more halo strips fall outside image dimensions. | Any strip with `< 40` in-bounds sample pixels is skipped (`score = 0`). Falls back gracefully to `dLuma` and existing `motionScore` gating. |
| **4** | **Silent board desync when `escalate_resync_diff_flat` is suppressed** | User makes a very low-contrast move (or moves during a transient camera stall) so `diffScores` stays flat while the board actually changed. | Three safety nets: (a) `sawHandSinceRefCaptureRef` re-arms flat-diff resync as soon as any hand/motion crosses the board; (b) high-bar neural disagreement escape hatch (`>= 3` squares `>= 0.65` or legal-move match for `>= 4 s`); (c) 1-tap manual Rescan button. |
| **5** | **Neural shadow veto falsely suppresses a real low-contrast move** | On a dark square with a dark piece (e.g., `f8d6`), diff is mild (`< 0.55`) and MobileNetV4 happens to mispredict the old class with high confidence on *all* changed squares. | Strict multi-gate safety: (a) never veto if any changed square is `pendingOpponent.from` or `pendingOpponent.to`; (b) require `P(expected) >= 0.72` on *every* changed square (`diff >= 0.22`); (c) require `peakDiff < 0.55` and `<= 3` changed squares; (d) **deploy Pillar C in `wouldShadowVeto` log-only mode first** across 1–2 real games before enabling active suppression. |
| **6** | **Camera bump delayed by outer-halo guard** | Bumping the phone stand changes all 4 outer halo strips relative to `BEFORE`. | `detectCameraShiftFromObservation` (`frameLoop.ts:383-417`) runs **before** the move-escalation gate and returns early, so camera-shift recalibration is never gated by the outer halo. |
| **7** | **Different camera angles / handedness / Black-at-bottom** | Arm enters from right, bottom, or left instead of top. | Halo samples **all 4 edges** (`top`, `bottom`, `left`, `right`) symmetrically in board-quad coordinates (`maxRimFrac`), independent of orientation or handedness. |
| **8** | **Overfitting thresholds to one room / lighting setup** | Thresholds tuned only on 2026-12-22 captures might behave differently under bright sunlight or dark-room glare. | Combine `localSignals` telemetry across multiple games + `scripts/eval-captures.ts` multi-day regression suite + log-only shadow rollout for Pillar C. |
| **9** | **Telemetry / Cloud Functions payload bloat** | Sending verbose per-square arrays on every proxy request. | Cap `localSignals` to ~14 scalar/short-string fields (< 400 bytes), validate & clamp in `functions/src/validation.ts`, and never forward to OpenRouter. |

---

## 5. Phased Implementation Plan

1. **Phase 1 — Observability & Offline Harness (zero runtime behavior change)**
   - Add `localSignals` to `VlmVisionRequestPayload`, `functions/src/validation.ts`, `functions/src/index.ts`, and `hydrogen_call` telemetry.
   - Add `scripts/eval-captures.ts` and verify baseline numbers against `2026-12-22` captures.
   - Compute `wouldShadowVeto` and `haloHandLikely` in log-only mode if desired, or proceed straight to Phase 2 for Pillars A & B.
2. **Phase 2 — Pillar A (Bounded Outer-Halo Deferral + `motionScore > 0.05` Reset) & Pillar B (Flat-Diff Resync Gating + `matched_current` Fix)**
   - Highest ROI and lowest risk: targets **9 of the 11 avoidable calls** (5× `hand_present`, 1× `periodic_calibrate_and_sync`, 3× `escalate_resync_diff_flat`).
   - Add full Vitest coverage in `vlmCalibration.test.ts`, `frameLoop.test.ts`, and `aiVisionUpgrade.test.ts`.
   - Play 1–2 E2E games and inspect `localSignals` + `wouldShadowVeto` in Cloud Logging.
3. **Phase 3 — Pillar C (Active Neural Shadow Veto + Localized Baseline Refresh)**
   - Once `wouldShadowVeto` logs confirm `0` false vetoes on real moves/mismatches, enable active suppression for the remaining **2× `unchanged`** calls.
4. **Phase 4 — Golden Video Temporal Benchmark (Optional)**
   - Record one 60 s scripted MP4 and add a replay check for tuning `MAX_HALO_DEFER_MS`, `settleMs`, and `minUncertainMs` offline.

---

## 6. Expected Impact

| Metric | 2026-12-22 Baseline | Projected After Phase 2 | Projected After Phase 3 |
|---|---:|---:|---:|
| In-game cloud calls (33-ply game) | 16 | ~7 (**-56%**) | ~5 (**-69%**) |
| In-game cloud cost | \$0.280 | ~\$0.12 | ~\$0.09 |
| Avoidable `hand_present` calls | 6 (5 disambig + 1 cal) | 0–1 | 0–1 |
| Avoidable `escalate_resync_diff_flat` calls | 3 | 0 | 0 |
| Avoidable `unchanged` calls | 2 | 2 (logged via `wouldShadowVeto`) | 0 |
| Local move latency (91% of plies) | 7–80 ms / frame | **Unchanged (+0 ms)** | **Unchanged (+0 ms)** |
| Hand-overlap move confirmation time | 10–14 s (2 round-trips) | **~1–2 s (local) or ~7 s (1 call)** | **~1–2 s (local) or ~7 s (1 call)** |

---

## 7. Implementation Notes & Empirical Validation (2026-12-22)

### 7.1 Outer-Halo Illumination Formula Refinement (Caught by `scripts/eval-captures.ts`)
Running `npm run eval:captures` against the 12 `BEFORE | AFTER` `disambiguate` captures from `2026-12-22` exposed a real exposure-compensation artifact before shipping:
- Naive additive board-mean subtraction (`(cur - curBoardMean) - (ref - refBoardMean)`) invented a `20.1%` false rim diff on `b7c6` (`dLuma = -10.0`) because the pitch-black stool stayed constant while the board darkened.
- Pure multiplicative scaling (`|cur - ref * boardGain|`) fixed the stool (`6%`) but invented a `32%` false diff on the bright white floor whose brightness stayed constant while only the board darkened.
- Taking **`min(|cur - ref|, |cur - ref * boardGain|)`** rejects both uniform camera auto-exposure shifts and board-only shadows over static dark/bright surroundings, dropping all 5 real move/mismatch captures to **`maxRim <= 4.2%`** (`maxQuarter <= 10.4%`) while keeping arm-over-board captures at **`29.4%–78.6%`** and catching the mid-castling corner hand via **`maxQuarterFrac >= 22%`** (`22.7%` vs `10.4%` max real move):
  - **`hand_present` deferred:** **5 / 5 (100%)**
  - **`real_move` false-defer:** **0 / 5 (0%)** across all thresholds `10%–20%`

### 7.2 Gemini Helium Evaluation (`google/gemini-helium` vs `google/gemini-4-hydrogen` vs `google/gemini-4-neon`)
Evaluated on all 19 real captures from `2026-12-22` using the production prompts (`functions/src/prompts.ts`) and response normalizer (`functions/src/validation.ts`) at `reasoning.effort = "low"`, `temperature = 0`:

| Model | Total Cost (19 calls) | Avg Latency (Cal / Resync / Disambig) | Accuracy vs Ground Truth | Notable Failure Modes |
|---|---:|---:|---:|---|
| **`google/gemini-4-neon`** *(current default)* | \$0.3672 | **9.12 s** (17.8 s / 11.4 s / 6.2 s) | **19 / 19** | Slowest & 2.2× cost, zero errors |
| **`google/gemini-helium`** *(added to allowlist)* | \$0.1660 (-55%) | **3.57 s** (3.9 s / 4.1 s / 3.3 s) | **17 / 19** (18/19 on cal re-probe) | Missed hard dark-on-dark `f8d6` (`unchanged`, safe miss); 1 flaky `calibrate` `corners=null` (passed on re-probe, `dCorner=0.010`); **0 hallucinations** |
| **`google/gemini-4-hydrogen`** *(legacy)* | \$0.1549 (-58%) | **3.46 s** (3.3 s / 4.9 s / 3.0 s) | **15 / 19** | **2 severe hallucinations** (falsely confirmed `d6b4` on untouched board #11; falsely reported `matchesExpected=true` on unmoved `b4c3` resync #12); missed `h2→h4` stray pawn on #17; missed `f8d6` |

**Takeaway:** `google/gemini-helium` strictly dominates `google/gemini-4-hydrogen` at identical list pricing (\$1.50 / \$7.50 per 1M) with zero hallucinations and has been added to `ALLOWED_OPENROUTER_MODELS` and `VLM_MODEL_OPTIONS`. `google/gemini-4-neon` remains the production primary model while **`google/gemini-helium` runs in live parallel shadow mode** (`OPENROUTER_SHADOW_MODEL=google/gemini-helium`) with full per-mode agreement logging (`verdictMatch`, `uciMatch`, `fenExactMatch`, `meanCornerDelta`, `exactOutcomeMatch`, latency, cost, and grace-timeout diagnostics) in Cloud Logging and GCS `result.json` for a 1-week re-evaluation via `npm run eval:captures -- --gcs-days 7`.

*(Superseded for full-board checks on 2026-12-24, see §7.4.)*

### 7.3 Known Piece-Model Doubts (2026-12-24)
In a real 32-ply game against Maia the piece model read b1 as empty and c3 as a white knight for the whole game. Pillar B's escape hatch took that for a missed Nb1-c3 on a flat, hand-free board and asked for a full-board check. The "verified" marker is per position, so the same misread could fire again after every move.

- When a board is confirmed (local setup check, cloud setup check, or a full-board check at confidence >= 0.85), its doubts are remembered as `square:expected:seen` keys (`src/ui/controller/knownDoubts.ts`).
- The escape hatch ignores remembered doubts: they do not count towards the 3-square rule, and a move needs at least one doubt that is not remembered.
- Doubts are never learned from an unconfirmed board, from a frame with pixel changes, when the corners changed while the answer was on its way, or when the reading does not belong to the frame that was checked (follow-up checks re-send an older frame).
- They apply only to the camera view they were seen in (corners, orientation, engine) and are dropped when calibration is reset or the game is left.
- Pixel changes and "a hand was over the board" trigger checks exactly as before.

Each cloud call now writes one `hydrogen_call` record after the app has decided what to do with the answer. `disposition` says what happened (`used_*`, `followup`, `discarded_*`, `failed`), and `requestPhase` / `phase` give the game phase when the call was sent and when it was answered. Failed calls are now recorded for every mode.

### 7.4 Helium for Full-Board Checks (2026-12-24)
`resync` and `calibrate_and_sync` now default to `google/gemini-helium`; `calibrate` and `disambiguate` stay on `google/gemini-4-neon` (`DEFAULT_MODEL_BY_MODE` in `functions/src/validation.ts`).

- **Why:** in the 6 saved full-board captures from 2026-12-24, the two models differed on 3 and Helium matched the game on all 3; Neon dropped pawns that were on the board. Helium answered in about 5 s against 18-32 s. This is a small sample.
- **Why not everywhere:** Helium's two misses in §7.2 were a `disambiguate` and a `calibrate` capture.
- **Trade-off:** full-board checks have no shadow, so there is no side-by-side comparison and no shadow answer to fall back on if Helium fails. The app retries after its normal cooldown.
- **To revert without a code change:** set `OPENROUTER_MODEL=google/gemini-4-neon`, which applies to every mode. `/api/vision/health` reports `modelByMode` and `shadowModelByMode`.

### 7.5 Cancel Reasons and Re-Checking a Rejected Cloud Move (2026-12-24)
Two gaps from a live game against Maia (`maia3-1-1798098795314`).

- **Cancel reasons:** every cancelled send now writes a `send_canceled` record with `reason` (`board_went_back`, `different_move`, `board_unclear`, `board_moved_after_cloud`, `user_tapped`, `camera_stopped`), the time since the move was announced, the pixel changes, and how strongly the piece model saw the piece on its old and new squares. `board_went_back` with a high `pOnTarget` is a false cancel: the piece never left, so the saved BEFORE picture probably already contained the move. The deployed `clientlog` function drops event types it does not know, so deploy functions together with the app.
- **Rejected cloud moves:** Neon read Bxb8 correctly at 0.98, but the piece model saw b8 as empty, so the move was refused and not asked about again while the picture stayed the same. When the cloud is at least 0.95 sure, the old square is at least 0.90 empty, and `destination_empty_neural` is the only objection, the app now asks again after about 3 seconds, at most 3 times per position. The acceptance checks are unchanged, because a capture in progress can look exactly the same. If the piece model keeps seeing an empty square, the move is still refused. The call record's `details` now include `rejected=<reason>` and `retry=n/3`.

### 7.6 Reply Guard: Never Save a Move Into BEFORE (2026-12-24)
In the same game (`maia3-1-1798098795314`) White's Ne4 could not be registered and the game was lost on time. The phone had read it correctly (c3 empty 1.00, e4 white knight 0.99). It was lost in the hand-over between two cloud checks:

1. A before/after check confirmed the opponent's Qd6, but other squares had changed too, so it asked for a full-board check on a fresh picture.
2. White played Ne4 in between. The full-board check answered "matches the position after Qd6", and that fresh picture, with the knight already on e4, was saved as BEFORE.
3. From then on nothing appeared to change. A second full-board check also said "matches", which marked the position as verified and stopped further checks.

The guard (`src/ui/controller/replyGuard.ts`) covers both steps:

- **Hand-over:** the follow-up check carries the earlier picture. If the phone sees a legal reply in the newer picture and read both squares as unmoved in the earlier one, the opponent's move is confirmed with the **earlier** picture as BEFORE. The reply then shows up as an ordinary pixel change and goes through the normal before/after check.
- **"Matches" on a flat picture:** if the phone sees a legal move that it has not always seen, the position is not marked verified and the doubts are not learned. The app asks again, at most twice per position. If the same doubt is still there after the game has moved on, it is a misread and is learned as in 7.3. If the suspected move is sent, the suspicion is dropped, and if the phone reads both squares as unmoved again 3 times in a row, the move counts as taken back. Playing it again later is then not taken for a misread. When the player asked for the check, the app names the possible move and says whether it is checking again or needs another scan.

A constant misread looks exactly like a move (b1 "empty", c3 "knight" in `maia3-1-1798089445520`), so the guard needs proof of a change: in this camera view, the old square must have been read as unmoved at least 3 times and the new square at least once, or both in the earlier picture. Only fresh readings count, and on a still board there is one about every 2 seconds; the new square needs just one because a quick recapture lands on a piece that has only just arrived. That proof is dropped with the view, so recalibrating cannot make a constant misread look new. The guard never plays a move. It only decides which picture to keep and whether to ask again.

Call records note `guard=kept_earlier_before`, `guard=recheck_n/2`, `guard=give_up` or `guard=misread`, with the move. Not covered: a BEFORE saved from the live camera right after a move that was confirmed without the cloud. The second rule still catches that case if the phone read the squares correctly earlier.

### 7.7 Full-Size, Clean Photos for the Cloud (2026-12-24)
The cloud was judging pieces from pictures that were too small and covered in text. An upright phone films at 720x1280, but the vision loop scales each frame to fit 1280x720, which leaves 405x720, and the cloud photos were made from that. The board crop was about 405 pixels wide, with a coordinate label stamped on all 64 squares, often over the piece itself.

Before/after checks, full-board checks and the setup check now send two images:

- **Image 1, labelled:** same layout as before (before/after, or expected diagram plus live photo), with the grid and with coordinates only around the edge. Edge labels are kept inside the picture when the board nearly fills it.
- **Image 2, clean:** the same photo or before/after pair with nothing drawn on it, without the diagram.

The prompt tells the model to use image 2 for what is standing on the board and image 1 for which square it is on.

- **The phone's own vision is unchanged.** Its thresholds are tuned to 405x720. Each small frame gets a full-size twin, drawn in the same tick and kept on a canvas (`src/ui/controller/cloudPhotos.ts`), which only the cloud checks use. Canvases are reused; BEFORE, the last clean frame and the last two checked frames (from the moment a check starts, corner checks included) are always kept, with at most 10 in total (about 37 MB).
- **Before and after always match in size.** If one full-size picture is missing, both sides use the small frame. The call record's `details` say `photo=full` or `photo=small`.
- **Labels and prompt change together.** The request carries `labelStyle: 'edge'` and `cleanImageBase64`. Without them the server uses the old prompt, word for word, so phones with an older app version are unaffected. The reverse is not true: an old server would tell the model that every square is labelled. Deploy functions before or together with the app.
- **A missing clean photo never fails a check.** It is left out if it is unusable or if both images together are too big, and the prompt then does not mention it.
- **Review:** the server saves `clean.jpg` beside `frame.jpg`, and logs `labelStyle`, `hasCleanPhoto` and both image sizes.

The corner-finding check (`calibrate`) is unchanged. Sending enlarged crops of the doubtful squares was left out on purpose: it would point the model at the phone's own suspicion, and it should be judged separately. Whether the new photos give better answers, and what they add in cost and time, is not measured yet. Captures saved before this change are small and already labelled, so they cannot be used to test it.
