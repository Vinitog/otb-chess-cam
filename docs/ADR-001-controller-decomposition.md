# ADR-001: Decomposing `useOtbGameController`

- **Status:** Accepted, revised after an independent review (§7). Phase 1 implemented 2026-12-12 (§8); phase 2 not started (§8.2).
- **Date:** 2026-12-12
- **Context source:** maintainability finding in `docs/AUDIT_2026-12-12.md`
- **Pre-refactor snapshot:** `git stash create` commit `79e2e303` (fixes plus the Python removal, before any controller split)

## 1. Problem

`src/ui/useOtbGameController.ts` was one React hook of about 4,960 lines. It owned everything:

- camera lifecycle
- vision engine construction and selection
- the 12 fps frame loop
- the 150 ms state machine tick
- Maia-3 and Lichess, including OAuth
- audio and TTS
- the wake lock
- board calibration
- cloud VLM calibrate, resync, escalation and disambiguation
- pre-game setup verification
- game actions
- the simulated-camera dock
- telemetry

It returns one `OtbGameController` object, consumed by `PlayView`, `CameraAlignCard`, `SettingsModal`, `CvLabView` and `App`.

Measured symptoms:

| Symptom | Evidence |
|---|---|
| About 100 `useRef`s mirror state so that async callbacks can see current values | `cornersRef`, `orientationRef`, `isBoardCalibratedRef`, `aiVisionBusyRef`, … |
| Single functions of 400–600 lines | `runAiVisionTask`, `runStartSetupCheck`, `runAiDisambiguate`, the frame-loop `.then` body |
| Late binding through `xxxRef.current = fn` works around declaration order | `runAiVisionTaskRef`, `runStartSetupCheckRef`, `runAiDisambiguateRef`, `launchPlatformGameRef`, `startCameraRef`, `resetPreGameSetupStateRef` |
| About 8 reference-frame write variants and about 5 escalation-reset variants spread through the file | §6 |
| No tests: none of the logic can run outside a React render | `src/ui/__tests__` covered utils only |

Every fix in this file needed whole-file context. Three of the audit's top eight findings were in or next to it.

## 2. Forces and constraints

1. **Behaviour must not change.** The hook's value is in many hard-won timing heuristics: verification windows, fingerprint thresholds, speech suppression. It had zero tests.
2. **The public `OtbGameController` API stays unchanged.** The UI blast radius is zero.
3. **Async code must read current values, not values captured at render time.** The ref-mirror pattern is correct; its *organization* is the problem.
4. **The domains are genuinely coupled.** One player move resets AI escalation state, snapshots the reference frame and calls the platform. Coupling must be explicit, not wished away.
5. **StrictMode** (`src/main.tsx`) double-invokes renders and initializers in dev, and double-mounts effects.
6. **One reviewable change** that passes typecheck, tests and the production build.

## 3. Options

| Option | Summary | Verdict |
|---|---|---|
| **A** | Domain hooks over a shared runtime kernel with late-bound "ports" | Right direction, but it only *moves* code between hooks. It is still untestable without React. |
| **A′** | First lift the large orchestration **bodies** out of React into plain functions over a context `(ctx)` of stable refs, stable setters and ports. Then make the remaining hook code into thin domain shells. | **Chosen** |
| **B** | Framework-free `OtbSession` class plus `useSyncExternalStore` | Cleanest end state, but a rewrite of about 150 `setX` calls and every effect, with zero tests. Too risky now. A′ converges toward it. |
| **C** | Reducer or global store (Zustand, Redux) | Rejected. `GameSyncStateMachine` is already the authoritative, tested model, and most hook state is ephemeral orchestration state. |
| **D** | Extract only pure helpers | Rejected. It gives no locality per domain. |

**Why A′ over A.** A plain function of `(ctx, args)` can be unit-tested in vitest's node environment with a real `GameSyncStateMachine`, fake adapters, a fake engine and fake audio. A body inside a custom hook cannot, because the repo has no `@testing-library/react` and no DOM. A′ gives Option B's testability without touching React's state semantics. Each extracted body is one step of a later migration to B.

## 4. Design

### 4.1 Controller context (`src/ui/controller/context.ts`)

```ts
type ControllerCtx = ControllerRefs & ControllerSetters & { ports: ControllerPorts };
```

- **`ControllerRefs`** is the `refs` part of `useControllerStore()` (which also owns every `useState`, so values and setters stay together). Every `useRef` of the old hook moves there **verbatim, under its existing name**. Singletons stay lazily initialized in refs exactly as before.
- **`ControllerSetters`** holds every `useState` setter (stable by React's guarantee), plus the three existing mirror-writing wrappers: `setIsBoardCalibrated`, `setBoardSetupCheck`, `setPendingStartGameConfig`.
- **`ControllerPorts`** holds the cross-domain callbacks that bodies call: `executeSyncActions`, `syncSnapshot`, `speakSystemError`, `getActivePlatform`, `captureCurrentFrameImageData`, `recordVisionInvocation`, `reprojectReferenceFrameIfValid`, and the late-bound AI and setup runners. Ports are filled in on every render. They are **only ever read at call time** (`ctx.ports.x(...)` inside handlers), **never captured, and never placed in dependency arrays**.
- `ctx` is **one stable object** per controller instance, stored in a ref and refreshed with `Object.assign` on every render. Stale-closure hazards are therefore impossible for anything read through it.

**Mechanical-move rule.** Inside an extracted function, the body starts by destructuring the names it uses from `ctx`:

```ts
const { cornersRef, stateMachineRef, setAiVisionError } = ctx;
const { executeSyncActions } = ctx.ports;
```

After that the body is **byte-for-byte the original**. A script checks this (§8, "moved-code check").

Values captured at render time (`engineId`, `cameraActive`, `maiaSettings`, `cameraFacingMode`, `selectedDeviceId`, `wakeLockEnabled`, `isGameActive`, `snapshot.*`, `aiVisionSettings.periodicIntervalSec`) are **passed as explicit parameters**. They are never read through `ctx`.

### 4.2 Target layout

```
src/ui/controller/
  types.ts               public types + defaults (re-exported from useOtbGameController.ts)
  persistence.ts         localStorage keys, limits and loaders (AI settings / shadow log / invocation log)
  useControllerStore.ts  all refs + all useState + lazily-created singletons + setter wrappers (verbatim)
  context.ts             ControllerCtx / ControllerPorts + createControllerCtx
  syncActions.ts         applySyncActions(ctx, actions, verifiedFrame?)
  tickLoop.ts            runSyncTick(ctx)                              – 150 ms tick body
  platformEvents.ts      handlePlatformEvent(ctx, {maia, lichess, sm}, source, event)
  frameLoop.ts           handleFrameObservation(ctx, scope, obs)       – frame-loop .then body
  aiVisionTask.ts        runAiVisionTaskImpl(ctx, ...)
  setupCheck.ts          runStartSetupCheckImpl(ctx, ...)
  disambiguate.ts        runAiDisambiguateImpl(ctx, ...)
  __tests__/controllerCharacterization.test.ts
src/ui/useOtbGameController.ts   ctx creation + thin useCallback wrappers + effects + API assembly
```

The domain-hook split of the remaining shell (camera, wake lock, audio, vision engine, platform, game actions, simulator) is **phase 2** (§8). Once the bodies are out, the shell is mostly state declarations and three-line wrappers. A further split then buys less than it costs in effect-order risk, so it waits until the characterization tests exist.

### 4.3 React rules (binding for this and later phases)

1. **Keep the lifecycle effects together.** The mount effect (audio and engine re-create, engine init, Maia preload) and the unmount effect (camera, engine, wake lock, audio, adapters) stay in the root with `[]` dependencies. A dispose cleanup inside an effect with an unstable dependency would fire mid-session.
2. **Ports are read at call time only.** Never put a port or setter in a dependency array. The wrappers that the public API and effects use are `useCallback(..., [])` around `fn(ctx, …)`. Their identities stay as stable as before, so no subscription or timer restarts more often than today.
3. **Keep the effect order.** React runs effects in declaration order. The current order is:
   1. mount lifecycle
   2. telemetry
   3. first-gesture unlock
   4. platform events
   5. OAuth callback
   6. wake lock
   7. visibility (camera resume and wake lock)
   8. sync tick
   9. frame loop
   10. unmount cleanup
   11. periodic AI scheduler

   The root lists this order in a comment. The only known **load-bearing** pair is "Maia preload (1) starts before the `onLoadProgress` subscription (4)". The initial `getLoadProgress()` state seed covers it. Everything else is independent but kept in place anyway.
4. **All cross-domain mutable storage lives in refs reachable from `ctx`.** No module-level state.
5. **Constructors must stay free of side effects.** The engine and adapter constructors, and `useState`/`useRef` lazy initializers, can run twice under StrictMode.

## 5. Corrections to the first draft (from review)

- The draft said the mount-path `eng.init()` lacked a `.catch`. That was true **before this PR**; the fix for audit item 3 added it. Both mount branches now have one.
- The draft said some reference-frame writes "forget" the engine call. The frame-loop path (refs plus ack, no `setReferenceFrame`) is **deliberate**: the engine already captured its own reference via `ctx.captureReference` (`classicalDiffEngine.ts`, `hybridVisionEngine.ts`). Adding the call would change behaviour.
- The vision engine construction paths differ **on purpose**, so a factory must be construction-only:
  - progress subscription order differs;
  - Classical always gets `cornersRef`, while Neural and Hybrid get calibrated corners or `null`;
  - the publish-before-init order differs.

## 6. Deferred: kernel deduplication (phase 2, after tests exist)

The review catalogued the variants. Collapsing them is the riskiest step and is **not** done in this PR. The tables are kept here so phase 2 starts from facts. Line numbers refer to the pre-split file (`/tmp` backup, or snapshot `79e2e303`).

**Reference frame** (engine `setReferenceFrame` + `referenceFrameImageDataRef` + `referenceFrameFenRef` + `acknowledgeReferenceFrame` + `captureRefNextFrameRef`):

| Variant | Where |
|---|---|
| Full anchor (engine + refs + ack + `captureRef=false`) | `REQUEST_REFERENCE_FRAME` verified branch; manual capture; AI calibrate; AI resync; disambiguate; setup check (×9) |
| Anchor without ack, guarded by `'setReferenceFrame' in eng`, run before `onPlatformEvent(gameStart)` | gameStart, already-verified pre-game |
| Pre-commit restore (engine + refs, no ack, `captureRef` untouched) | submit rollback; `moveRejected` |
| Refs + ack, no engine call (deliberate) | frame-loop clean-frame capture |
| Uses the captured `reqEngine`, no ack | frame-loop VLM-pending commit |
| Forget (refs only, engine untouched) | stop camera; calibration reset; camera error; `resetGame` |
| Reproject engine only | `reprojectReferenceFrameIfValid` |
| Simulated `setReferenceFen` + ack | `REQUEST_REFERENCE_FRAME`; manual capture |

**Escalation bookkeeping:**

| Variant | Where |
|---|---|
| Full reset (+ UI setters) | `SUBMIT_MOVE` (+ `pendingVlmCommit`, leaves posKey); frame-loop opponent confirm (sets posKey); `resetGame` (posKey `''`) |
| Partial reset (no failed / resyncVerified, no UI) | AI resync confirm; disambiguate confirm |
| Soft backoff (`fp=null`, `at=now-6000`, `uncertain=null`) | 7 sites |
| Mark run | 6 sites |
| Mark failed | 2 sites |

**Further phase-2 items from the review:**

- **`VlmGate` kernel.** It owns `aiVisionBusy` (mutex and state), call count, invocation and shadow logs, and `pendingVlmCommit`. Both AI vision and pre-game setup use the VLM proxy and duplicate the shadow-log append.
- **`applyCorners(c, o, { manual })`.** `cornerEpochRef` must be bumped **only** by manual edits (`setCorners`, flip). AI calibrate's in-flight-edit check depends on gameStart, auto-corners and AI calibrate *not* bumping it.
- **`setup.onCalibrationChanged(...)`** replaces `resetPreGameSetupStateRef`.
- **Per-domain `resetForNewGame()`** called in order by `resetGame`.
- **Domain-hook split of the shell.**

## 7. Independent review (summary)

An independent Opus agent reviewed the first draft against the code. Its verdict was **approve with changes**:

1. Adopt A′: extract the orchestration bodies first, with tests.
2. The kernel classes as drafted would merge variants that differ on purpose (§6).
3. Add `VlmGate`, plus `pendingVlmCommit` and `cornerEpoch` semantics.
4. The migration order contradicted the effect-order rule. Keep the lifecycle effects together.
5. Add the React rules (§4.3).
6. List every value captured at render time.
7. Add the missing pieces: the periodic scheduler, telemetry, gesture unlock, `resetGame`, and the calibration → setup coupling.
8. Fix two factual errors (§5).

All were adopted. Items 2, 3 and part of 7 are scheduled as phase 2 rather than done now, because the review itself rates deduplication before tests as the riskiest step.

## 8. Implementation checklist (phase 1 — done 2026-12-12)

- [x] Extract `types.ts`, `persistence.ts`; the hook re-exports the public types, so no consumer import changed
- [x] `useControllerStore` (all 65 refs / 59 `useState`s moved verbatim) + `ControllerCtx` + `ports` (`context.ts`)
- [x] `executeSyncActions` → `syncActions.ts` (`applySyncActions`) + characterization tests
- [x] tick body → `tickLoop.ts` (`runSyncTick`) + tests
- [x] `handlePlatformEvent` → `platformEvents.ts` + gameStart tests. The effect-local `maia`, `lichess`, `sm` are passed in a `scope` object so the body is unchanged
- [x] frame-loop `.then` body → `frameLoop.ts` (`handleFrameObservation`). `cancelled` and the other per-frame locals are passed in `scope` *by value at the time the promise resolves*: the arrow `(obs) => handleFrameObservation(ctx, { cancelled, … }, obs)` reads `cancelled` when it runs, exactly as the inline body did. This is exact because the body reads `cancelled` once, synchronously, in its first statement; no nested callback reads it. The `.catch`/`.finally` stay in the hook
- [x] `runAiVisionTask`, `runStartSetupCheck`, `runAiDisambiguate` → `aiVisionTask.ts`, `setupCheck.ts`, `disambiguate.ts`
- [x] Moved-code check: each of the 7 bodies is identical to the pre-refactor snapshot after whitespace normalization, once the `ctx`/`ports`/`scope` destructuring header is ignored. No moved function contains a multi-line template literal, so re-indentation changed no string value
- [x] Root comment in the hook lists the effect order (§4.3 rule 3)
- [x] typecheck, vitest (230 existing + 19 characterization tests) and `vite build` green

### 8.1 Notes on the implementation

- **Wrappers use `[ctx]`, not `[]`.** `ctx` is created once (`useRef` guard), so `useCallback(…, [ctx])` has the same identity stability as rule 2's `[]`. Every setter wrapper in `useControllerStore` is `useCallback(…, [])`, so the setters captured in `ctx` on the first render never go stale.
- **Characterization tests** (`src/ui/controller/__tests__/controllerCharacterization.test.ts`) run the real `useControllerStore` under a minimal React shim, so every ref starts at the app's real initial value. Only the state machine, audio, engine and platform are faked. They pin these behaviours: cue suppression and deferral; SUBMIT pre-commit snapshot and escalation reset (including the variant that SUBMIT leaves `lastEscalationPosKeyRef` alone); rollback exactly once, and none when the adapter already emitted `moveRejected`; the three `REQUEST_REFERENCE_FRAME` branches; tick clean-frame / VLM-frame substitution and countdown; gameStart anchor-before-state-machine ordering (no ack), setup-check scheduling, simulated reset and Black flip. A mutation check (600 ms → 60 s freshness window) failed the suite as expected.
- **Hook size:** 4962 → ~2380 lines. The new modules total ~3.6k lines, most of it moved code.

### 8.2 Phase 2 (not started)

1. Kernel dedupe from §6 (ReferenceFrameStore, EscalationState, VlmGate, `applyCorners` with the manual-only `cornerEpoch` bump), each behind the characterization tests, adding tests for the variant rows first.
2. Characterization tests for `handleFrameObservation` (needs an observation fixture builder).
3. Then, if still worthwhile, the domain-hook split of the remaining shell (§4.2).
