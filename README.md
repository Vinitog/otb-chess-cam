# Overboard (OTB Chess Cam)

A mobile-first, ocean-themed Progressive Web App (PWA) for playing online chess (**Lichess Board API**) and human-like local practice games (**Maia-3 ONNX**) on a real physical chessboard using your phone or laptop camera — with **hands-free voice callouts**, **physical move verification**, **mismatch recovery**, and a **pluggable Computer Vision Lab**.

---

## 1. Quick Start — Frontend PWA

### Requirements
- Node.js 20+ (22 LTS recommended)

### Run Locally
```bash
npm install
npm run dev
```

Open `http://localhost:5173`. Vite automatically serves the COOP/COEP headers (`Cross-Origin-Opener-Policy: same-origin` + `Cross-Origin-Embedder-Policy: credentialless`) needed for multi-threaded WASM (Maia-3 ONNX Runtime Web & LiteRT.js).

### Build & Tests
```bash
npm run typecheck   # Strict TypeScript check
npm test            # Vitest unit & integration suite
npm run build       # Production PWA bundle (registers public/sw.js)
npm run preview     # Preview production build on http://localhost:4173
```

### Testing on a Phone (HTTPS Required for Camera)
Mobile browsers only grant `navigator.mediaDevices.getUserMedia` over **HTTPS** (or `localhost`). To test on iOS Safari / Android Chrome against your dev machine:

- **Tailscale Serve (fastest zero-config HTTPS):**
  ```bash
  tailscale serve --bg 5173
  ```
  Open the `https://<your-machine>.<tailnet>.ts.net` URL on your phone.
- **LAN + `mkcert` / Reverse Proxy:** Bind Vite to all interfaces (`npx vite --host`) and terminate local TLS with Caddy, nginx, or `mkcert`.
- **Install as PWA:** In Safari (*Share → Add to Home Screen*) or Chrome (*Install App*) to get full-screen display and Screen Wake Lock support.

---

## 2. Playing a Game

1. **Point the camera at the board.** Tap **Turn On Camera** with all four corners in view. The grid locks by itself when the picture is still; **Adjust Corners** sets it by hand.
2. **Pick an opponent.** Choose **Play Bot** (Maia, a human-like bot from 600 to 2600 Elo, running on the device) or **Play on Lichess** (quick match, Stockfish, or a friend). Colour, clock and level are remembered.
3. **Move your piece.** Overboard shows `Sending e4` for 1.5 seconds. Put the piece back in that time to cancel. A canceled move is not sent again unless you ask for it.
4. **Listen for the reply.** The opponent's move is spoken and shown as an arrow. Play it on your board and wait for the chime.

During a game:

- **Continue on Device** plays by tapping the screen, with a picker for promotion pieces. It is offered when you have less than 60 seconds left.
- **Draw offers, takeback requests and an opponent who left** appear as cards above the board and are spoken aloud. After a takeback the camera waits until your board matches the screen.
- **Tap any move** under the board to look at that position. After the game, use the replay buttons or the arrow keys.

### Without a chessboard

Lock the camera on anything with **Adjust Corners**, start a game, and tap **Continue on Device**. The developer **CV Lab** (tap the version line in Settings five times) runs the vision engines on synthetic boards, the live camera or an uploaded file.

---

## 3. Connecting Lichess (Board API)

Open **Play on Lichess**:

- **Sign in with Lichess** uses OAuth 2.0 PKCE. The app handles the redirect back.
- **Personal Access Token:** generate one at `https://lichess.org/account/oauth/token` with the scopes `board:play`, `challenge:read` and `challenge:write`, then paste the `lip_...` token.

### Official Lichess Board API Rules Enforced
- **Human accounts only** (`BOT`-flagged accounts are rejected by Lichess's Board API).
- **Public seeks (`POST /api/board/seek`)** only permit **Rapid (8m+ estimated duration), Classical, and Correspondence** time controls (`10+5`, `15+10`, `20+0`, `30+0`). Blitz and Bullet are intentionally disabled for public seeks; use **Lichess AI (Level 1–8)** or **Friend Challenge** if you want faster controls.
- **Sequential move queue & HTTP 429 guard:** Move requests serialize 1-at-a-time and enforce a strict 60-second cooldown on HTTP `429`.
- **Time Scramble escape hatch:** When your clock drops below **60 seconds**, the HUD offers a one-tap switch to **Time Scramble** mode (**Continue on Device**) so you can tap moves directly on the 2D board without camera locks.

---

## 4. Hosting on Firebase

**Firebase Hosting** is an ideal home for OTB Chess Cam because the entire PWA runs **100% client-side** (including `Classical Diff`, on-device `MobileNetV4-320` LiteRT.js WASM, and `Maia-3` ONNX Runtime Web):

- **HTTPS out of the box:** Automatic TLS on `https://<project-id>.web.app` satisfies mobile browser requirements for `navigator.mediaDevices.getUserMedia` camera access and provides a stable HTTPS redirect URI for **Lichess OAuth 2.0 PKCE**.
- **COOP/COEP headers preconfigured:** [`firebase.json`](firebase.json) already serves `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: credentialless` on all routes — enabling `SharedArrayBuffer` for multi-threaded LiteRT.js & Maia-3 WASM while still allowing CORS model downloads from HuggingFace and API calls to Lichess.
- **PWA-friendly caching:** `/`, `/index.html`, and `/sw.js` are served with `Cache-Control: no-cache`, while content-hashed `/assets/**` and versioned `/litert/**` WASM files are cached as `immutable` for 1 year.

### Quick Manual Deploy
1. Create a Firebase project in the [Firebase Console](https://console.firebase.google.com/) (Spark free tier works great).
2. Authenticate, bind your project (updates [`.firebaserc`](.firebaserc)), build, and deploy:
   ```bash
   npx firebase-tools login
   npx firebase-tools use --add
   npm run build
   npx firebase-tools deploy --only hosting
   ```
   > **Note:** Running `npm install` (or `npm ci`) automatically executes the `postinstall` script (`npm run copy:litert`), populating `public/litert/2.6.0/` before `npm run build` copies it into `dist/`.

### Auto-Deploy via GitHub Actions
[`.github/workflows/firebase-hosting.yml`](.github/workflows/firebase-hosting.yml) runs `npm ci`, verifies `public/litert/2.6.0/`, runs `npm run typecheck`, `npm test`, and `npm run build` on every push to `main` and pull request. Pushes to `main` then deploy the functions and the live Hosting channel; pull requests get a Hosting preview URL and a dry run of the functions deploy. To enable automatic deployments:

- **Option A — Repository Variable & Secret (recommended with the included workflow):**
  1. In GitHub **Settings → Secrets and variables → Actions → Variables**, add **`FIREBASE_PROJECT_ID`** set to your Firebase project ID.
  2. Create a deploy service account JSON key (via Google Cloud IAM, with the roles listed below) and add its contents in **Settings → Secrets and variables → Actions → Secrets** as **`FIREBASE_SERVICE_ACCOUNT`**.
  3. Push to `main` (or trigger the workflow manually via *Run workflow*). Until both are configured, CI still runs typecheck, tests, and build cleanly and skips the deploy step.

  The deploy service account needs these roles:

  | Role | Granted on | Why |
  |---|---|---|
  | Firebase Hosting Admin (`roles/firebasehosting.admin`) | Project | Deploy Hosting |
  | Cloud Functions Developer (`roles/cloudfunctions.developer`) | Project | Update the functions |
  | Service Usage Consumer (`roles/serviceusage.serviceUsageConsumer`) | Project | Let the CLI check that the required APIs are on |
  | Secret Manager Viewer (`roles/secretmanager.viewer`) | Secrets `OPENROUTER_API_KEY` and `DEBUG_READ_TOKEN` | Find the latest secret version (cannot read the values) |
  | Service Account User (`roles/iam.serviceAccountUser`) | The service account the functions run as, and `PROJECT_ID@appspot.gserviceaccount.com` if it exists | Deploy functions that run as that account |

  An automatic deploy only updates functions that already exist. Adding or deleting a function, or giving one a new secret, needs a manual `npx firebase-tools deploy --only functions` by a project owner first. Environment variables already set on the live functions are kept, so do not commit a `functions/.env`.
- **Option B — Interactive Firebase CLI Setup:**
  Run `npx firebase-tools init hosting:github` locally to let Firebase provision the service account and GitHub secret automatically.

---

## 5. Architecture Overview

```text
otb-chess-cam/
├── firebase.json               # Firebase Hosting config (SPA rewrite, COOP/COEP, PWA cache headers)
├── .firebaserc                 # Firebase project alias template (set via `firebase use --add`)
├── .github/workflows/
│   └── firebase-hosting.yml    # CI (npm ci, typecheck, tests, build) + conditional Firebase deploy
├── public/                     # PWA manifest, service worker (sw.js), generated LiteRT WASM assets
├── src/
│   ├── types/index.ts          # Shared contracts (a8=0..h1=63 indexing, 13 piece classes, interfaces)
│   ├── core/
│   │   ├── legalMoveTracker.ts # Probabilistic (64x13) & diff (64) legal move & castling scorer
│   │   └── gameSyncStateMachine.ts # Deterministic OTB sync, 1.5s undo, opponent lock & mismatch recovery
│   ├── cv/
│   │   ├── hybridVisionEngine.ts  # Default engine: fuses the classical and neural engines
│   │   ├── classicalDiffEngine.ts # 0 MB 4-corner warp + luma/chroma/Sobel diff engine
│   │   ├── neuralWasmEngine.ts    # On-device MobileNetV4-320 LiteRT.js WASM engine (cached)
│   │   ├── wakeOnMotion.ts        # Illumination-compensated stillness & hand-in-frame gate
│   │   ├── homography.ts          # DLT/IRLS homography warp + lighting/glare diagnostics
│   │   └── vlmCalibration.ts      # Client for the optional cloud vision proxy (functions/)
│   ├── platform/
│   │   ├── maia3Codec.ts       # Maia-3 4352-move vocabulary codec, Black mirroring, legal masking
│   │   ├── maia3.worker.ts     # Off-main-thread ONNX Runtime Web Worker (+ iOS Safari WASM fix)
│   │   ├── maia3.ts            # Local Maia-3 PlatformAdapter (600–2600 Elo, local clocks, eval bar)
│   │   └── lichess.ts          # Official Lichess Board API PlatformAdapter (PKCE, NDJSON, 429 guard)
│   ├── audio/
│   │   ├── soundEffects.ts     # Zero-dependency Web Audio synthesizer (distinct confirm/mismatch chimes)
│   │   ├── moveAnnouncer.ts    # Spaced algebraic TTS phrasing ("g 8 to f 6") + mismatch hints
│   │   └── speechEngine.ts     # AudioFeedbackManager (iOS unlock, queue hygiene, live caption log)
│   └── ui/
│       ├── useOtbGameController.ts # App controller hook (see docs/ADR-001)
│       ├── controller/         # Its parts: frame loop, platform events, setup check, persistence
│       ├── PlayView.tsx        # Setup flow, status banners, board, clocks and game controls
│       ├── ChessBoard2D.tsx    # Vector-SVG chessboard: arrows, mismatch highlights, promotion picker
│       ├── MovesPanel.tsx      # Score sheet, opening name and game replay
│       ├── GameOverCard.tsx    # Result, rematch, sharing and export
│       ├── OpponentRequests.tsx # Draw offers, takebacks, opponent left, short notices
│       ├── openings.ts         # Offline opening names, matched by position
│       ├── liveClock.ts        # Counts the running clock down between server updates
│       ├── CameraAlignCard.tsx # Camera preview, automatic lock and manual corners
│       ├── art/                # Pieces, sea creatures, scenes, WebGL ocean, game-start wave
│       ├── boardThemes.ts      # The six board themes
│       ├── SettingsModal.tsx   # Voice, board theme, engine and AI vision settings
│       └── CvLabView.tsx       # Side-by-side CV benchmark workbench
├── functions/                  # Firebase Functions: vision proxy, debug capture, client log
└── docs/                       # Architecture decisions, audits and research
```

For the full engineering research behind the verification state machine, Wake-on-Motion stillness gate, camera-switching fix, and audio-first ergonomics, see [`docs/PRIOR_ART_AND_LESSONS.md`](docs/PRIOR_ART_AND_LESSONS.md).
