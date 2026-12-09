# OTB Chess Cam

A mobile-first, dark-OLED Progressive Web App (PWA) for playing online chess (**Lichess Board API**) and human-like local practice games (**Maia-3 ONNX**) on a real physical chessboard using your phone or laptop camera — with **hands-free voice callouts**, **physical move verification**, **mismatch recovery**, and a **pluggable Computer Vision Lab**.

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
- **Install as PWA:** In Safari (*Share → Add to Home Screen*) or Chrome (*Install App*) to get full-screen OLED display and Screen Wake Lock support.

---

## 2. Zero-Hardware Dry Run (Try It Immediately)

You do **not** need a physical chessboard, tripod, or Lichess account to test the complete game & voice loop:

1. **Simulated Camera Dry-Run (Default Engine):**
   - Open the **Play** tab — `Simulated Camera (Dry-Run)` is selected by default.
   - Under **Setup → Opponent**, keep **Maia-3 Practice** selected (with **Offline Heuristic Fallback** enabled if you are offline or want instant zero-download play, or click **Preload** to download the 10.8 MB `Maia-3 5M` ONNX model).
   - Click **Start Maia-3 Practice Game** (tap anywhere first or hit **Unlock Audio** in the top bar for voice callouts & chimes).
   - Tap squares on the 2D board (or pick a move in the **Simulated Camera Dry-Run Dock**) to simulate moving a physical piece. Watch the ~1s settle → **1.5s physical undo window** (`Sending e4... move piece back to cancel`) → commit!
   - When Maia-3 replies, the app locks outgoing moves and announces the move aloud (`Opponent played: e7 → e5`). Use the dry-run buttons to test:
     - **Place Opponent Move Correctly** → confirmation chime & unlocks your turn.
     - **Place Opponent on WRONG Square** → triggers `MISMATCH_RECOVERY` with targeted square hints.
     - **Half-Complete Castling** → tests partial-castle guidance (`Move rook h8 to f8`).
     - **Hold Hand in Frame** / **Put Piece Back (Undo)** → pauses or cancels the 1.5s undo window.
2. **CV Lab Synthetic Generator:**
   - Open the **CV Lab** tab, keep **Synthetic Generator** selected (`Start Position`, `1. e4`, `2. Nf3`, `Kingside Castling O-O`), adjust **Perspective Tilt** and **Brightness Shift**, and click **Run Benchmark** to compare `Classical Diff`, `Neural WASM`, and `Remote Python Server` side-by-side.

---

## 3. Optional Companion Python CV Server

The PWA runs **100% client-side** (`Classical Diff` 0 MB or `Browser Neural MobileNetV4-320` 21.8 MB cached via LiteRT.js WASM). For desktop GPU acceleration or custom OpenCV/ONNX/YOLO experiments, start the optional FastAPI server under [`server/`](server/README.md):

```bash
cd server
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Launch on port 8000 (matches the PWA's default ws://localhost:8000/ws/cv URL)
.venv/bin/uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Verify health:
```bash
curl http://localhost:8000/api/health
```

### Optional Pretrained Neural Weights
`classical_opencv` works out of the box with zero downloads. To enable neural square-query inference on the server:
```bash
cd server
.venv/bin/python download_models.py --list
.venv/bin/python download_models.py --model chessq-lite             # 12.2 MB ONNX (CPU/CUDA)
.venv/bin/python download_models.py --model chesscam-mobilenetv4-v5 # 21.8 MB LiteRT (.tflite)
```

In the PWA (**Play → Setup → CV Engine** or **CV Lab**), select **Remote Python Server**, confirm `ws://localhost:8000/ws/cv`, and click **Health** to inspect available runtimes/GPUs.

Run backend tests:
```bash
server/.venv/bin/pytest server/tests -v
```

---

## 4. Connecting Lichess (Board API)

Open **Play → Setup → Opponent → Lichess Board API**:

- **Personal Access Token (fastest for personal use):**
  1. Generate a token at `https://lichess.org/account/oauth/token` with scopes: `board:play`, `challenge:read`, `challenge:write`.
  2. Paste the `lip_...` token into the PAT field and click **Connect**.
- **OAuth 2.0 PKCE:**
  - Enter a client ID (e.g., `otb-chess-cam`) and click **OAuth Login**. The PWA handles the `?code=...&state=...` redirect callback automatically on return.

### Official Lichess Board API Rules Enforced
- **Human accounts only** (`BOT`-flagged accounts are rejected by Lichess's Board API).
- **Public seeks (`POST /api/board/seek`)** only permit **Rapid (8m+ estimated duration), Classical, and Correspondence** time controls (`10+5`, `15+10`, `20+0`, `30+0`). Blitz and Bullet are intentionally disabled for public seeks; use **Lichess AI (Level 1–8)** or **Friend Challenge** if you want faster controls.
- **Sequential move queue & HTTP 429 guard:** Move requests serialize 1-at-a-time and enforce a strict 60-second cooldown on HTTP `429`.
- **Time Scramble escape hatch:** When your clock drops below **60 seconds**, the HUD offers a one-tap switch to **Time Scramble** mode so you can tap moves directly on the 2D board without camera locks.

---

## 5. Hosting on Firebase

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
[`.github/workflows/firebase-hosting.yml`](.github/workflows/firebase-hosting.yml) runs `npm ci`, verifies `public/litert/2.6.0/`, runs `npm run typecheck`, `npm test`, and `npm run build` on every push to `main` and pull request. To enable automatic deployments (live channel on `main`, preview URLs on PRs):

- **Option A — Repository Variable & Secret (recommended with the included workflow):**
  1. In GitHub **Settings → Secrets and variables → Actions → Variables**, add **`FIREBASE_PROJECT_ID`** set to your Firebase project ID.
  2. Create a Firebase Hosting service account JSON key (via Google Cloud IAM with the *Firebase Hosting Admin* role) and add its contents in **Settings → Secrets and variables → Actions → Secrets** as **`FIREBASE_SERVICE_ACCOUNT`**.
  3. Push to `main` (or trigger the workflow manually via *Run workflow*). Until both are configured, CI still runs typecheck, tests, and build cleanly and skips the deploy step.
- **Option B — Interactive Firebase CLI Setup:**
  Run `npx firebase-tools init hosting:github` locally to let Firebase provision the service account and GitHub secret automatically.

### Note on the Optional Python CV Server
Firebase Hosting serves static frontend assets only — the optional FastAPI/WebSocket CV server under [`server/`](server/README.md) is **not** hosted on Firebase Hosting. Most players do not need it (both `Classical Diff` and `Browser Neural MobileNetV4-320` run locally in the browser); if you want remote GPU/CPU inference, run `server/` locally on your machine or deploy it separately as a container (for example on **Google Cloud Run**).

---

## 6. Architecture Overview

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
│   │   ├── wakeOnMotion.ts     # Illumination-compensated stillness & hand-in-frame gate
│   │   ├── homography.ts       # DLT/IRLS homography warp + pre-game lighting/glare diagnostics
│   │   ├── classicalDiffEngine.ts # 0 MB 4-corner warp + luma/chroma/Sobel diff engine
│   │   ├── neuralWasmEngine.ts # On-device MobileNetV4-320 LiteRT.js WASM engine (cached in IDB/Cache)
│   │   ├── remotePythonEngine.ts # WebSocket JPEG streamer + HTTP health/auto-corners client
│   │   └── simulatedEngine.ts  # Camera-less dry-run engine (moves, mistakes, partial castle, hand)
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
│       ├── useOtbGameController.ts # Unified app controller hook (camera, tick loop, WakeLock, OAuth)
│       ├── PlayView.tsx        # Glanceable HUD banners, 2D board, clocks, Dry-Run Dock, captions
│       ├── ChessBoard2D.tsx    # Interactive vector-SVG chessboard with arrows & mismatch highlights
│       ├── SetupPanel.tsx      # Maia-3 / Lichess / CV Engine / Audio settings drawer
│       ├── CalibrateView.tsx   # Touch-draggable 4-corner quad, 8x8 grid, glare meter, 8x8 heatmap
│       ├── CvLabView.tsx       # Side-by-side CV benchmark workbench (Synthetic / Camera / Upload)
│       └── cameraUtils.ts      # Track-stop-before-switch camera helper & synthetic board renderer
├── server/                     # Optional FastAPI + WebSocket Python CV server (OpenCV / ONNX / YOLO)
└── docs/
    └── PRIOR_ART_AND_LESSONS.md # 2020–2026 OTB CV & e-board prior-art analysis & UX failure mitigations
```

For the full engineering research behind the verification state machine, Wake-on-Motion stillness gate, camera-switching fix, and audio-first ergonomics, see [`docs/PRIOR_ART_AND_LESSONS.md`](docs/PRIOR_ART_AND_LESSONS.md).
