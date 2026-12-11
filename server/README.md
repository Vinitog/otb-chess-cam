# OTB Chess Cam — Companion Python CV Server

Optional FastAPI + WebSocket Computer Vision server for **OTB Chess Cam**. Lets the PWA's `RemotePythonEngine` stream JPEG/PNG camera frames over WebSocket (`ws://.../ws/cv`) or run single-frame HTTP benchmarks (`POST /api/cv/analyze`) so you can compare server-side CV pipelines (classical OpenCV, ONNX Runtime, LiteRT, or custom YOLO/ViT models) side-by-side against in-browser CV engines.

---

## Quick Start

```bash
cd /home/antigravity/otb-chess-cam/server

# Create virtual environment and install core dependencies
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Launch the server (binds to loopback 127.0.0.1 by default on port 8765)
.venv/bin/uvicorn main:app --host 127.0.0.1 --port 8765 --reload
```

Or from the repository root:

```bash
server/.venv/bin/uvicorn server.main:app --host 127.0.0.1 --port 8765
```

Verify health:

```bash
curl http://127.0.0.1:8765/api/health
```

---

## Security & Network Exposure

- **Loopback by default:** Bind to `--host 127.0.0.1` for local development.
- **Bearer token authentication (`OTB_API_TOKEN`):** **Required** before exposing the server on any non-loopback interface (LAN `--host 0.0.0.0`, Tailscale Serve/Funnel, or reverse proxy).
  ```bash
  export OTB_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
  .venv/bin/uvicorn main:app --host 0.0.0.0 --port 8765
  ```
  When `OTB_API_TOKEN` is set:
  - All HTTP endpoints require `Authorization: Bearer <token>` (verified in constant time with `hmac.compare_digest`).
  - WebSocket `/ws/cv` requires either `Authorization: Bearer <token>` or `?token=<token>` on the handshake URL; unauthenticated handshakes are rejected with close code `1008`.
  - When `OTB_API_TOKEN` is unset, auth is disabled for local loopback development.
- **CORS & WebSocket `Origin` validation (`OTB_CORS_ORIGINS`):**
  Defaults to explicit localhost and app origins:
  `http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,https://otb-chess-cam.web.app,https://otb-chess-cam.firebaseapp.com`.
  WebSocket handshakes with an unlisted `Origin` header are rejected before `accept()` with close code `1008`. Set `OTB_CORS_ORIGINS` to a comma-separated allowlist (or `*` only if you intentionally want wildcard access).
- **Payload & decompression-bomb limits:**
  Compressed uploads/frames are capped at **4 MiB** (~5.6 MB base64; oversized HTTP requests return `413 Payload Too Large`), and image headers are inspected lazily before pixel decoding to enforce dimensions in `[16, 4096]` per side and at most **16 megapixels**.

---

## Downloading Neural Weights (Optional)

The `classical_opencv` engine works out-of-the-box with zero model downloads. To activate `onnx_square_query`, download a verified square-query model into `server/models/`:

```bash
# Inspect available pretrained models
.venv/bin/python download_models.py --list

# Download chessq-lite ONNX (12.2 MB, runs on onnxruntime CPU/GPU)
.venv/bin/python download_models.py --model chessq-lite

# Or download MIT-licensed chesscam-mobilenetv4 v5 LiteRT (21.8 MB)
.venv/bin/pip install ai-edge-litert
.venv/bin/python download_models.py --model chesscam-mobilenetv4-v5
```

Catalog models are verified against pinned SHA-256 digests both during download and before loading in `ONNXSquareQueryEngine`.

---

## API & WebSocket Protocol

### `GET /api/health`
Returns server status, registered engines (`ready`, `modelLoaded`, `runtime`, `details`), installed ML runtimes (`cv2`, `numpy`, `pillow`, `onnxruntime`, `ai_edge_litert`, `ultralytics`, `torch`), and detected GPU accelerators. Health probes inspect weights and cached runtime metadata without reloading heavy ML models from disk.

### `POST /api/cv/auto-corners`
Estimates the 4 normalized board corners `[a8, h8, h1, a1]` using a 2-stage classical pipeline (OpenCV `findChessboardCornersSB(7x7)` homography extrapolation, falling back to contour quadrilateral search scored by internal 8x8 checkerboard periodicity).
- Accepts `multipart/form-data` (`file`, optional `include_debug_overlay=true`) or `application/json` (`{ "jpeg_b64": "...", "include_debug_overlay": false }`).
- Returns:
  ```json
  {
    "detectedCorners": [[0.12, 0.14], [0.88, 0.13], [0.91, 0.87], [0.09, 0.88]],
    "confidence": 0.95,
    "latencyMs": 14.2,
    "method": "chessboard_sb_7x7",
    "debugOverlayJpegB64": null
  }
  ```

### `POST /api/cv/analyze`
Benchmarks a single frame (or stateful sequence when `session_id` is passed).
- Accepts `multipart/form-data` (`file`, optional `reference_file`, `engine`, `corners`, `fen`, `session_id`, `reset_reference`, `include_debug_overlay`) or `application/json`:
  ```json
  {
    "engine": "classical_opencv",
    "jpeg_b64": "<base64 JPEG/PNG>",
    "reference_jpeg_b64": "<optional base64 reference frame>",
    "corners": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
    "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
    "timestamp": 1733690000000,
    "include_debug_overlay": false
  }
  ```
- Returns the canonical `BoardObservation`:
  ```json
  {
    "engineId": "classical_opencv",
    "timestamp": 1733690000000,
    "latencyMs": 5.4,
    "motionScore": 0.012,
    "isHandPresent": false,
    "diffScores": [0.01, "... 64 floats (a8..h1) ..."],
    "probs": null,
    "detectedCorners": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
    "confidence": 0.93
  }
  ```

### `WS /ws/cv`
Low-latency streaming channel for the PWA's `RemotePythonEngine`.
1. **Configure session (JSON text frame — partial updates preserve omitted fields):**
   ```json
   {
     "type": "config",
     "engine": "classical_opencv",
     "corners": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
     "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
     "resetReference": false,
     "includeDebugOverlay": false
   }
   ```
   Server replies with `{ "type": "config_ack", "ok": true, "engineId": "...", "ready": true, "modelLoaded": true, "details": {...} }`.
2. **Stream frames:**
   - **Binary frame (lowest overhead):** raw JPEG or PNG bytes.
   - **Base64 JSON frame:** `{ "type": "frame", "jpeg_b64": "...", "timestamp": 1733690000000, "requestId": "req-1" }`.
   Server replies with the canonical `BoardObservation` JSON object (echoing `requestId` when provided on JSON frames).
3. **Reference management & keepalive:**
   - `{ "type": "reset_reference" }` — next still frame becomes the new reference baseline.
   - `{ "type": "set_reference", "jpeg_b64": "..." }` — explicitly replace reference frame.
   - `{ "type": "ping" }` → `{ "type": "pong", "timestamp": ... }`.

---

## HTTPS & Local Phone Testing Notes

Mobile browsers (iOS Safari, Android Chrome) **require a secure context (`https://`)** to grant `getUserMedia` camera access on non-localhost LAN origins — and an `https://` PWA cannot connect to an insecure `ws://` WebSocket (Mixed Content is blocked).

Recommended setups for testing on a phone over Wi-Fi (always set `OTB_API_TOKEN` when exposing beyond loopback!):
1. **Tailscale Serve / Tailscale Funnel (easiest):**
   ```bash
   export OTB_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8765
   tailscale serve --bg --https=8765 http://127.0.0.1:8765
   ```
   Then point the PWA's `RemotePythonEngine` URL to `wss://<your-machine>.tailnet.ts.net:8765/ws/cv?token=<OTB_API_TOKEN>`.
2. **Local HTTPS with `mkcert` + Uvicorn TLS:**
   ```bash
   mkcert -install
   mkcert 192.168.1.42 localhost 127.0.0.1
   export OTB_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
   .venv/bin/uvicorn main:app --host 0.0.0.0 --port 8765 \
     --ssl-keyfile 192.168.1.42+2-key.pem \
     --ssl-certfile 192.168.1.42+2.pem
   ```
   Install the `mkcert` root CA on your phone (or open `https://192.168.1.42:8765/api/health` once in the phone browser to trust the cert).
3. **USB port forwarding (Android Chrome):**
   ```bash
   adb reverse tcp:8765 tcp:8765
   ```
   On the phone, `http://localhost:8765` and `ws://localhost:8765/ws/cv` are treated as secure origins with no TLS setup needed.

---

## Plugging In Custom YOLO / ViT / PyTorch Models

1. **Drop-in YOLO `.pt` checkpoint (explicit opt-in required):**
   PyTorch `.pt` checkpoints use Python `pickle` deserialization, which can execute arbitrary code if an untrusted file is placed in `server/models/`. Because of this risk, `YoloStubEngine` (`yolo_stub`) **does not auto-load** `.pt` files silently. To enable a trusted checkpoint:
   - Install Ultralytics (`pip install ultralytics`)
   - Copy your trained chess piece checkpoint (e.g. `chess-yolov11.pt`) into `server/models/`
   - Explicitly opt in via `OTB_ALLOW_UNVERIFIED_YOLO_PT=1` (or pass `weights_path=...` programmatically)
   `YoloStubEngine` maps each piece's bounding-box bottom-center onto the 8x8 warped board to emit `64x13` canonical probabilities.
2. **Drop-in ONNX ViT / ConvNeXt / MobileNet:**
   Export your model to `.onnx` with output shape `(1, 64, 13)` in FEN square order (`a8..h1`) and canonical class order `[empty, wP, wN, wB, wR, wQ, wK, bP, bN, bB, bR, bQ, bK]`, then drop it into `server/models/`. `ONNXSquareQueryEngine` auto-detects NCHW/NHWC and input resolution.
3. **Custom Python Engine class:**
   Subclass `BaseVisionEngine` in `server/engines/my_engine.py`, implement `analyze()` and `get_status()`, and register it in `ENGINE_REGISTRY` inside `server/engines/__init__.py`.

---

## Running Tests

```bash
cd /home/antigravity/otb-chess-cam
server/.venv/bin/pytest server/tests -v
```
