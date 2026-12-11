"""FastAPI + WebSocket companion Computer Vision server for OTB Chess Cam.

Run from repo root (loopback-only by default):
    server/.venv/bin/uvicorn server.main:app --host 127.0.0.1 --port 8765

Or from inside server/:
    .venv/bin/uvicorn main:app --host 127.0.0.1 --port 8765

Set OTB_API_TOKEN before exposing on non-loopback / LAN / Tailscale interfaces.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import importlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

# Allow running both as `uvicorn server.main:app` and `cd server && uvicorn main:app`
_PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from server import __version__
from server.engines import (
    BaseVisionEngine,
    ClassicalOpenCVEngine,
    EngineConfig,
    create_engine,
    probe_all_engines,
)
from server.schemas import (
    AnalyzeJsonRequest,
    AutoCornersJsonRequest,
    AutoCornersResponse,
    BoardObservationResponse,
    EngineHealthInfo,
    GpuInfo,
    HealthResponse,
    RuntimeInfo,
    WSConfigMessage,
    WSFrameMessage,
    _validate_corners,
)
from server.utils.image_io import (
    ImagePayloadTooLargeError,
    MAX_BASE64_CHARS,
    MAX_IMAGE_BYTES,
    decode_base64_image,
    decode_image_bytes,
    render_corners_debug_overlay,
)

MAX_HTTP_SESSIONS = 32
MAX_ANALYZE_JSON_BYTES = MAX_BASE64_CHARS * 2 + 256 * 1024  # image + reference + metadata
MAX_AUTOCORNERS_JSON_BYTES = MAX_BASE64_CHARS + 64 * 1024

DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "http://localhost:4173,"
    "http://127.0.0.1:4173,"
    "https://otb-chess-cam.web.app,"
    "https://otb-chess-cam.firebaseapp.com"
)

_IMAGE_B64_FIELDS = {"jpeg_b64", "image_b64", "reference_jpeg_b64"}


@dataclass
class _SessionEntry:
    engine: Optional[BaseVisionEngine] = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class _HttpSessionStore:
    """Bounded LRU store for stateful HTTP benchmarking sessions with per-session locks."""

    def __init__(self, max_size: int = MAX_HTTP_SESSIONS) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, _SessionEntry] = OrderedDict()
        self._store_lock = asyncio.Lock()

    async def get_entry(self, session_id: str) -> _SessionEntry:
        async with self._store_lock:
            entry = self._store.get(session_id)
            if entry is not None:
                self._store.move_to_end(session_id)
                return entry

            entry = _SessionEntry()
            self._store[session_id] = entry
            self._store.move_to_end(session_id)

            # Evict oldest unlocked entries beyond max_size
            while len(self._store) > self._max_size:
                evict_key: Optional[str] = None
                for key, cand in self._store.items():
                    if key != session_id and not cand.lock.locked():
                        evict_key = key
                        break
                if evict_key is None:
                    break
                evicted = self._store.pop(evict_key)
                if evicted.engine is not None:
                    evicted.engine.dispose()
                    evicted.engine = None
            return entry

    async def ensure_engine(
        self,
        entry: _SessionEntry,
        engine_id: str,
        config: EngineConfig,
    ) -> BaseVisionEngine:
        """Must be called while holding `entry.lock`."""
        if entry.engine is not None and entry.engine.engine_id == engine_id:
            entry.engine.configure(config)
            return entry.engine

        new_engine = await asyncio.to_thread(create_engine, engine_id, config)
        if entry.engine is not None:
            entry.engine.dispose()
        entry.engine = new_engine
        return new_engine

    def clear(self) -> None:
        for entry in self._store.values():
            if entry.engine is not None:
                entry.engine.dispose()
                entry.engine = None
        self._store.clear()


def _is_token_valid(provided: Optional[str], expected: str) -> bool:
    if not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _extract_bearer_token(auth_header: Optional[str]) -> Optional[str]:
    if not auth_header:
        return None
    scheme, _, token = auth_header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    stripped = token.strip()
    return stripped or None


async def _read_upload_bounded(upload: Any, max_bytes: int = MAX_IMAGE_BYTES) -> bytes:
    """Read an UploadFile in chunks, aborting with HTTP 413 as soon as max_bytes is exceeded."""
    chunks: list[bytes] = []
    total = 0
    while True:
        remaining = max_bytes - total + 1
        chunk = await upload.read(min(64 * 1024, remaining))
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds maximum allowed size of {max_bytes} bytes",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _check_json_content_length(request: Request, max_bytes: int) -> None:
    raw_len = request.headers.get("content-length")
    if not raw_len:
        return
    try:
        length = int(raw_len)
    except ValueError:
        return
    if length > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Request payload ({length} bytes) exceeds maximum allowed size of {max_bytes} bytes",
        )


def _is_image_length_validation_error(exc: ValidationError) -> bool:
    for err in exc.errors():
        if err.get("type") == "string_too_long":
            loc = err.get("loc") or ()
            if any(str(part) in _IMAGE_B64_FIELDS for part in loc):
                return True
    return False


def _probe_runtime(module_name: str, attr_version: str = "__version__") -> RuntimeInfo:
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return RuntimeInfo(installed=False)
    version = getattr(mod, attr_version, None)
    providers: Optional[list[str]] = None
    if module_name == "onnxruntime" and hasattr(mod, "get_available_providers"):
        try:
            providers = list(mod.get_available_providers())
        except Exception:
            providers = None
    return RuntimeInfo(
        installed=True,
        version=str(version) if version is not None else None,
        providers=providers,
    )


def _probe_gpu(runtimes: dict[str, RuntimeInfo]) -> GpuInfo:
    backends: list[str] = []
    devices: list[str] = []

    ort_info = runtimes.get("onnxruntime")
    if ort_info and ort_info.installed and ort_info.providers:
        gpu_providers = {
            "CUDAExecutionProvider": "onnxruntime-cuda",
            "TensorrtExecutionProvider": "onnxruntime-tensorrt",
            "CoreMLExecutionProvider": "onnxruntime-coreml",
            "DmlExecutionProvider": "onnxruntime-directml",
            "ROCMExecutionProvider": "onnxruntime-rocm",
        }
        for prov, label in gpu_providers.items():
            if prov in ort_info.providers:
                backends.append(label)

    if runtimes.get("torch") and runtimes["torch"].installed:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                backends.append("pytorch-cuda")
                for idx in range(torch.cuda.device_count()):
                    devices.append(torch.cuda.get_device_name(idx))
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                backends.append("pytorch-mps")
                devices.append("Apple MPS")
        except Exception:
            pass

    return GpuInfo(available=bool(backends), backends=backends, devices=devices)


def _probe_runtimes_and_gpu() -> tuple[dict[str, RuntimeInfo], GpuInfo]:
    runtimes = {
        "cv2": _probe_runtime("cv2"),
        "numpy": _probe_runtime("numpy"),
        "pillow": _probe_runtime("PIL"),
        "onnxruntime": _probe_runtime("onnxruntime"),
        "ai_edge_litert": _probe_runtime("ai_edge_litert"),
        "ultralytics": _probe_runtime("ultralytics"),
        "torch": _probe_runtime("torch"),
    }
    return runtimes, _probe_gpu(runtimes)


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if not hasattr(application.state, "http_sessions") or application.state.http_sessions is None:
            application.state.http_sessions = _HttpSessionStore()
        try:
            yield
        finally:
            application.state.http_sessions.clear()

    app = FastAPI(
        title="OTB Chess Cam CV Server",
        version=__version__,
        description=(
            "Optional companion Python/FastAPI Computer Vision server for OTB Chess Cam. "
            "Streams real-time chessboard observations over WebSocket (/ws/cv) and exposes "
            "REST endpoints for single-frame benchmarking and automatic corner detection."
        ),
        lifespan=lifespan,
    )

    # Isolate session state per FastAPI app instance (also works when TestClient is used without `with`).
    app.state.http_sessions = _HttpSessionStore()
    app.state.cached_runtimes_gpu: Optional[tuple[dict[str, RuntimeInfo], GpuInfo]] = None

    cors_env = os.environ.get("OTB_CORS_ORIGINS", DEFAULT_CORS_ORIGINS).strip()
    if cors_env == "*":
        allow_origins = ["*"]
    else:
        allow_origins = [o.strip() for o in cors_env.split(",") if o.strip()]

    api_token = os.environ.get("OTB_API_TOKEN", "").strip()

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_http_auth(request: Request) -> None:
        if not api_token:
            return
        token = _extract_bearer_token(request.headers.get("authorization"))
        if not _is_token_valid(token, api_token):
            raise HTTPException(
                status_code=401,
                detail="Unauthorized: missing or invalid Bearer token",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/api/health", response_model=HealthResponse, dependencies=[Depends(_require_http_auth)])
    async def health(request: Request) -> HealthResponse:
        engine_statuses = await asyncio.to_thread(probe_all_engines)
        engines = [
            EngineHealthInfo(
                id=st.engine_id,
                name=st.name,
                description=st.description,
                ready=st.ready,
                modelLoaded=st.model_loaded,
                requiresWeights=st.requires_weights,
                runtime=st.runtime,
                details=st.details,
            )
            for st in engine_statuses
        ]
        cached = request.app.state.cached_runtimes_gpu
        if cached is None:
            cached = await asyncio.to_thread(_probe_runtimes_and_gpu)
            request.app.state.cached_runtimes_gpu = cached
        runtimes, gpu = cached
        any_ready = any(e.ready for e in engines)
        return HealthResponse(
            status="ok" if any_ready else "degraded",
            version=__version__,
            engines=engines,
            runtimes=runtimes,
            gpu=gpu,
        )

    @app.get("/api/engines", dependencies=[Depends(_require_http_auth)])
    async def list_engines() -> dict[str, Any]:
        statuses = await asyncio.to_thread(probe_all_engines)
        return {
            "engines": [
                {
                    "id": st.engine_id,
                    "name": st.name,
                    "description": st.description,
                    "ready": st.ready,
                    "modelLoaded": st.model_loaded,
                    "requiresWeights": st.requires_weights,
                    "runtime": st.runtime,
                    "details": st.details,
                }
                for st in statuses
            ]
        }

    @app.post(
        "/api/cv/analyze",
        response_model=BoardObservationResponse,
        dependencies=[Depends(_require_http_auth)],
    )
    async def analyze_frame(request: Request) -> BoardObservationResponse:
        content_type = (request.headers.get("content-type") or "").lower()

        engine_id = "classical_opencv"
        corners: Optional[list[list[float]]] = None
        fen: Optional[str] = None
        timestamp: Optional[int] = None
        session_id: Optional[str] = None
        reset_reference = False
        include_debug_overlay = False
        auto_detect_corners = False
        orientation = "white"
        frame_rgb = None
        ref_rgb = None

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' upload in multipart form")
            raw_bytes = await _read_upload_bounded(upload, MAX_IMAGE_BYTES)
            try:
                frame_rgb = await asyncio.to_thread(decode_image_bytes, raw_bytes)
            except ImagePayloadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            ref_upload = form.get("reference_file")
            if ref_upload is not None and hasattr(ref_upload, "read"):
                ref_bytes = await _read_upload_bounded(ref_upload, MAX_IMAGE_BYTES)
                if ref_bytes:
                    try:
                        ref_rgb = await asyncio.to_thread(decode_image_bytes, ref_bytes)
                    except ImagePayloadTooLargeError as exc:
                        raise HTTPException(status_code=413, detail=f"Invalid reference_file: {exc}") from exc
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid reference_file: {exc}") from exc

            engine_id = str(form.get("engine") or "classical_opencv")
            corners_raw = form.get("corners")
            if corners_raw:
                try:
                    parsed = json.loads(str(corners_raw))
                    corners = _validate_corners(parsed)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid corners JSON: {exc}") from exc

            fen = str(form.get("fen")) if form.get("fen") else None
            ts_raw = form.get("timestamp")
            if ts_raw is not None and str(ts_raw).strip():
                try:
                    timestamp = int(str(ts_raw))
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail="timestamp must be an integer") from exc
            session_id = str(form.get("session_id")) if form.get("session_id") else None
            reset_reference = str(form.get("reset_reference", "")).lower() in ("1", "true", "yes")
            include_debug_overlay = str(form.get("include_debug_overlay", "")).lower() in ("1", "true", "yes")
            auto_detect_corners = str(form.get("auto_detect_corners", "")).lower() in ("1", "true", "yes")
            orientation = "black" if str(form.get("orientation", "white")).lower() == "black" else "white"
        else:
            _check_json_content_length(request, MAX_ANALYZE_JSON_BYTES)
            try:
                body = await request.json()
                req_model = AnalyzeJsonRequest.model_validate(body)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
            except ValidationError as exc:
                status_code = 413 if _is_image_length_validation_error(exc) else 400
                raise HTTPException(status_code=status_code, detail=f"Invalid JSON payload: {exc}") from exc

            b64_payload = req_model.jpeg_b64 or req_model.image_b64
            if not b64_payload:
                raise HTTPException(status_code=400, detail="Missing 'jpeg_b64' (or 'image_b64') field")
            try:
                frame_rgb = await asyncio.to_thread(decode_base64_image, b64_payload)
            except ImagePayloadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if req_model.reference_jpeg_b64:
                try:
                    ref_rgb = await asyncio.to_thread(decode_base64_image, req_model.reference_jpeg_b64)
                except ImagePayloadTooLargeError as exc:
                    raise HTTPException(status_code=413, detail=f"Invalid reference_jpeg_b64: {exc}") from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid reference_jpeg_b64: {exc}") from exc

            engine_id = req_model.engine
            corners = req_model.corners
            fen = req_model.fen
            timestamp = req_model.timestamp
            session_id = req_model.session_id
            reset_reference = req_model.reset_reference
            include_debug_overlay = req_model.include_debug_overlay
            auto_detect_corners = req_model.auto_detect_corners
            orientation = req_model.orientation

        config = EngineConfig(
            corners=corners,
            fen=fen,
            include_debug_overlay=include_debug_overlay,
            auto_detect_corners=auto_detect_corners,
            orientation=orientation,
        )

        if session_id is None:
            try:
                engine = await asyncio.to_thread(create_engine, engine_id, config)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                if reset_reference:
                    engine.reset_reference()
                if ref_rgb is not None:
                    await asyncio.to_thread(engine.set_reference_frame, ref_rgb)
                obs = await asyncio.to_thread(engine.analyze, frame_rgb, timestamp)
                return BoardObservationResponse(**obs.to_wire_dict())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            finally:
                engine.dispose()

        sessions: _HttpSessionStore = request.app.state.http_sessions
        entry = await sessions.get_entry(session_id)
        async with entry.lock:
            try:
                engine = await sessions.ensure_engine(entry, engine_id, config)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                if reset_reference:
                    engine.reset_reference()
                if ref_rgb is not None:
                    await asyncio.to_thread(engine.set_reference_frame, ref_rgb)
                obs = await asyncio.to_thread(engine.analyze, frame_rgb, timestamp)
                return BoardObservationResponse(**obs.to_wire_dict())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/cv/auto-corners",
        response_model=AutoCornersResponse,
        dependencies=[Depends(_require_http_auth)],
    )
    async def auto_corners(request: Request) -> AutoCornersResponse:
        t0 = time.perf_counter()
        content_type = (request.headers.get("content-type") or "").lower()
        include_overlay = False

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' upload in multipart form")
            raw_bytes = await _read_upload_bounded(upload, MAX_IMAGE_BYTES)
            try:
                frame_rgb = await asyncio.to_thread(decode_image_bytes, raw_bytes)
            except ImagePayloadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            include_overlay = str(form.get("include_debug_overlay", "")).lower() in ("1", "true", "yes")
        else:
            _check_json_content_length(request, MAX_AUTOCORNERS_JSON_BYTES)
            try:
                body = await request.json()
                req_model = AutoCornersJsonRequest.model_validate(body)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc
            except ValidationError as exc:
                status_code = 413 if _is_image_length_validation_error(exc) else 400
                raise HTTPException(status_code=status_code, detail=f"Invalid JSON payload: {exc}") from exc

            b64_payload = req_model.jpeg_b64 or req_model.image_b64
            if not b64_payload:
                raise HTTPException(status_code=400, detail="Missing 'jpeg_b64' (or 'image_b64') field")
            try:
                frame_rgb = await asyncio.to_thread(decode_base64_image, b64_payload)
            except ImagePayloadTooLargeError as exc:
                raise HTTPException(status_code=413, detail=str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            include_overlay = req_model.include_debug_overlay

        detector = ClassicalOpenCVEngine()
        try:
            corners, confidence, method = await asyncio.to_thread(detector.detect_corners, frame_rgb)
        finally:
            detector.dispose()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        overlay_b64 = (
            await asyncio.to_thread(render_corners_debug_overlay, frame_rgb, corners, confidence)
            if include_overlay
            else None
        )
        rounded_corners = (
            [[round(float(pt[0]), 5), round(float(pt[1]), 5)] for pt in corners]
            if corners is not None
            else None
        )
        return AutoCornersResponse(
            detectedCorners=rounded_corners,
            confidence=round(float(confidence), 4),
            latencyMs=latency_ms,
            method=method,
            debugOverlayJpegB64=overlay_b64,
        )

    @app.websocket("/ws/cv")
    async def websocket_cv(websocket: WebSocket) -> None:
        # 1. Validate Origin header BEFORE accepting the WebSocket handshake
        origin = websocket.headers.get("origin")
        if origin is not None and "*" not in allow_origins and origin not in allow_origins:
            await websocket.close(code=1008, reason="Origin not allowed")
            return

        # 2. Validate optional bearer token BEFORE accepting (Authorization header or ?token= query param)
        if api_token:
            provided_token = _extract_bearer_token(
                websocket.headers.get("authorization")
            ) or websocket.query_params.get("token")
            if not _is_token_valid(provided_token, api_token):
                await websocket.close(code=1008, reason="Unauthorized")
                return

        await websocket.accept()
        config = EngineConfig()
        engine: BaseVisionEngine = await asyncio.to_thread(create_engine, "classical_opencv", config)

        try:
            while True:
                message = await websocket.receive()
                msg_type = message.get("type")
                if msg_type == "websocket.disconnect":
                    break

                # Binary JPEG/PNG frame
                raw_bytes = message.get("bytes")
                if raw_bytes is not None:
                    try:
                        frame_rgb = await asyncio.to_thread(decode_image_bytes, raw_bytes)
                        obs = await asyncio.to_thread(engine.analyze, frame_rgb)
                    except WebSocketDisconnect:
                        raise
                    except Exception as exc:
                        await websocket.send_json(
                            {"type": "error", "error": f"Frame decode/analyze error: {exc}"}
                        )
                        continue
                    await websocket.send_json(obs.to_wire_dict())
                    continue

                # JSON text message (config, frame, reset_reference, set_reference, ping)
                text_data = message.get("text")
                if text_data is None:
                    continue

                try:
                    payload = json.loads(text_data)
                except json.JSONDecodeError as exc:
                    await websocket.send_json({"type": "error", "error": f"Invalid JSON: {exc}"})
                    continue

                if not isinstance(payload, dict):
                    await websocket.send_json({"type": "error", "error": "Expected JSON object message"})
                    continue

                kind = payload.get("type")

                if kind == "config":
                    try:
                        cfg_msg = WSConfigMessage.model_validate(payload)
                    except ValidationError as exc:
                        await websocket.send_json({"type": "error", "error": f"Invalid config: {exc}"})
                        continue

                    candidate_config = EngineConfig(
                        corners=cfg_msg.corners if cfg_msg.corners is not None else config.corners,
                        fen=cfg_msg.fen if cfg_msg.fen is not None else config.fen,
                        include_debug_overlay=(
                            cfg_msg.includeDebugOverlay
                            if cfg_msg.includeDebugOverlay is not None
                            else config.include_debug_overlay
                        ),
                        auto_detect_corners=(
                            cfg_msg.autoDetectCorners
                            if cfg_msg.autoDetectCorners is not None
                            else config.auto_detect_corners
                        ),
                        orientation=(
                            cfg_msg.orientation
                            if cfg_msg.orientation is not None
                            else config.orientation
                        ),
                    )
                    target_engine_id = cfg_msg.engine if cfg_msg.engine is not None else engine.engine_id

                    if target_engine_id != engine.engine_id:
                        try:
                            new_engine = await asyncio.to_thread(
                                create_engine, target_engine_id, candidate_config
                            )
                        except WebSocketDisconnect:
                            raise
                        except Exception as exc:
                            await websocket.send_json({"type": "error", "error": str(exc)})
                            continue
                        engine.dispose()
                        engine = new_engine
                        config = candidate_config
                    else:
                        engine.configure(candidate_config)
                        config = candidate_config

                    if cfg_msg.resetReference:
                        engine.reset_reference()

                    st = engine.get_status()
                    await websocket.send_json(
                        {
                            "type": "config_ack",
                            "ok": True,
                            "engineId": engine.engine_id,
                            "ready": st.ready,
                            "modelLoaded": st.model_loaded,
                            "details": st.details,
                        }
                    )

                elif kind == "frame":
                    req_id = payload.get("requestId")
                    try:
                        frame_msg = WSFrameMessage.model_validate(payload)
                        b64 = frame_msg.jpeg_b64 or frame_msg.image_b64
                        if not b64:
                            raise ValueError("Missing 'jpeg_b64' or 'image_b64'")
                        frame_rgb = await asyncio.to_thread(decode_base64_image, b64)
                    except WebSocketDisconnect:
                        raise
                    except Exception as exc:
                        err_payload: dict[str, Any] = {
                            "type": "error",
                            "error": f"Invalid frame message: {exc}",
                        }
                        if req_id is not None:
                            err_payload["requestId"] = req_id
                        await websocket.send_json(err_payload)
                        continue

                    prev_overlay = engine.config.include_debug_overlay
                    if frame_msg.includeDebugOverlay is not None:
                        engine.config.include_debug_overlay = frame_msg.includeDebugOverlay
                    try:
                        obs = await asyncio.to_thread(engine.analyze, frame_rgb, frame_msg.timestamp)
                    except WebSocketDisconnect:
                        raise
                    except Exception as exc:
                        err_payload = {"type": "error", "error": f"Frame analyze error: {exc}"}
                        if frame_msg.requestId is not None:
                            err_payload["requestId"] = frame_msg.requestId
                        await websocket.send_json(err_payload)
                        continue
                    finally:
                        engine.config.include_debug_overlay = prev_overlay

                    wire = obs.to_wire_dict()
                    if frame_msg.requestId is not None:
                        wire["requestId"] = frame_msg.requestId
                    await websocket.send_json(wire)

                elif kind == "reset_reference":
                    engine.reset_reference()
                    await websocket.send_json({"type": "reference_ack", "ok": True})

                elif kind == "set_reference":
                    b64 = payload.get("jpeg_b64") or payload.get("image_b64")
                    if b64 is not None:
                        if not isinstance(b64, str):
                            await websocket.send_json(
                                {"type": "error", "error": "Invalid reference frame: expected base64 string"}
                            )
                            continue
                        try:
                            ref_rgb = await asyncio.to_thread(decode_base64_image, b64)
                            await asyncio.to_thread(engine.set_reference_frame, ref_rgb)
                        except WebSocketDisconnect:
                            raise
                        except Exception as exc:
                            await websocket.send_json(
                                {"type": "error", "error": f"Invalid reference frame: {exc}"}
                            )
                            continue
                    else:
                        engine.reset_reference()
                    await websocket.send_json({"type": "reference_ack", "ok": True})

                elif kind == "ping":
                    await websocket.send_json({"type": "pong", "timestamp": int(time.time() * 1000)})

                else:
                    await websocket.send_json(
                        {"type": "error", "error": f"Unknown message type: {kind!r}"}
                    )
        except WebSocketDisconnect:
            pass
        finally:
            engine.dispose()

    return app


app = create_app()
