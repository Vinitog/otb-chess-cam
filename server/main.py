"""FastAPI + WebSocket companion Computer Vision server for OTB Chess Cam.

Run from repo root:
    server/.venv/bin/uvicorn server.main:app --host 0.0.0.0 --port 8765

Or from inside server/:
    .venv/bin/uvicorn main:app --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

from collections import OrderedDict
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

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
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
)
from server.utils.image_io import (
    decode_base64_image,
    decode_image_bytes,
    render_corners_debug_overlay,
)

MAX_HTTP_SESSIONS = 32


class _HttpSessionStore:
    """Bounded LRU store for stateful HTTP benchmarking sessions."""

    def __init__(self, max_size: int = MAX_HTTP_SESSIONS) -> None:
        self._max_size = max_size
        self._store: OrderedDict[str, BaseVisionEngine] = OrderedDict()

    def get_or_create(self, session_id: str, engine_id: str, config: EngineConfig) -> BaseVisionEngine:
        existing = self._store.get(session_id)
        if existing is not None and existing.engine_id == engine_id:
            self._store.move_to_end(session_id)
            existing.configure(config)
            return existing

        if existing is not None:
            existing.dispose()
            del self._store[session_id]

        engine = create_engine(engine_id, config=config)
        self._store[session_id] = engine
        self._store.move_to_end(session_id)
        while len(self._store) > self._max_size:
            _, evicted = self._store.popitem(last=False)
            evicted.dispose()
        return engine

    def clear(self) -> None:
        for eng in self._store.values():
            eng.dispose()
        self._store.clear()


_http_sessions = _HttpSessionStore()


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


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="OTB Chess Cam CV Server",
        version=__version__,
        description=(
            "Optional companion Python/FastAPI Computer Vision server for OTB Chess Cam. "
            "Streams real-time chessboard observations over WebSocket (/ws/cv) and exposes "
            "REST endpoints for single-frame benchmarking and automatic corner detection."
        ),
    )

    cors_env = os.environ.get("OTB_CORS_ORIGINS", "*").strip()
    allow_origins = ["*"] if cors_env == "*" else [o.strip() for o in cors_env.split(",") if o.strip()]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        engine_statuses = probe_all_engines()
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
        runtimes = {
            "cv2": _probe_runtime("cv2"),
            "numpy": _probe_runtime("numpy"),
            "pillow": _probe_runtime("PIL"),
            "onnxruntime": _probe_runtime("onnxruntime"),
            "ai_edge_litert": _probe_runtime("ai_edge_litert"),
            "ultralytics": _probe_runtime("ultralytics"),
            "torch": _probe_runtime("torch"),
        }
        gpu = _probe_gpu(runtimes)
        any_ready = any(e.ready for e in engines)
        return HealthResponse(
            status="ok" if any_ready else "degraded",
            version=__version__,
            engines=engines,
            runtimes=runtimes,
            gpu=gpu,
        )

    @app.get("/api/engines")
    async def list_engines() -> dict[str, Any]:
        statuses = probe_all_engines()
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

    @app.post("/api/cv/analyze", response_model=BoardObservationResponse)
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
            raw_bytes = await upload.read()
            try:
                frame_rgb = decode_image_bytes(raw_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            ref_upload = form.get("reference_file")
            if ref_upload is not None and hasattr(ref_upload, "read"):
                ref_bytes = await ref_upload.read()
                if ref_bytes:
                    try:
                        ref_rgb = decode_image_bytes(ref_bytes)
                    except ValueError as exc:
                        raise HTTPException(status_code=400, detail=f"Invalid reference_file: {exc}") from exc

            engine_id = str(form.get("engine") or "classical_opencv")
            corners_raw = form.get("corners")
            if corners_raw:
                try:
                    parsed = json.loads(str(corners_raw))
                    if not isinstance(parsed, list) or len(parsed) != 4:
                        raise ValueError("corners must be a 4-element list of [x, y]")
                    corners = [[float(p[0]), float(p[1])] for p in parsed]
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
            try:
                body = await request.json()
                req_model = AnalyzeJsonRequest.model_validate(body)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

            b64_payload = req_model.jpeg_b64 or req_model.image_b64
            if not b64_payload:
                raise HTTPException(status_code=400, detail="Missing 'jpeg_b64' (or 'image_b64') field")
            try:
                frame_rgb = decode_base64_image(b64_payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if req_model.reference_jpeg_b64:
                try:
                    ref_rgb = decode_base64_image(req_model.reference_jpeg_b64)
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

        ephemeral = session_id is None
        try:
            if ephemeral:
                engine = create_engine(engine_id, config=config)
            else:
                engine = _http_sessions.get_or_create(session_id, engine_id, config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            if reset_reference:
                engine.reset_reference()
            if ref_rgb is not None:
                engine.set_reference_frame(ref_rgb)
            obs = engine.analyze(frame_rgb, timestamp=timestamp)
            return BoardObservationResponse(**obs.to_wire_dict())
        finally:
            if ephemeral:
                engine.dispose()

    @app.post("/api/cv/auto-corners", response_model=AutoCornersResponse)
    async def auto_corners(request: Request) -> AutoCornersResponse:
        t0 = time.perf_counter()
        content_type = (request.headers.get("content-type") or "").lower()
        include_overlay = False

        if "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=400, detail="Missing 'file' upload in multipart form")
            raw_bytes = await upload.read()
            try:
                frame_rgb = decode_image_bytes(raw_bytes)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            include_overlay = str(form.get("include_debug_overlay", "")).lower() in ("1", "true", "yes")
        else:
            try:
                body = await request.json()
                req_model = AutoCornersJsonRequest.model_validate(body)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

            b64_payload = req_model.jpeg_b64 or req_model.image_b64
            if not b64_payload:
                raise HTTPException(status_code=400, detail="Missing 'jpeg_b64' (or 'image_b64') field")
            try:
                frame_rgb = decode_base64_image(b64_payload)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            include_overlay = req_model.include_debug_overlay

        detector = ClassicalOpenCVEngine()
        try:
            corners, confidence, method = detector.detect_corners(frame_rgb)
        finally:
            detector.dispose()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        overlay_b64 = (
            render_corners_debug_overlay(frame_rgb, corners, confidence) if include_overlay else None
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
        await websocket.accept()
        config = EngineConfig()
        engine: BaseVisionEngine = create_engine("classical_opencv", config=config)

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
                        frame_rgb = decode_image_bytes(raw_bytes)
                        obs = engine.analyze(frame_rgb)
                        await websocket.send_json(obs.to_wire_dict())
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "error": f"Frame decode/analyze error: {exc}"})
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

                    config = EngineConfig(
                        corners=cfg_msg.corners if cfg_msg.corners is not None else config.corners,
                        fen=cfg_msg.fen if cfg_msg.fen is not None else config.fen,
                        include_debug_overlay=cfg_msg.includeDebugOverlay,
                        auto_detect_corners=cfg_msg.autoDetectCorners,
                        orientation=cfg_msg.orientation,
                    )

                    if cfg_msg.engine != engine.engine_id:
                        try:
                            new_engine = create_engine(cfg_msg.engine, config=config)
                        except ValueError as exc:
                            await websocket.send_json({"type": "error", "error": str(exc)})
                            continue
                        engine.dispose()
                        engine = new_engine
                    else:
                        engine.configure(config)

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
                    try:
                        frame_msg = WSFrameMessage.model_validate(payload)
                        b64 = frame_msg.jpeg_b64 or frame_msg.image_b64
                        if not b64:
                            raise ValueError("Missing 'jpeg_b64' or 'image_b64'")
                        frame_rgb = decode_base64_image(b64)
                    except (ValidationError, ValueError) as exc:
                        await websocket.send_json({"type": "error", "error": f"Invalid frame message: {exc}"})
                        continue

                    prev_overlay = engine.config.include_debug_overlay
                    if frame_msg.includeDebugOverlay is not None:
                        engine.config.include_debug_overlay = frame_msg.includeDebugOverlay
                    try:
                        obs = engine.analyze(frame_rgb, timestamp=frame_msg.timestamp)
                    finally:
                        engine.config.include_debug_overlay = prev_overlay

                    await websocket.send_json(obs.to_wire_dict())

                elif kind == "reset_reference":
                    engine.reset_reference()
                    await websocket.send_json({"type": "reference_ack", "ok": True})

                elif kind == "set_reference":
                    b64 = payload.get("jpeg_b64") or payload.get("image_b64")
                    if b64:
                        try:
                            ref_rgb = decode_base64_image(str(b64))
                            engine.set_reference_frame(ref_rgb)
                        except ValueError as exc:
                            await websocket.send_json({"type": "error", "error": f"Invalid reference frame: {exc}"})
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
