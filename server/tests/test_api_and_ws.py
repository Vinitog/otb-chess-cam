"""Integration tests for FastAPI REST endpoints and WebSocket /ws/cv protocol."""

from __future__ import annotations

import json
import numpy as np
from fastapi.testclient import TestClient

from server.main import create_app
from server.tests.conftest import (
    STARTING_POSITION,
    encode_jpeg_b64,
    encode_jpeg_bytes,
    project_board_onto_table,
    render_synthetic_board,
    square_to_index,
)
from server.utils.image_io import decode_base64_image


def _make_move(pieces: dict[str, str], src: str, dst: str) -> dict[str, str]:
    nxt = dict(pieces)
    nxt[dst] = nxt.pop(src)
    return nxt


def test_health_and_engines_endpoints() -> None:
    client = TestClient(create_app())

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    engine_ids = {e["id"] for e in data["engines"]}
    assert {"classical_opencv", "onnx_square_query", "yolo_stub"} <= engine_ids

    classical = next(e for e in data["engines"] if e["id"] == "classical_opencv")
    assert classical["ready"] is True

    assert "cv2" in data["runtimes"]
    assert data["runtimes"]["cv2"]["installed"] is True
    assert "onnxruntime" in data["runtimes"]
    assert data["runtimes"]["onnxruntime"]["installed"] is True
    assert "ultralytics" in data["runtimes"]
    assert "gpu" in data and isinstance(data["gpu"]["available"], bool)

    eng_resp = client.get("/api/engines")
    assert eng_resp.status_code == 200
    assert len(eng_resp.json()["engines"]) >= 3


def test_rest_analyze_json_and_multipart_and_session() -> None:
    client = TestClient(create_app())

    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_make_move(STARTING_POSITION, "e2", "e4"))
    cam_ref, corners = project_board_onto_table(board_ref)
    cam_e4, _ = project_board_onto_table(board_e4, corners_norm=corners)

    # 1. Stateless JSON call with explicit reference_jpeg_b64 + debug overlay
    resp = client.post(
        "/api/cv/analyze",
        json={
            "engine": "classical_opencv",
            "jpeg_b64": encode_jpeg_b64(cam_e4),
            "reference_jpeg_b64": encode_jpeg_b64(cam_ref),
            "corners": corners,
            "timestamp": 1733690001000,
            "include_debug_overlay": True,
        },
    )
    assert resp.status_code == 200
    obs = resp.json()
    assert obs["engineId"] == "classical_opencv"
    assert obs["timestamp"] == 1733690001000
    assert obs["latencyMs"] >= 0.0
    assert obs["diffScores"] is not None and len(obs["diffScores"]) == 64
    top2 = set(np.argsort(obs["diffScores"])[-2:].tolist())
    assert top2 == {square_to_index("e2"), square_to_index("e4")}
    assert obs["debugOverlayJpegB64"] is not None
    overlay_img = decode_base64_image(obs["debugOverlayJpegB64"])
    assert overlay_img.shape == (512, 512, 3)

    # 2. Multipart upload with file + reference_file
    mp_resp = client.post(
        "/api/cv/analyze",
        files={
            "file": ("e4.jpg", encode_jpeg_bytes(cam_e4), "image/jpeg"),
            "reference_file": ("ref.jpg", encode_jpeg_bytes(cam_ref), "image/jpeg"),
        },
        data={
            "engine": "classical_opencv",
            "corners": json.dumps(corners),
        },
    )
    assert mp_resp.status_code == 200
    mp_obs = mp_resp.json()
    top2_mp = set(np.argsort(mp_obs["diffScores"])[-2:].tolist())
    assert top2_mp == {square_to_index("e2"), square_to_index("e4")}

    # 3. Stateful session_id across sequential HTTP calls
    r1 = client.post(
        "/api/cv/analyze",
        json={
            "engine": "classical_opencv",
            "session_id": "bench-1",
            "jpeg_b64": encode_jpeg_b64(cam_ref),
            "corners": corners,
        },
    )
    assert r1.status_code == 200
    assert max(r1.json()["diffScores"]) == 0.0

    r2 = client.post(
        "/api/cv/analyze",
        json={
            "engine": "classical_opencv",
            "session_id": "bench-1",
            "jpeg_b64": encode_jpeg_b64(cam_e4),
            "corners": corners,
        },
    )
    assert r2.status_code == 200
    top2_sess = set(np.argsort(r2.json()["diffScores"])[-2:].tolist())
    assert top2_sess == {square_to_index("e2"), square_to_index("e4")}

    # 4. Invalid engine returns HTTP 400
    bad_resp = client.post(
        "/api/cv/analyze",
        json={"engine": "nonexistent_engine", "jpeg_b64": encode_jpeg_b64(cam_ref)},
    )
    assert bad_resp.status_code == 400


def test_rest_auto_corners_multipart_and_json() -> None:
    client = TestClient(create_app())
    empty_board = render_synthetic_board(None)
    cam_empty, gt_corners = project_board_onto_table(empty_board)

    # Multipart upload
    resp_mp = client.post(
        "/api/cv/auto-corners",
        files={"file": ("board.jpg", encode_jpeg_bytes(cam_empty), "image/jpeg")},
        data={"include_debug_overlay": "true"},
    )
    assert resp_mp.status_code == 200
    body_mp = resp_mp.json()
    assert body_mp["detectedCorners"] is not None
    assert len(body_mp["detectedCorners"]) == 4
    assert body_mp["confidence"] >= 0.8
    assert body_mp["debugOverlayJpegB64"] is not None
    err = float(np.mean(np.abs(np.array(body_mp["detectedCorners"]) - np.array(gt_corners))))
    assert err < 0.03

    # JSON base64 upload
    resp_json = client.post(
        "/api/cv/auto-corners",
        json={"jpeg_b64": encode_jpeg_b64(cam_empty)},
    )
    assert resp_json.status_code == 200
    assert resp_json.json()["detectedCorners"] is not None


def test_websocket_cv_full_protocol() -> None:
    client = TestClient(create_app())
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_make_move(STARTING_POSITION, "e2", "e4"))
    board_hand = render_synthetic_board(STARTING_POSITION, hand_box=(0.20, 0.25, 0.80, 0.95))

    cam_ref, corners = project_board_onto_table(board_ref)
    cam_e4, _ = project_board_onto_table(board_e4, corners_norm=corners)
    cam_hand, _ = project_board_onto_table(board_hand, corners_norm=corners)

    with client.websocket_connect("/ws/cv") as ws:
        # 1. Ping/pong
        ws.send_json({"type": "ping"})
        pong = ws.receive_json()
        assert pong["type"] == "pong"

        # 2. Configure classical_opencv with board corners
        ws.send_json(
            {
                "type": "config",
                "engine": "classical_opencv",
                "corners": corners,
                "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            }
        )
        ack = ws.receive_json()
        assert ack["type"] == "config_ack"
        assert ack["ok"] is True
        assert ack["engineId"] == "classical_opencv"
        assert ack["ready"] is True

        # 3. Binary JPEG frame 1 -> establishes reference baseline
        ws.send_bytes(encode_jpeg_bytes(cam_ref))
        obs1 = ws.receive_json()
        assert obs1["engineId"] == "classical_opencv"
        assert len(obs1["diffScores"]) == 64
        assert max(obs1["diffScores"]) == 0.0
        assert obs1["isHandPresent"] is False

        # 4. Binary JPEG frames after e2->e4
        ws.send_bytes(encode_jpeg_bytes(cam_e4))
        _ = ws.receive_json()
        ws.send_bytes(encode_jpeg_bytes(cam_e4))
        obs_e4 = ws.receive_json()
        assert obs_e4["isHandPresent"] is False
        top2 = set(np.argsort(obs_e4["diffScores"])[-2:].tolist())
        assert top2 == {square_to_index("e2"), square_to_index("e4")}

        # 5. Base64 JSON frame with hand intrusion
        ws.send_json(
            {
                "type": "frame",
                "jpeg_b64": encode_jpeg_b64(cam_hand),
                "timestamp": 1733690005555,
            }
        )
        obs_hand = ws.receive_json()
        assert obs_hand["timestamp"] == 1733690005555
        assert obs_hand["isHandPresent"] is True

        # 6. Reset reference -> next frame becomes new baseline (0 diffs)
        ws.send_json({"type": "reset_reference"})
        ref_ack = ws.receive_json()
        assert ref_ack["type"] == "reference_ack"
        ws.send_bytes(encode_jpeg_bytes(cam_e4))
        obs_reset = ws.receive_json()
        assert max(obs_reset["diffScores"]) == 0.0

        # 7. Switch engine live to onnx_square_query (no weights -> clean warning, no crash)
        ws.send_json({"type": "config", "engine": "onnx_square_query", "corners": corners})
        onnx_ack = ws.receive_json()
        assert onnx_ack["engineId"] == "onnx_square_query"
        ws.send_bytes(encode_jpeg_bytes(cam_e4))
        obs_onnx = ws.receive_json()
        assert obs_onnx["engineId"] == "onnx_square_query"
        assert "probs" in obs_onnx
        assert "warning" in obs_onnx

        # 8. Malformed JSON returns error message without dropping connection
        ws.send_text("{not valid json")
        err_msg = ws.receive_json()
        assert err_msg["type"] == "error"

        # Socket still alive!
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def _make_minimal_png(width: int, height: int) -> bytes:
    """Build a tiny valid PNG header with arbitrary IHDR dimensions (for decompression-bomb testing)."""
    import struct
    import zlib

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)

    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # Minimal 1-byte compressed IDAT + IEND (header-only parse reads IHDR before touching IDAT)
    idat = zlib.compress(b"\x00")
    return sig + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def test_image_payload_limits_corrupt_small_and_decompression_bomb(monkeypatch) -> None:
    import base64
    import io
    from PIL import Image
    import pytest
    from server.utils import image_io

    client = TestClient(create_app())

    # 1. Oversized multipart upload -> HTTP 413
    oversized_bytes = b"\xff" * (image_io.MAX_IMAGE_BYTES + 128)
    resp_big_mp = client.post(
        "/api/cv/analyze",
        files={"file": ("huge.jpg", oversized_bytes, "image/jpeg")},
    )
    assert resp_big_mp.status_code == 413

    # 2. Oversized base64 JSON payload -> HTTP 413
    oversized_b64 = "A" * (image_io.MAX_BASE64_CHARS + 64)
    resp_big_json = client.post(
        "/api/cv/analyze",
        json={"jpeg_b64": oversized_b64},
    )
    assert resp_big_json.status_code == 413

    # 3. Corrupt image bytes -> HTTP 400 (not 500)
    resp_corrupt = client.post(
        "/api/cv/analyze",
        files={"file": ("bad.jpg", b"not-a-valid-image-payload", "image/jpeg")},
    )
    assert resp_corrupt.status_code == 400

    # 4. 1x1 tiny image (< MIN_IMAGE_DIM=16) -> HTTP 400
    tiny_buf = io.BytesIO()
    Image.new("RGB", (1, 1), color=(128, 128, 128)).save(tiny_buf, format="PNG")
    resp_tiny = client.post(
        "/api/cv/analyze",
        files={"file": ("tiny.png", tiny_buf.getvalue(), "image/png")},
    )
    assert resp_tiny.status_code == 400

    # 5. Decompression-bomb PNG (tiny <1KB payload claiming 20000x20000 = 400 MP) -> rejected BEFORE cv2.imdecode!
    bomb_png = _make_minimal_png(20000, 20000)
    assert len(bomb_png) < 1024
    called_cv2 = {"count": 0}
    orig_cv2 = image_io.cv2

    class _SentinelCV2:
        IMREAD_COLOR = getattr(orig_cv2, "IMREAD_COLOR", 1)

        @staticmethod
        def imdecode(*args, **kwargs):
            called_cv2["count"] += 1
            raise AssertionError("cv2.imdecode must NOT be called on decompression-bomb header")

    monkeypatch.setattr(image_io, "cv2", _SentinelCV2)
    with pytest.raises(ValueError):
        image_io.decode_image_bytes(bomb_png)
    assert called_cv2["count"] == 0
    monkeypatch.setattr(image_io, "cv2", orig_cv2)

    resp_bomb = client.post(
        "/api/cv/analyze",
        json={"jpeg_b64": base64.b64encode(bomb_png).decode("ascii")},
    )
    assert resp_bomb.status_code == 400

    # 6. Pillow fallback EXIF transpose rotates 64x32 image with Orientation=6 (90 deg CW) -> 32x64
    exif_img = Image.new("RGB", (64, 32), color=(10, 20, 30))
    exif = exif_img.getexif()
    exif[274] = 6  # Orientation: Rotate 90 CW
    exif_buf = io.BytesIO()
    exif_img.save(exif_buf, format="JPEG", exif=exif)
    monkeypatch.setattr(image_io, "cv2", None)
    decoded_exif = image_io.decode_image_bytes(exif_buf.getvalue())
    assert decoded_exif.shape == (64, 32, 3)  # height=64, width=32 after 90-deg transpose
    monkeypatch.setattr(image_io, "cv2", orig_cv2)

    # 7. render_corners_debug_overlay downscales >1024px frames so longest edge <= 1024
    big_frame = np.zeros((1500, 2000, 3), dtype=np.uint8)
    overlay_b64 = image_io.render_corners_debug_overlay(
        big_frame, [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], 0.9
    )
    overlay_rgb = image_io.decode_base64_image(overlay_b64)
    assert max(overlay_rgb.shape[:2]) <= 1024


def test_corner_validation_rejects_nan_inf_collinear_concave_and_zero_area() -> None:
    client = TestClient(create_app())
    board = render_synthetic_board(STARTING_POSITION)
    jpg_b64 = encode_jpeg_b64(board)
    jpg_bytes = encode_jpeg_bytes(board)

    bad_corner_cases = [
        # Collinear points
        [[0.1, 0.1], [0.3, 0.3], [0.6, 0.6], [0.9, 0.9]],
        # Concave (dart) quadrilateral
        [[0.1, 0.1], [0.9, 0.1], [0.4, 0.4], [0.1, 0.9]],
        # Self-intersecting (bowtie) quadrilateral
        [[0.1, 0.1], [0.9, 0.9], [0.9, 0.1], [0.1, 0.9]],
        # Near-zero-area degenerate quad
        [[0.5, 0.5], [0.50001, 0.5], [0.50001, 0.50001], [0.5, 0.50001]],
    ]

    for bad_corners in bad_corner_cases:
        resp_json = client.post(
            "/api/cv/analyze",
            json={"jpeg_b64": jpg_b64, "corners": bad_corners},
        )
        assert resp_json.status_code == 400

        resp_mp = client.post(
            "/api/cv/analyze",
            files={"file": ("b.jpg", jpg_bytes, "image/jpeg")},
            data={"corners": json.dumps(bad_corners)},
        )
        assert resp_mp.status_code == 400

    # NaN / Infinity via multipart JSON (Python json.loads accepts NaN/Infinity tokens)
    for raw_bad in (
        "[[NaN, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]",
        "[[Infinity, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]",
    ):
        resp_nan = client.post(
            "/api/cv/analyze",
            files={"file": ("b.jpg", jpg_bytes, "image/jpeg")},
            data={"corners": raw_bad},
        )
        assert resp_nan.status_code == 400


def test_bearer_token_auth_and_ws_origin_validation(monkeypatch) -> None:
    import pytest
    from starlette.websockets import WebSocketDisconnect

    monkeypatch.setenv("OTB_API_TOKEN", "super-secret-token-123")
    monkeypatch.delenv("OTB_CORS_ORIGINS", raising=False)
    client = TestClient(create_app())

    # HTTP endpoints require valid Bearer token
    assert client.get("/api/health").status_code == 401
    assert client.get("/api/engines").status_code == 401
    assert client.get("/api/health", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/api/health", headers={"Authorization": "Bearer super-secret-token-123"}).status_code == 200
    assert client.get("/api/engines", headers={"Authorization": "Bearer super-secret-token-123"}).status_code == 200

    # WS rejects missing or wrong token before accept
    with pytest.raises(WebSocketDisconnect) as exc_unauth:
        with client.websocket_connect("/ws/cv"):
            pass
    assert exc_unauth.value.code == 1008

    with pytest.raises(WebSocketDisconnect) as exc_bad_tok:
        with client.websocket_connect("/ws/cv?token=wrong"):
            pass
    assert exc_bad_tok.value.code == 1008

    # WS rejects unlisted Origin even with valid token
    with pytest.raises(WebSocketDisconnect) as exc_origin:
        with client.websocket_connect(
            "/ws/cv?token=super-secret-token-123",
            headers={"Origin": "https://evil.example"},
        ):
            pass
    assert exc_origin.value.code == 1008

    # WS accepts allowed default Origin + query token
    with client.websocket_connect(
        "/ws/cv?token=super-secret-token-123",
        headers={"Origin": "http://localhost:5173"},
    ) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

    # WS accepts Authorization: Bearer header without Origin
    with client.websocket_connect(
        "/ws/cv",
        headers={"Authorization": "Bearer super-secret-token-123"},
    ) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"

    # Explicit wildcard OTB_CORS_ORIGINS="*" allows arbitrary Origin
    monkeypatch.setenv("OTB_CORS_ORIGINS", "*")
    monkeypatch.delenv("OTB_API_TOKEN", raising=False)
    wildcard_client = TestClient(create_app())
    with wildcard_client.websocket_connect(
        "/ws/cv",
        headers={"Origin": "https://custom.example"},
    ) as ws:
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"


def test_http_session_isolation_and_lifespan_cleanup() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_make_move(STARTING_POSITION, "e2", "e4"))
    cam_ref, corners = project_board_onto_table(board_ref)
    cam_e4, _ = project_board_onto_table(board_e4, corners_norm=corners)

    app1 = create_app()
    app2 = create_app()
    c1 = TestClient(app1)
    c2 = TestClient(app2)

    # Establish session "shared-id" on app1
    r1 = c1.post(
        "/api/cv/analyze",
        json={"session_id": "shared-id", "jpeg_b64": encode_jpeg_b64(cam_ref), "corners": corners},
    )
    assert r1.status_code == 200
    assert max(r1.json()["diffScores"]) == 0.0

    # Same session_id on app2 must be completely isolated (establishes its own baseline -> 0 diffs)
    r2 = c2.post(
        "/api/cv/analyze",
        json={"session_id": "shared-id", "jpeg_b64": encode_jpeg_b64(cam_e4), "corners": corners},
    )
    assert r2.status_code == 200
    assert max(r2.json()["diffScores"]) == 0.0

    # Lifespan shutdown clears app.state.http_sessions
    app3 = create_app()
    with TestClient(app3) as c3:
        r3 = c3.post(
            "/api/cv/analyze",
            json={"session_id": "lifespan-s1", "jpeg_b64": encode_jpeg_b64(cam_ref), "corners": corners},
        )
        assert r3.status_code == 200
        assert len(app3.state.http_sessions._store) == 1
    assert len(app3.state.http_sessions._store) == 0


def test_ws_partial_config_request_id_and_error_recovery() -> None:
    client = TestClient(create_app())
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_make_move(STARTING_POSITION, "e2", "e4"))
    # Rotate 180 deg to verify Black orientation is preserved across partial config!
    rot_ref = np.ascontiguousarray(np.rot90(board_ref, 2))
    rot_e4 = np.ascontiguousarray(np.rot90(board_e4, 2))
    full_corners = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]

    with client.websocket_connect("/ws/cv") as ws:
        # 1. Configure Black orientation + corners + debug overlay
        ws.send_json(
            {
                "type": "config",
                "engine": "classical_opencv",
                "corners": full_corners,
                "orientation": "black",
                "includeDebugOverlay": True,
            }
        )
        ack1 = ws.receive_json()
        assert ack1["type"] == "config_ack" and ack1["ok"] is True

        # 2. Failed config (unknown engine) must NOT mutate existing config or drop session
        ws.send_json({"type": "config", "engine": "does_not_exist", "orientation": "white"})
        err_cfg = ws.receive_json()
        assert err_cfg["type"] == "error"

        # 3. Partial config updating only fen preserves orientation="black", corners, and includeDebugOverlay=True
        ws.send_json({"type": "config", "fen": "startpos"})
        ack2 = ws.receive_json()
        assert ack2["type"] == "config_ack" and ack2["engineId"] == "classical_opencv"

        # 4. Set reference + send JSON frame with requestId -> verifies Black orientation + overlay + requestId echo
        ws.send_json({"type": "set_reference", "jpeg_b64": encode_jpeg_b64(rot_ref)})
        assert ws.receive_json()["type"] == "reference_ack"

        ws.send_json(
            {
                "type": "frame",
                "jpeg_b64": encode_jpeg_b64(rot_e4),
                "timestamp": 123456,
                "requestId": "req-42",
            }
        )
        obs = ws.receive_json()
        assert obs["requestId"] == "req-42"
        assert obs["debugOverlayJpegB64"] is not None
        top2 = set(np.argsort(obs["diffScores"])[-2:].tolist())
        assert top2 == {square_to_index("e2"), square_to_index("e4")}

        # 5. Corrupt binary frame & invalid set_reference return error without killing socket
        ws.send_bytes(b"corrupt-bytes")
        assert ws.receive_json()["type"] == "error"

        ws.send_json({"type": "set_reference", "jpeg_b64": "not-valid-b64!!!"})
        assert ws.receive_json()["type"] == "error"

        ws.send_json({"type": "frame", "jpeg_b64": "bad", "requestId": "req-err"})
        err_frame = ws.receive_json()
        assert err_frame["type"] == "error"
        assert err_frame["requestId"] == "req-err"

        # Socket still alive!
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
