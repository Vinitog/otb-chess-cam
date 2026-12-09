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
