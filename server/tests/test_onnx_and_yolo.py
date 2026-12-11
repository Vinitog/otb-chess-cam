"""Unit tests for ONNXSquareQueryEngine, YoloStubEngine, and download_models catalog."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from server.download_models import MODEL_CATALOG, main as download_main
from server.engines.base import EngineConfig, PIECE_CLASSES
from server.engines.onnx_engine import ONNXModelSpec, ONNXSquareQueryEngine
from server.engines.yolo_stub import YoloStubEngine
from server.tests.conftest import STARTING_POSITION, render_synthetic_board


class _FakeORTSession:
    """Minimal mock mimicking onnxruntime.InferenceSession for pipeline testing."""

    def run(self, output_names, feed_dict):
        # Return (1, 64, 13) raw logits + (1, 64, 3) square center predictions
        logits = np.zeros((1, 64, 13), dtype=np.float32)
        logits[0, :, 0] = 6.0  # Empty by default
        logits[0, 0, 10] = 8.0  # a8 = bR (index 10)
        logits[0, 60, 6] = 8.5  # e1 = wK (index 6)

        xs = np.linspace(0.15, 0.85, 8, dtype=np.float32)
        ys = np.linspace(0.15, 0.85, 8, dtype=np.float32)
        centers = np.zeros((1, 64, 3), dtype=np.float32)
        for r in range(8):
            for c in range(8):
                centers[0, r * 8 + c] = [xs[c], ys[r], 0.05]
        return [centers, logits]  # Intentionally reversed order to verify shape-based selection!


def test_onnx_engine_clean_status_when_weights_missing(tmp_path: Path) -> None:
    engine = ONNXSquareQueryEngine(models_dir=tmp_path)
    status = engine.get_status()
    assert status.engine_id == "onnx_square_query"
    assert status.ready is False
    assert status.model_loaded is False
    assert status.requires_weights is True
    assert "download_models.py" in status.details["message"]
    assert status.details["classOrder"] == list(PIECE_CLASSES)

    board = render_synthetic_board(STARTING_POSITION)
    obs = engine.analyze(board, timestamp=1234)
    assert obs.engine_id == "onnx_square_query"
    assert obs.probs is None
    assert obs.confidence == 0.0
    assert obs.warning is not None


def test_onnx_engine_preprocess_variants() -> None:
    board = render_synthetic_board(STARTING_POSITION)

    # NCHW float32 ImageNet (chessq-lite spec)
    eng_onnx = ONNXSquareQueryEngine(
        models_dir=Path("/nonexistent"),
        spec=ONNXModelSpec(input_size=384, layout="NCHW", channels=3, dtype="float32", normalization="imagenet"),
    )
    t_onnx = eng_onnx.preprocess(board)
    assert t_onnx.shape == (1, 3, 384, 384)
    assert t_onnx.dtype == np.float32

    # NHWC uint8 RGBA (chesscam-mobilenetv4 LiteRT spec)
    eng_litert = ONNXSquareQueryEngine(
        models_dir=Path("/nonexistent"),
        spec=ONNXModelSpec(input_size=320, layout="NHWC", channels=4, dtype="uint8", normalization="none"),
    )
    t_litert = eng_litert.preprocess(board)
    assert t_litert.shape == (1, 320, 320, 4)
    assert t_litert.dtype == np.uint8
    assert int(t_litert[0, 0, 0, 3]) == 255  # Alpha channel opaque


def test_onnx_engine_full_inference_and_shape_based_output_selection(tmp_path: Path) -> None:
    engine = ONNXSquareQueryEngine(
        config=EngineConfig(include_debug_overlay=True),
        models_dir=tmp_path,
    )
    # Inject fake loaded session
    engine._session = _FakeORTSession()
    engine._backend = "onnxruntime"
    engine._input_name = "image"
    engine._output_names = ["positions", "logits"]
    engine._resolved_model_path = tmp_path / "cq-nano-384-v6-onnx-int8-r1.onnx"

    assert engine.is_loaded is True
    assert engine.get_status().ready is True

    board = render_synthetic_board(STARTING_POSITION)
    obs = engine.analyze(board, timestamp=9999)

    assert obs.probs is not None
    assert len(obs.probs) == 64
    assert all(len(row) == 13 for row in obs.probs)
    # Every square probability vector sums to ~1.0
    for row in obs.probs:
        assert abs(sum(row) - 1.0) < 1e-4

    # Verify predicted argmax classes on a8 (bR=10) and e1 (wK=6)
    assert int(np.argmax(obs.probs[0])) == 10
    assert int(np.argmax(obs.probs[60])) == 6
    assert obs.confidence > 0.7

    # Verify extrapolated outer corners from (64, 3) positions
    assert obs.detected_corners is not None
    assert len(obs.detected_corners) == 4
    assert obs.detected_corners[0][0] < 0.15  # Extrapolated left of a8 center
    assert obs.detected_corners[2][0] > 0.85  # Extrapolated right of h1 center
    assert obs.debug_overlay_jpeg_b64 is not None


def test_yolo_stub_engine_graceful_behavior(tmp_path: Path) -> None:
    engine = YoloStubEngine(models_dir=tmp_path)
    status = engine.get_status()
    assert status.engine_id == "yolo_stub"
    assert status.ready is False
    assert status.model_loaded is False

    board = render_synthetic_board(STARTING_POSITION)
    obs = engine.analyze(board, timestamp=555)
    assert obs.engine_id == "yolo_stub"
    assert obs.probs is None
    assert obs.warning is not None


def test_download_models_catalog_and_list_cli(capsys) -> None:
    assert "chessq-lite" in MODEL_CATALOG
    assert "chesscam-mobilenetv4-v5" in MODEL_CATALOG
    for art in MODEL_CATALOG.values():
        assert art.url.startswith("https://")
        assert len(art.sha256) == 64
        int(art.sha256, 16)

    rc = download_main(["--list"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "chessq-lite" in captured.out
    assert "chesscam-mobilenetv4-v5" in captured.out


def test_onnx_warped_corner_preservation_black_orientation_and_nan_logits(tmp_path: Path) -> None:
    board = render_synthetic_board(STARTING_POSITION)
    explicit_corners = [[0.20, 0.14], [0.80, 0.16], [0.88, 0.88], [0.12, 0.86]]

    # 1. When warp_before_inference=True and explicit corners are set, preserve full-frame norm_corners
    #    (do NOT overwrite them with warped-crop model_corners!)
    eng_warped = ONNXSquareQueryEngine(
        config=EngineConfig(corners=explicit_corners),
        models_dir=tmp_path,
        spec=ONNXModelSpec(warp_before_inference=True),
    )
    eng_warped._session = _FakeORTSession()
    eng_warped._backend = "onnxruntime"
    eng_warped._input_name = "image"
    eng_warped._output_names = ["positions", "logits"]
    obs_warped = eng_warped.analyze(board, timestamp=100)
    assert obs_warped.detected_corners is not None
    assert np.allclose(obs_warped.detected_corners, explicit_corners, atol=1e-5)

    # 2. When warp_before_inference=False and orientation="black", rotate probs 180 deg and corners [c2,c3,c0,c1]
    eng_white = ONNXSquareQueryEngine(
        config=EngineConfig(orientation="white"),
        models_dir=tmp_path,
        spec=ONNXModelSpec(warp_before_inference=False),
    )
    eng_white._session = _FakeORTSession()
    eng_white._backend = "onnxruntime"
    eng_white._input_name = "image"
    eng_white._output_names = ["positions", "logits"]
    obs_white = eng_white.analyze(board, timestamp=200)

    eng_black = ONNXSquareQueryEngine(
        config=EngineConfig(orientation="black"),
        models_dir=tmp_path,
        spec=ONNXModelSpec(warp_before_inference=False),
    )
    eng_black._session = _FakeORTSession()
    eng_black._backend = "onnxruntime"
    eng_black._input_name = "image"
    eng_black._output_names = ["positions", "logits"]
    obs_black = eng_black.analyze(board, timestamp=200)

    assert obs_white.probs is not None and obs_black.probs is not None
    # Fake session predicts a8(0)=bR(10) and e1(60)=wK(6); 180° flip moves 0->63 and 60->3!
    assert int(np.argmax(obs_black.probs[63])) == 10
    assert int(np.argmax(obs_black.probs[3])) == 6
    assert obs_white.detected_corners is not None and obs_black.detected_corners is not None
    c0, c1, c2, c3 = obs_white.detected_corners
    assert np.allclose(obs_black.detected_corners, [c2, c3, c0, c1], atol=1e-5)

    # 3. NaN / +/-Inf logits are sanitized cleanly before softmax and confidence calculation
    class _NaNORTSession:
        def run(self, output_names, feed_dict):
            logits = np.zeros((1, 64, 13), dtype=np.float32)
            logits[0, 0, 0] = np.nan
            logits[0, 1, 5] = np.inf
            logits[0, 2, 3] = -np.inf
            return [logits]

    eng_nan = ONNXSquareQueryEngine(models_dir=tmp_path)
    eng_nan._session = _NaNORTSession()
    eng_nan._backend = "onnxruntime"
    eng_nan._input_name = "image"
    eng_nan._output_names = ["logits"]
    obs_nan = eng_nan.analyze(board, timestamp=300)
    assert obs_nan.probs is not None
    arr = np.asarray(obs_nan.probs, dtype=np.float32)
    assert np.all(np.isfinite(arr))
    assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-4)
    assert np.isfinite(obs_nan.confidence)
    assert 0.0 <= obs_nan.confidence <= 1.0


def test_onnx_catalog_sha256_verification_and_non_loading_probe(tmp_path: Path, monkeypatch) -> None:
    from server.engines import onnx_engine, probe_all_engines

    # Tampered catalog file must be refused by both probe_status() and ONNXSquareQueryEngine()
    tampered = tmp_path / "cq-nano-384-v6-onnx-int8-r1.onnx"
    tampered.write_bytes(b"corrupted-not-matching-sha256")

    # Ensure probe_status does NOT invoke ort.InferenceSession
    called_session = {"count": 0}
    if onnx_engine.ort is not None:
        orig_cls = onnx_engine.ort.InferenceSession

        def _forbid_session(*args, **kwargs):
            called_session["count"] += 1
            raise AssertionError("InferenceSession should not be called on tampered file or probe")

        monkeypatch.setattr(onnx_engine.ort, "InferenceSession", _forbid_session)

    probe_st = ONNXSquareQueryEngine.probe_status(models_dir=tmp_path)
    assert probe_st.ready is False
    assert "SHA-256" in probe_st.details["message"]
    assert called_session["count"] == 0

    eng = ONNXSquareQueryEngine(models_dir=tmp_path)
    assert eng.is_loaded is False
    assert "SHA-256" in (eng._load_error or "")
    assert called_session["count"] == 0

    # Global probe_all_engines() succeeds without loading heavy models
    statuses = probe_all_engines()
    assert len(statuses) >= 3
    assert called_session["count"] == 0


def test_yolo_opt_in_gating_bgr_conversion_multi_box_math_and_dispose(tmp_path: Path, monkeypatch) -> None:
    from server.engines import yolo_stub

    fake_pt = tmp_path / "chess-pieces.pt"
    fake_pt.write_bytes(b"fake-checkpoint")

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    class _FakeBoxes:
        def __init__(self) -> None:
            # Two detections landing on the SAME square (a8 -> row 0, col 0 -> px 0..64):
            # High-confidence White Queen (0.95) followed by low-confidence White Bishop (0.15)
            self.xyxy = _FakeTensor(np.array([[10.0, 10.0, 50.0, 50.0], [12.0, 12.0, 48.0, 48.0]], dtype=np.float32))
            self.conf = _FakeTensor(np.array([0.95, 0.15], dtype=np.float32))
            self.cls = _FakeTensor(np.array([0, 1], dtype=np.int64))

    class _FakeResult:
        boxes = _FakeBoxes()

    captured_inputs: list[np.ndarray] = []

    class _FakeYOLO:
        names = {0: "white-queen", 1: "white-bishop"}

        def __init__(self, path: str) -> None:
            self.path = path

        def predict(self, img: np.ndarray, verbose: bool = False):
            captured_inputs.append(img.copy())
            return [_FakeResult()]

    monkeypatch.setattr(yolo_stub, "YOLO", _FakeYOLO)

    # 1. Without OTB_ALLOW_UNVERIFIED_YOLO_PT=1, auto-discovered .pt is NOT loaded!
    monkeypatch.delenv("OTB_ALLOW_UNVERIFIED_YOLO_PT", raising=False)
    eng_blocked = YoloStubEngine(models_dir=tmp_path)
    assert eng_blocked.get_status().ready is False
    assert "OTB_ALLOW_UNVERIFIED_YOLO_PT=1" in eng_blocked.get_status().details["message"]
    assert YoloStubEngine.probe_status(models_dir=tmp_path).ready is False

    # 2. With OTB_ALLOW_UNVERIFIED_YOLO_PT=1 (or explicit weights_path), YOLO loads and runs active path
    monkeypatch.setenv("OTB_ALLOW_UNVERIFIED_YOLO_PT", "1")
    assert YoloStubEngine.probe_status(models_dir=tmp_path).ready is True

    eng_active = YoloStubEngine(
        config=EngineConfig(include_debug_overlay=True),
        models_dir=tmp_path,
    )
    assert eng_active.get_status().ready is True

    # Solid distinct RGB image (R=220, G=100, B=30) so BGR reversal is unambiguous
    rgb_frame = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb_frame[:, :, 0] = 220
    rgb_frame[:, :, 1] = 100
    rgb_frame[:, :, 2] = 30

    obs = eng_active.analyze(rgb_frame, timestamp=777)
    assert len(captured_inputs) == 1
    # Verify BGR channel order passed to YOLO.predict: [B=30, G=100, R=220]
    assert captured_inputs[0][256, 256].tolist() == [30, 100, 220]

    # Verify multi-box empty probability math on square a8 (index 0):
    # Pre-normalization: empty = max(0.02, 1.0 - 0.95) = 0.05, wQ(5) = 0.95, wB(3) = 0.15
    # Sum = 1.15 -> normalized empty ~= 0.0435, wQ ~= 0.8261 (NOT empty > wQ!)
    assert obs.probs is not None
    a8_probs = obs.probs[0]
    assert int(np.argmax(a8_probs)) == 5  # wQ wins cleanly
    assert a8_probs[0] < 0.10  # empty was NOT corrupted to ~0.85 by the 0.15 bishop box!
    assert abs(sum(a8_probs) - 1.0) < 1e-4

    # Debug overlay rendered when requested
    assert obs.debug_overlay_jpeg_b64 is not None

    # dispose() clears _model
    eng_active.dispose()
    assert eng_active._model is None
    assert eng_active.get_status().ready is False


def test_download_artifact_https_only_size_cap_and_failure_cleanup(tmp_path: Path, monkeypatch) -> None:
    import urllib.error
    import urllib.request
    import pytest
    from server import download_models
    from server.download_models import ModelArtifact, _HttpsOnlyRedirectHandler, download_artifact

    # 1. Non-HTTPS artifact URL is rejected immediately
    http_art = ModelArtifact(
        key="bad-scheme",
        filename="bad.onnx",
        url="http://example.com/model.onnx",
        sha256="0" * 64,
        size_mb=1.0,
        runtime="onnxruntime",
        license_name="MIT",
        description="bad",
    )
    with pytest.raises(ValueError, match="non-HTTPS"):
        download_artifact(http_art, tmp_path)

    # 2. Non-HTTPS redirect is blocked by _HttpsOnlyRedirectHandler
    handler = _HttpsOnlyRedirectHandler()
    req = urllib.request.Request("https://example.com/model.onnx")
    with pytest.raises(urllib.error.URLError, match="Blocked non-HTTPS redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, "http://downgrade.example/model.onnx")

    # 3. Mid-stream failure / checksum mismatch cleans up .part temp file completely
    class _FailingResp:
        headers = {"Content-Length": "100"}

        def __init__(self) -> None:
            self._calls = 0

        def geturl(self) -> str:
            return "https://example.com/model.onnx"

        def read(self, n: int = -1) -> bytes:
            self._calls += 1
            if self._calls == 1:
                return b"partial-bytes"
            raise ConnectionError("network reset")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeOpener:
        def __init__(self, resp_factory):
            self._resp_factory = resp_factory

        def open(self, req, timeout=120):
            return self._resp_factory()

    good_art = ModelArtifact(
        key="test-model",
        filename="test.onnx",
        url="https://example.com/test.onnx",
        sha256="a" * 64,
        size_mb=1.0,
        runtime="onnxruntime",
        license_name="MIT",
        description="test",
    )

    monkeypatch.setattr(download_models, "_build_https_opener", lambda: _FakeOpener(_FailingResp))
    with pytest.raises(ConnectionError, match="network reset"):
        download_artifact(good_art, tmp_path)
    assert list(tmp_path.glob("*.part")) == []
    assert not (tmp_path / "test.onnx").exists()

    # 4. Oversized download exceeding max(size_mb*2, 10) MiB raises and cleans up .part file
    class _OversizedResp:
        headers = {"Content-Length": str(50 * 1024 * 1024)}

        def geturl(self) -> str:
            return "https://example.com/test.onnx"

        def read(self, n: int = -1) -> bytes:
            return b"x" * n

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(download_models, "_build_https_opener", lambda: _FakeOpener(_OversizedResp))
    with pytest.raises(RuntimeError, match="exceeds limit"):
        download_artifact(good_art, tmp_path)
    assert list(tmp_path.glob("*.part")) == []
