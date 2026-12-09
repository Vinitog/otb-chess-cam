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
