"""Unit tests for ClassicalOpenCVEngine: warp, diff detection, lighting invariance, motion, auto-corners."""

from __future__ import annotations

import numpy as np

from server.engines.base import EngineConfig
from server.engines.classical_opencv import ClassicalOpenCVEngine, resolve_corners_px, warp_board_perspective
from server.tests.conftest import (
    STARTING_POSITION,
    project_board_onto_table,
    render_synthetic_board,
    square_to_index,
)


def _apply_move(pieces: dict[str, str], moves: list[tuple[str, str]]) -> dict[str, str]:
    updated = dict(pieces)
    for src, dst in moves:
        piece = updated.pop(src)
        updated[dst] = piece
    return updated


def test_perspective_warp_opencv_and_pil_fallback_agree() -> None:
    top_down = render_synthetic_board(STARTING_POSITION)
    cam_frame, corners = project_board_onto_table(top_down)
    h, w = cam_frame.shape[:2]
    corners_px, _, used_fallback = resolve_corners_px(corners, w, h)
    assert not used_fallback

    warped_cv = warp_board_perspective(cam_frame, corners_px, use_cv2=True)
    warped_pil = warp_board_perspective(cam_frame, corners_px, use_cv2=False)

    assert warped_cv.shape == (512, 512, 3)
    assert warped_pil.shape == (512, 512, 3)
    # Both warps should recover the original top-down board accurately
    mae_cv = float(np.mean(np.abs(warped_cv.astype(np.float32) - top_down.astype(np.float32))))
    mae_pil = float(np.mean(np.abs(warped_pil.astype(np.float32) - top_down.astype(np.float32))))
    assert mae_cv < 12.0
    assert mae_pil < 14.0


def test_move_diff_detection_e2e4_under_perspective_warp() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_apply_move(STARTING_POSITION, [("e2", "e4")]))

    cam_ref, corners = project_board_onto_table(board_ref)
    cam_e4, _ = project_board_onto_table(board_e4, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners))
    obs_ref = engine.analyze(cam_ref, timestamp=1000)
    assert obs_ref.diff_scores is not None
    assert max(obs_ref.diff_scores) == 0.0
    assert not obs_ref.is_hand_present

    # Send two steady frames after the move so motion settles
    _ = engine.analyze(cam_e4, timestamp=1500)
    obs_e4 = engine.analyze(cam_e4, timestamp=2000)

    assert obs_e4.diff_scores is not None
    assert len(obs_e4.diff_scores) == 64
    assert not obs_e4.is_hand_present
    assert obs_e4.motion_score < 0.02

    e2_idx = square_to_index("e2")
    e4_idx = square_to_index("e4")
    top2 = np.argsort(obs_e4.diff_scores)[-2:][::-1].tolist()
    assert set(top2) == {e2_idx, e4_idx}

    other_max = max(s for i, s in enumerate(obs_e4.diff_scores) if i not in (e2_idx, e4_idx))
    assert min(obs_e4.diff_scores[e2_idx], obs_e4.diff_scores[e4_idx]) > 0.35
    assert min(obs_e4.diff_scores[e2_idx], obs_e4.diff_scores[e4_idx]) > other_max * 3.0


def test_move_diff_detection_pil_fallback_engine() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_nf3 = render_synthetic_board(_apply_move(STARTING_POSITION, [("g1", "f3")]))
    cam_ref, corners = project_board_onto_table(board_ref)
    cam_nf3, _ = project_board_onto_table(board_nf3, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners), force_pil_fallback=True)
    assert "fallback" in engine.get_status().runtime
    engine.analyze(cam_ref)
    engine.analyze(cam_nf3)
    obs = engine.analyze(cam_nf3)

    assert obs.diff_scores is not None
    top2 = set(np.argsort(obs.diff_scores)[-2:].tolist())
    assert top2 == {square_to_index("g1"), square_to_index("f3")}


def test_castling_detects_all_four_squares() -> None:
    pieces = dict(STARTING_POSITION)
    pieces.pop("f1")
    pieces.pop("g1")
    board_before = render_synthetic_board(pieces)
    board_after = render_synthetic_board(_apply_move(pieces, [("e1", "g1"), ("h1", "f1")]))

    cam_before, corners = project_board_onto_table(board_before)
    cam_after, _ = project_board_onto_table(board_after, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners))
    engine.analyze(cam_before)
    engine.analyze(cam_after)
    obs = engine.analyze(cam_after)

    assert obs.diff_scores is not None
    top4 = set(np.argsort(obs.diff_scores)[-4:].tolist())
    expected = {square_to_index(sq) for sq in ("e1", "f1", "g1", "h1")}
    assert top4 == expected


def test_lighting_shift_invariance() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    # Apply substantial +35 brightness shift & 1.15x contrast increase along with e2->e4
    board_bright = render_synthetic_board(
        _apply_move(STARTING_POSITION, [("e2", "e4")]),
        brightness_shift=35.0,
        contrast_scale=1.15,
    )
    cam_ref, corners = project_board_onto_table(board_ref)
    cam_bright, _ = project_board_onto_table(board_bright, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners))
    engine.analyze(cam_ref)
    engine.analyze(cam_bright)
    obs = engine.analyze(cam_bright)

    assert obs.diff_scores is not None
    top2 = set(np.argsort(obs.diff_scores)[-2:].tolist())
    assert top2 == {square_to_index("e2"), square_to_index("e4")}
    # Background unchanged squares should remain suppressed
    unchanged = [
        s for i, s in enumerate(obs.diff_scores) if i not in (square_to_index("e2"), square_to_index("e4"))
    ]
    assert float(np.median(unchanged)) < 0.08


def test_motion_gating_and_hand_intrusion_dynamic_and_static() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_hand = render_synthetic_board(STARTING_POSITION, hand_box=(0.25, 0.30, 0.78, 0.98))
    board_moved = render_synthetic_board(_apply_move(STARTING_POSITION, [("d2", "d4")]))

    cam_ref, corners = project_board_onto_table(board_ref)
    cam_hand, _ = project_board_onto_table(board_hand, corners_norm=corners)
    cam_moved, _ = project_board_onto_table(board_moved, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners))

    # 1. Steady initial frames
    obs0 = engine.analyze(cam_ref, timestamp=100)
    obs1 = engine.analyze(cam_ref, timestamp=200)
    assert obs1.motion_score < 0.02
    assert not obs1.is_hand_present
    assert obs0.confidence > 0.8

    # 2. Hand enters frame -> dynamic motion triggers hand detection
    obs_enter = engine.analyze(cam_hand, timestamp=300)
    assert obs_enter.motion_score >= 0.14
    assert obs_enter.is_hand_present

    # 3. Hand hovers completely still -> static occlusion guard STILL flags hand!
    obs_hover = engine.analyze(cam_hand, timestamp=400)
    assert obs_hover.motion_score < 0.02
    assert obs_hover.is_hand_present

    # 4. Hand withdraws and board settles on d2->d4
    _ = engine.analyze(cam_moved, timestamp=500)
    obs_settled = engine.analyze(cam_moved, timestamp=600)
    assert obs_settled.motion_score < 0.02
    assert not obs_settled.is_hand_present
    assert obs_settled.diff_scores is not None
    top2 = set(np.argsort(obs_settled.diff_scores)[-2:].tolist())
    assert top2 == {square_to_index("d2"), square_to_index("d4")}


def test_auto_corner_detection_empty_and_occupied_boards() -> None:
    engine = ClassicalOpenCVEngine()

    # Case 1: Empty board tilted in perspective -> 7x7 saddle corner strategy
    empty_board = render_synthetic_board(None)
    cam_empty, gt_corners = project_board_onto_table(empty_board)
    det_empty, conf_empty, method_empty = engine.detect_corners(cam_empty)
    assert det_empty is not None
    assert conf_empty >= 0.85
    assert method_empty == "chessboard_sb_7x7"
    err_empty = float(np.mean(np.abs(np.array(det_empty) - np.array(gt_corners))))
    assert err_empty < 0.03

    # Case 2: Occupied starting position -> contour + checkerboard grid scoring
    full_board = render_synthetic_board(STARTING_POSITION)
    cam_full, gt_corners_full = project_board_onto_table(full_board, border_px=0)
    det_full, conf_full, _ = engine.detect_corners(cam_full)
    assert det_full is not None
    assert conf_full >= 0.45
    err_full = float(np.mean(np.abs(np.array(det_full) - np.array(gt_corners_full))))
    assert err_full < 0.05


def test_black_orientation_flips_board_180_degrees() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_e4 = render_synthetic_board(_apply_move(STARTING_POSITION, [("e2", "e4")]))
    # Rotate images 180 degrees to simulate camera facing from Black's side
    rot_ref = np.ascontiguousarray(np.rot90(board_ref, 2))
    rot_e4 = np.ascontiguousarray(np.rot90(board_e4, 2))

    engine = ClassicalOpenCVEngine(
        EngineConfig(corners=[[0, 0], [1, 0], [1, 1], [0, 1]], orientation="black")
    )
    engine.analyze(rot_ref)
    engine.analyze(rot_e4)
    obs = engine.analyze(rot_e4)
    assert obs.diff_scores is not None
    top2 = set(np.argsort(obs.diff_scores)[-2:].tolist())
    assert top2 == {square_to_index("e2"), square_to_index("e4")}


def test_configure_corner_and_orientation_change_resets_ref_and_motion() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    cam_ref, corners = project_board_onto_table(board_ref)
    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners, orientation="white"))

    engine.analyze(cam_ref, timestamp=100)
    assert engine._ref_features is not None
    assert engine._prev_motion_gray is not None

    # Non-geometry change (debug overlay) must NOT drop reference
    engine.configure(EngineConfig(corners=corners, orientation="white", include_debug_overlay=True))
    assert engine._ref_features is not None
    assert engine._prev_motion_gray is not None

    # Changing orientation must reset both _ref_features and _prev_motion_gray
    engine.configure(EngineConfig(corners=corners, orientation="black"))
    assert engine._ref_features is None
    assert engine._prev_motion_gray is None

    # Re-establish baseline, then shift corners -> must reset both again
    engine.analyze(cam_ref, timestamp=200)
    assert engine._ref_features is not None
    shifted = [[pt[0] + 0.01, pt[1]] for pt in corners]
    engine.configure(EngineConfig(corners=shifted, orientation="black"))
    assert engine._ref_features is None
    assert engine._prev_motion_gray is None


def test_motion_gated_reference_lock_skips_moving_frames() -> None:
    board_ref = render_synthetic_board(STARTING_POSITION)
    board_hand = render_synthetic_board(STARTING_POSITION, hand_box=(0.20, 0.25, 0.80, 0.95))
    board_e4 = render_synthetic_board(_apply_move(STARTING_POSITION, [("e2", "e4")]))
    cam_ref, corners = project_board_onto_table(board_ref)
    cam_hand, _ = project_board_onto_table(board_hand, corners_norm=corners)
    cam_e4, _ = project_board_onto_table(board_e4, corners_norm=corners)

    engine = ClassicalOpenCVEngine(EngineConfig(corners=corners, motion_threshold=0.045))
    # Establish initial motion history with cam_ref
    engine.analyze(cam_ref, timestamp=100)
    assert engine._ref_features is not None

    # Reset reference and immediately send a high-motion hand frame -> must NOT lock baseline!
    engine.reset_reference()
    obs_moving = engine.analyze(cam_hand, timestamp=200)
    assert obs_moving.motion_score >= engine.config.motion_threshold
    assert engine._ref_features is None

    # Send first post-hand frame (still high delta vs cam_hand) -> must NOT lock baseline!
    obs_transition = engine.analyze(cam_e4, timestamp=300)
    assert obs_transition.motion_score >= engine.config.motion_threshold
    assert engine._ref_features is None

    # Send second identical still frame -> motion < motion_threshold -> baseline locks!
    obs_still = engine.analyze(cam_e4, timestamp=400)
    assert obs_still.motion_score < engine.config.motion_threshold
    assert not obs_still.is_hand_present
    assert engine._ref_features is not None
    assert max(obs_still.diff_scores) == 0.0


def test_auto_corners_cached_across_frames_and_reused_by_set_reference(monkeypatch) -> None:
    empty_board = render_synthetic_board(None)
    cam_empty, _ = project_board_onto_table(empty_board)

    engine = ClassicalOpenCVEngine(EngineConfig(auto_detect_corners=True))
    calls = {"count": 0}
    orig_detect = engine.detect_corners

    def _counting_detect(frame_rgb):
        calls["count"] += 1
        return orig_detect(frame_rgb)

    monkeypatch.setattr(engine, "detect_corners", _counting_detect)

    # First set_reference_frame detects and caches corners & clears _prev_motion_gray
    engine._prev_motion_gray = np.zeros((128, 128), dtype=np.float32)
    engine.set_reference_frame(cam_empty)
    assert calls["count"] == 1
    assert engine._cached_auto_corners is not None
    assert engine._prev_motion_gray is None

    # Subsequent analyze calls reuse _cached_auto_corners without re-running detect_corners
    obs1 = engine.analyze(cam_empty, timestamp=100)
    obs2 = engine.analyze(cam_empty, timestamp=200)
    assert calls["count"] == 1
    assert obs1.detected_corners == engine._cached_auto_corners
    assert obs2.detected_corners == engine._cached_auto_corners


def test_pil_perspective_coeffs_degenerate_corners_raise_value_error() -> None:
    import pytest
    from server.engines.classical_opencv import _solve_pil_perspective_coeffs

    collinear_src = np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=np.float32)
    dst = np.array([[0.0, 0.0], [511.0, 0.0], [511.0, 511.0], [0.0, 511.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="Degenerate"):
        _solve_pil_perspective_coeffs(collinear_src, dst)
