"""Device-free checks of calibration geometry and elixir reading on synthetic frames."""

import cv2
import numpy as np

from live.calibrate import Calibration
from live.perception import (
    HandMatcher,
    class_to_card,
    draw_perception,
    norm_name,
    read_elixir,
    screen_state,
    tower_bar_hp,
)

CAL = Calibration(
    {
        "arena_corners": [[40, 200], [1040, 200], [1040, 1800], [40, 1800]],
        "hand_slots": [[300, 2050], [500, 2050], [700, 2050], [900, 2050]],
        "elixir_bar": [[260, 2250], [1000, 2250]],
        "image_size": [1080, 2400],
        "device_size": [1080, 2400],
    }
)


def test_tile_pixel_roundtrip():
    for x, y in [(0, 0), (9, 16), (17.5, 31.5), (3.5, 25.5)]:
        px = CAL.tile_to_px(x, y)
        assert np.allclose(CAL.px_to_tile(*px), (x, y), atol=1e-6)
    assert np.allclose(CAL.tile_center_px(0, 0), (40 + 1000 / 36, 200 + 1600 / 64))


def test_elixir_reading():
    for true in [0, 2.5, 5, 7.3, 10]:
        img = np.full((2400, 1080, 3), 40, np.uint8)
        x1 = int(260 + (1000 - 260) * true / 10)
        if true > 0:
            cv2.rectangle(img, (260, 2240), (x1, 2260), (200, 40, 200), -1)  # BGR magenta-purple
        assert abs(read_elixir(img, CAL) - true) <= 0.2, (true, read_elixir(img, CAL))


def test_scaled_calibration():
    s = CAL.scaled_to(540, 1200)
    assert np.allclose(s.tile_to_px(9, 16), np.array(CAL.tile_to_px(9, 16)) / 2)


def test_hand_matcher_with_synthetic_templates(tmp_path, monkeypatch):
    import live.perception as lp

    card_dir = tmp_path / "knight"
    card_dir.mkdir()
    crop = np.zeros((80, 64, 3), np.uint8)
    cv2.rectangle(crop, (10, 10), (54, 70), (20, 180, 240), -1)
    cv2.imwrite(str(card_dir / "0.png"), crop)
    monkeypatch.setattr(lp, "TEMPLATES", tmp_path)

    hm = HandMatcher(deck=["knight"], threshold=0.5)
    card, score = hm.match(crop)
    assert card == "knight" and score > 0.5
    assert hm.match(np.zeros((0, 0, 3), np.uint8)) == (None, 0.0)


def test_norm_name_and_class_to_card():
    assert norm_name("Mini Pekka") == "mini-pekka"
    card, side = class_to_card("ally-knight")
    assert card == "knight" and side == "my"
    assert class_to_card("unknown-xyz-widget") == (None, None)


def test_tower_bar_hp_screen_state_and_draw_perception():
    img = np.zeros((2400, 1080, 3), np.uint8)
    assert tower_bar_hp(img, CAL, "my", 0) is None
    scr = screen_state(img, CAL)
    assert set(scr.keys()) >= {"hud", "arena", "dialog"}
    p = {
        "elixir": 5.0,
        "hand": ["knight", None, None, None],
        "hand_scores": [0.9, 0.0, 0.0, 0.0],
        "next_card": "archers",
        "units": [
            {
                "cls": "knight",
                "card": "knight",
                "side": "my",
                "x": 9.0,
                "y": 20.0,
                "conf": 0.9,
                "box": [500, 900, 560, 980],
            }
        ],
        "towers": {"my": [1.0, 1.0, 1.0], "enemy": [1.0, 1.0, 1.0]},
        "time": 10.0,
        "perceive_ms": 12.0,
        "cal": CAL,
    }
    vis = draw_perception(img, p, fps=30.0)
    assert vis.shape == img.shape and vis.any()
