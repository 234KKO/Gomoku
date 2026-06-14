import json

import numpy as np

from wuziqi_detector.vision.manual_quad import load_board_quad, save_board_quad


def test_save_and_load_board_quad(tmp_path):
    path = tmp_path / "board_quad.json"
    quad = np.array([[1, 2], [101, 3], [99, 100], [2, 98]], dtype=np.float32)

    save_board_quad(path, quad)
    loaded = load_board_quad(path)

    assert np.allclose(loaded, quad)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["quad"][0] == [1.0, 2.0]


def test_save_board_quad_orders_corners_for_perspective_transform(tmp_path):
    path = tmp_path / "board_quad.json"
    quad = np.array([[40, 100], [100, 98], [5, 6], [102, 7]], dtype=np.float32)

    save_board_quad(path, quad)

    assert np.allclose(
        load_board_quad(path),
        np.array([[5, 6], [102, 7], [100, 98], [40, 100]], dtype=np.float32),
    )
