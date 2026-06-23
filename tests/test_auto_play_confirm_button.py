import cv2
import numpy as np

from wuziqi_detector.services.auto_play.confirm_button import detect_confirm_button


def test_detect_confirm_button_finds_green_check_in_crop():
    image = cv2.imread(r"img/image copy 3.png")

    detection = detect_confirm_button(image)

    assert detection is not None
    assert 50 <= detection.center[0] <= 76
    assert 32 <= detection.center[1] <= 56
    assert detection.area >= 400


def test_detect_confirm_button_finds_green_check_in_full_board():
    image = cv2.imread(r"img/image copy 2.png")

    detection = detect_confirm_button(image)

    assert detection is not None
    assert 390 <= detection.center[0] <= 420
    assert 260 <= detection.center[1] <= 292
    assert detection.area >= 400


def test_detect_confirm_button_ignores_empty_board_like_image():
    image = np.full((240, 240, 3), (170, 190, 150), dtype=np.uint8)
    for value in np.linspace(20, 220, 15, dtype=np.int32):
        cv2.line(image, (20, int(value)), (220, int(value)), (90, 80, 65), 2)
        cv2.line(image, (int(value), 20), (int(value), 220), (90, 80, 65), 2)

    detection = detect_confirm_button(image)

    assert detection is None


def test_detect_confirm_button_returns_none_for_empty_input():
    assert detect_confirm_button(None) is None
    assert detect_confirm_button(np.empty((0, 0, 3), dtype=np.uint8)) is None
