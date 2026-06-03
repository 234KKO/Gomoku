import numpy as np
from PIL import Image

from wuziqi_detector.screen_capture import normalize_rect, pil_image_to_bgr, scale_rect


def test_normalize_rect_orders_coordinates():
    assert normalize_rect((300, 240), (120, 80)) == (120, 80, 300, 240)


def test_normalize_rect_rejects_tiny_selection():
    assert normalize_rect((10, 10), (18, 18), min_size=20) is None


def test_scale_rect_maps_logical_pixels_to_physical_pixels():
    rect = (100, 50, 300, 250)

    result = scale_rect(rect, logical_size=(960, 540), physical_size=(1920, 1080))

    assert result == (200, 100, 600, 500)


def test_pil_image_to_bgr_converts_rgb_channels():
    image = Image.new("RGB", (1, 1), (10, 20, 30))

    result = pil_image_to_bgr(image)

    assert result.shape == (1, 1, 3)
    assert np.array_equal(result[0, 0], np.array([30, 20, 10], dtype=np.uint8))
