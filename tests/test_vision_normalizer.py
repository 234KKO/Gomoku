import numpy as np

from wuziqi_detector.vision.normalizer import BoardNormalizer


def test_normalizer_warps_quad_to_square_image():
    image = np.zeros((120, 120, 3), dtype=np.uint8)
    image[20:100, 20:100] = (10, 20, 30)
    quad = np.array([[20, 20], [99, 20], [99, 99], [20, 99]], dtype=np.float32)

    normalizer = BoardNormalizer(output_size=64)
    normalized = normalizer.normalize(image, quad)

    assert normalized.shape == (64, 64, 3)
    assert normalized[32, 32].tolist() == [10, 20, 30]


def test_normalizer_returns_standard_intersections():
    normalizer = BoardNormalizer(output_size=448)
    intersections = normalizer.standard_intersections()

    assert intersections.shape == (15, 15, 2)
    assert np.allclose(intersections[0, 0], [0, 0])
    assert np.allclose(intersections[-1, -1], [447, 447])
    assert np.allclose(intersections[7, 7], [223.5, 223.5])
