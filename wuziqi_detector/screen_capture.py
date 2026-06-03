from PIL import Image
import cv2
import numpy as np


def normalize_rect(start: tuple[int, int], end: tuple[int, int], min_size: int = 10) -> tuple[int, int, int, int] | None:
    left = min(start[0], end[0])
    top = min(start[1], end[1])
    right = max(start[0], end[0])
    bottom = max(start[1], end[1])

    if right - left < min_size or bottom - top < min_size:
        return None

    return left, top, right, bottom


def scale_rect(
    rect: tuple[int, int, int, int],
    logical_size: tuple[int, int],
    physical_size: tuple[int, int],
) -> tuple[int, int, int, int]:
    logical_width, logical_height = logical_size
    physical_width, physical_height = physical_size
    if logical_width <= 0 or logical_height <= 0:
        return rect

    scale_x = physical_width / logical_width
    scale_y = physical_height / logical_height
    left, top, right, bottom = rect
    return (
        int(round(left * scale_x)),
        int(round(top * scale_y)),
        int(round(right * scale_x)),
        int(round(bottom * scale_y)),
    )


def crop_scaled_region(
    image: Image.Image,
    logical_rect: tuple[int, int, int, int],
    logical_size: tuple[int, int],
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    scaled_rect = scale_rect(logical_rect, logical_size, image.size)
    return image.crop(scaled_rect), scaled_rect


def pil_image_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.array(image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
