import pytest
from PyQt6.QtCore import QByteArray, QSize
from PyQt6.QtGui import QColor, QImage

from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.ui.context import _resize_preview_bytes


@pytest.mark.parametrize("mask_storage", ["bytes", "image"])
def test_resize_preview_mask(mask_storage):
    extent = Extent(80, 40)
    image = Image.create(extent, QColor(100, 120, 140))
    bounds = Bounds(20, 10, 40, 20)
    if mask_storage == "image":
        mask_image = QImage(bounds.width, bounds.height, QImage.Format.Format_Grayscale8)
        mask_image.fill(255)
        mask = Mask(bounds, mask_image)
    else:
        mask = Mask(bounds, QByteArray(bytes([255]) * bounds.extent.pixel_count))

    preview, resized_mask = _resize_preview_bytes(
        image.to_packed_bytes(), extent, mask, QSize(40, 40)
    )

    assert preview.size() == QSize(40, 20)
    assert preview.pixelColor(0, 0) == QColor(100, 120, 140)
    assert resized_mask is not None
    assert resized_mask.size() == preview.size()
    for y in range(20):
        for x in range(40):
            expected = 255 if 10 <= x < 30 and 5 <= y < 15 else 0
            assert resized_mask.pixelColor(x, y).red() == expected
