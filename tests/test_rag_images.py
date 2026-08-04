from io import BytesIO
import unittest

from PIL import Image

from util.rag_images import prepare_image_for_model


def _image_bytes(
    color: object,
    *,
    size: tuple[int, int],
    mode: str,
    image_format: str = "PNG",
) -> bytes:
    buffer = BytesIO()
    Image.new(mode, size, color=color).save(buffer, format=image_format)
    return buffer.getvalue()


class RagImagesTest(unittest.TestCase):
    def test_prepare_image_preserves_transparent_images_as_png(self):
        content = _image_bytes((255, 0, 0, 0), size=(40, 20), mode="RGBA")

        result = prepare_image_for_model(content, max_side=100)

        self.assertEqual(result.content_type, "image/png")
        with Image.open(BytesIO(result.content)) as prepared:
            self.assertEqual(prepared.mode, "RGBA")
            self.assertEqual(prepared.size, (40, 20))

    def test_prepare_image_converts_opaque_images_to_jpeg_and_downscales(self):
        content = _image_bytes(
            (0, 255, 0, 255),
            size=(3000, 1500),
            mode="CMYK",
            image_format="TIFF",
        )

        result = prepare_image_for_model(content, max_side=2048)

        self.assertEqual(result.content_type, "image/jpeg")
        with Image.open(BytesIO(result.content)) as prepared:
            self.assertEqual(prepared.mode, "RGB")
            self.assertEqual(prepared.size, (2048, 1024))

    def test_prepare_image_rejects_nonpositive_max_side(self):
        content = _image_bytes("red", size=(10, 10), mode="RGB")

        for max_side in (0, -1):
            with self.subTest(max_side=max_side):
                with self.assertRaises(ValueError):
                    prepare_image_for_model(content, max_side=max_side)


if __name__ == "__main__":
    unittest.main()
